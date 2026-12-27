use engine_core::world::World;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::Instant;
use wgpu::{BindGroup, BindGroupLayout, Device};

use crate::{
    arena::{
        ArenaStats, BufferRange, FrameArena, GeometryArena, UploadArena,
        texture_pool::{self, AliasedTexture, AliasingReport, Lifetime},
    },
    debug_flags::RenderDebugFlags,
    origin::RenderOrigin,
    pass::{Pass, PassContext},
    profiler::{FrameProfiler, FrameStats, GpuProfiler},
    resource::{AllocatedResource, GraphResource, ResourceDescriptor, ResourceId},
};

pub type NodeId = u32;

/// Global allocator and resource pool shared by the main graph and all subgraphs.
/// All `NodeId`s and `ResourceId`s within a graph hierarchy are unique.
#[derive(Default)]
pub struct GraphContext {
    next_node_id: NodeId,
    next_resource_id: ResourceId,
    resources: HashMap<ResourceId, GraphResource>,
    passes: HashMap<NodeId, Box<dyn Pass>>,
    bind_group_layouts: HashMap<NodeId, BindGroupLayout>,
    bind_group_resources: HashMap<NodeId, BindGroup>,
    upload_arena: Option<UploadArena>,
    geometry: Option<GeometryArena>,
    frame: Option<FrameArena>,
    screen_textures: Arc<AliasingReport>,
}

impl GraphContext {
    pub fn alloc_resource_id(&mut self, desc: ResourceDescriptor) -> ResourceId {
        let id = self.next_resource_id;
        self.next_resource_id += 1;
        self.resources.insert(
            id,
            GraphResource {
                version: 0,
                desc,
                resource: None,
            },
        );
        id
    }

    fn alloc_node_id(&mut self) -> NodeId {
        let id = self.next_node_id;
        self.next_node_id += 1;
        id
    }

    fn register_pass<P: Pass>(&mut self, device: &Device, mut pass: P) -> NodeId {
        let node_id = self.alloc_node_id();
        pass.bind_node_id(node_id);

        for br in pass.binding_resources() {
            self.resources
                .entry(br.resource_id)
                .or_insert(GraphResource {
                    version: 0,
                    desc: br.descriptor,
                    resource: None,
                });
        }

        let layout_entries = pass.layout_entries();
        if !layout_entries.is_empty() {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(pass.name()),
                entries: &layout_entries,
            });
            self.bind_group_layouts.insert(node_id, layout);
        }

        self.passes.insert(node_id, Box::new(pass));
        node_id
    }

    fn build_upload_arena(&mut self, device: &Device) {
        let mut ids: Vec<ResourceId> = self
            .resources
            .iter()
            .filter(|(_, r)| matches!(r.desc, ResourceDescriptor::UploadBuffer { .. }))
            .map(|(&id, _)| id)
            .collect();
        ids.sort_unstable();

        let entries: Vec<(u64, wgpu::BufferUsages)> = ids
            .iter()
            .map(|id| match self.resources[id].desc {
                ResourceDescriptor::UploadBuffer { size, usage } => (size, usage),
                _ => unreachable!(),
            })
            .collect();

        let (arena, placed) = UploadArena::build(device, &entries);
        for ((id, (buffer, offset)), (size, _)) in ids.iter().zip(placed).zip(&entries) {
            let res = self.resources.get_mut(id).expect("upload resource");
            res.resource = Some(AllocatedResource::Buffer {
                buffer,
                offset,
                size: *size,
            });
        }

        self.upload_arena = Some(arena);
    }

    fn arena_stats(&self) -> ArenaStats {
        let mut stats = ArenaStats {
            screen_textures: Arc::clone(&self.screen_textures),
            ..ArenaStats::default()
        };
        if let Some(upload) = &self.upload_arena {
            stats.upload_bytes = upload.used_bytes();
            stats.upload_pages = upload.page_count();
        }
        if let Some(geometry) = &self.geometry {
            stats.geometry_vertices = geometry.vertex_usage();
            stats.geometry_indices = geometry.index_usage();
            stats.geometry_generation = geometry.generation();
        }
        if let Some(frame) = &self.frame {
            stats.frame_bytes = frame.usage();
            stats.frame_generation = frame.generation();
        }
        stats
    }

    /// Allocates every `ScreenTexture`, letting textures with the same format
    /// and usage share one physical texture when their lifetimes in `order` do
    /// not overlap. Runs only when some screen texture is unallocated (first
    /// frame, resize, graph change) so pass-cached views stay valid otherwise.
    fn alias_screen_textures(
        &mut self,
        device: &Device,
        order: &[NodeId],
        output: ResourceId,
        (width, height): (u32, u32),
    ) {
        let is_screen = |r: &GraphResource| matches!(r.desc, ResourceDescriptor::ScreenTexture { .. });
        if !self.resources.values().any(|r| is_screen(r) && r.resource.is_none()) {
            return;
        }

        for res in self.resources.values_mut().filter(|r| is_screen(r)) {
            res.resource = None;
            res.version += 1;
        }

        let mut spans: HashMap<ResourceId, (usize, usize)> = HashMap::new();
        let mut first_writer: HashMap<ResourceId, &'static str> = HashMap::new();
        let mut written: HashSet<ResourceId> = HashSet::new();
        let mut read_before_write: HashSet<ResourceId> = HashSet::new();
        for (index, node) in order.iter().enumerate() {
            let pass = &self.passes[node];
            let reads = pass.reads();
            let writes = pass.writes();
            read_before_write.extend(reads.iter().filter(|r| !written.contains(r)));
            written.extend(&writes);
            for &id in &writes {
                first_writer.entry(id).or_insert(pass.name());
            }
            for &id in reads.iter().chain(&writes) {
                spans.entry(id).and_modify(|s| s.1 = index).or_insert((index, index));
            }
        }

        let mut ids: Vec<ResourceId> = spans
            .keys()
            .copied()
            .filter(|id| *id != output && !read_before_write.contains(id))
            .filter(|id| self.resources.get(id).is_some_and(is_screen))
            .collect();
        ids.sort_unstable();

        let lifetimes: Vec<Lifetime<&ResourceDescriptor>> = ids
            .iter()
            .map(|id| Lifetime {
                key: &self.resources[id].desc,
                first: spans[id].0,
                last: spans[id].1,
            })
            .collect();
        let (slots, slot_count) = texture_pool::assign(&lifetimes);

        // While another process shares the GPU, NVIDIA's Windows driver (seen on 580.88) can leave the
        // first render target made here without memory: writes are lost and it reads zero for good.
        // This one takes the hit instead of the G-buffer's albedo.
        drop(RenderGraph::allocate_resource(
            device,
            &ResourceDescriptor::ScreenTexture {
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            },
            (64, 64),
            (64, 64),
        ));

        let mut physical: Vec<Option<AllocatedResource>> = Vec::from_fn(slot_count, |_| None);
        let mut allocated = Vec::with_capacity(ids.len());
        for (lifetime, &slot) in lifetimes.iter().zip(&slots) {
            let texture = physical[slot].get_or_insert_with(|| {
                RenderGraph::allocate_resource(device, lifetime.key, (width, height), (width, height))
            });
            let AllocatedResource::Texture(tex, view) = texture else {
                unreachable!("screen textures allocate as textures")
            };
            allocated.push(AllocatedResource::Texture(tex.clone(), view.clone()));
        }

        let textures = ids
            .iter()
            .zip(&lifetimes)
            .zip(&slots)
            .map(|((&id, lifetime), &slot)| {
                let ResourceDescriptor::ScreenTexture { format, .. } = *lifetime.key else {
                    unreachable!("only screen textures are aliased")
                };
                let texel_bytes = format.block_copy_size(None).unwrap_or(0) as u64;
                AliasedTexture {
                    id,
                    writer: first_writer.get(&id).copied().unwrap_or("?"),
                    format,
                    first: lifetime.first,
                    last: lifetime.last,
                    slot,
                    bytes: width as u64 * height as u64 * texel_bytes,
                }
            })
            .collect();

        for (id, resource) in ids.iter().zip(allocated) {
            self.resources.get_mut(id).expect("screen texture").resource = Some(resource);
        }

        let report = AliasingReport {
            passes: order.iter().map(|node| self.passes[node].name()).collect(),
            textures,
            slots: slot_count,
            unaliased: self
                .resources
                .values()
                .filter(|r| is_screen(r) && r.resource.is_none())
                .count(),
        };
        log::debug!(
            "screen textures: {} logical -> {} physical",
            report.logical(),
            report.physical()
        );
        self.screen_textures = Arc::new(report);
    }
}

/// A node in the graph tree: either a single pass or a grouped subgraph.
/// Subgraphs are flattened into a single topological sort at compile time.
pub enum GraphNode {
    Pass(NodeId),
    SubGraph(Vec<GraphNode>),
}

impl GraphNode {
    fn flatten(&self) -> Vec<NodeId> {
        match self {
            GraphNode::Pass(id) => vec![*id],
            GraphNode::SubGraph(nodes) => nodes.iter().flat_map(|n| n.flatten()).collect(),
        }
    }
}

/// Builder for a subgraph. Borrows the parent's `GraphContext` so all
/// resource and node IDs are globally unique. Call `.finish()` and pass
/// the result to `RenderGraph::add_subgraph`.
pub struct SubGraphBuilder<'a> {
    ctx: &'a mut GraphContext,
    nodes: Vec<GraphNode>,
}

impl<'a> SubGraphBuilder<'a> {
    pub fn alloc_resource_id(&mut self, desc: ResourceDescriptor) -> ResourceId {
        self.ctx.alloc_resource_id(desc)
    }

    pub fn create_external_resource(&mut self) -> ResourceId {
        self.ctx.alloc_resource_id(ResourceDescriptor::ExternalView)
    }

    pub fn add_pass<P: Pass>(&mut self, device: &Device, pass: P) -> NodeId {
        let node_id = self.ctx.register_pass(device, pass);
        self.nodes.push(GraphNode::Pass(node_id));
        node_id
    }

    pub fn finish(self) -> Vec<GraphNode> {
        self.nodes
    }
}

pub struct RenderGraph {
    ctx: GraphContext,
    nodes: Vec<GraphNode>,
    profiler: FrameProfiler,
    gpu_profiler: Option<GpuProfiler>,
    render_tail: Vec<(&'static str, f32)>,
    gpu_resolved: bool,
    surface_size: (u32, u32),
    /// Size of the output region, which `ResourceDescriptor::OutputTexture`s take.
    output_size: (u32, u32),
    compiled: Option<CompiledGraph>,
    pub debug_flags: Arc<RwLock<RenderDebugFlags>>,
    origin: RenderOrigin,
}

struct CompiledGraph {
    output: ResourceId,
    order: Vec<NodeId>,
    writer_of: HashMap<ResourceId, NodeId>,
}

impl Default for RenderGraph {
    fn default() -> Self {
        Self {
            ctx: GraphContext::default(),
            nodes: Vec::new(),
            profiler: FrameProfiler::default(),
            gpu_profiler: None,
            render_tail: Vec::new(),
            gpu_resolved: false,
            surface_size: (0, 0),
            output_size: (0, 0),
            compiled: None,
            debug_flags: Arc::new(RwLock::new(RenderDebugFlags::default())),
            origin: RenderOrigin::default(),
        }
    }
}

impl RenderGraph {
    pub fn alloc_resource_id(&mut self, desc: ResourceDescriptor) -> ResourceId {
        self.ctx.alloc_resource_id(desc)
    }

    pub fn create_external_resource(&mut self) -> ResourceId {
        self.ctx.alloc_resource_id(ResourceDescriptor::ExternalView)
    }

    pub fn update_imported(&mut self, resource_id: ResourceId, view: wgpu::TextureView) -> bool {
        let Some(resource) = self.ctx.resources.get_mut(&resource_id) else {
            return false;
        };

        resource.resource = Some(AllocatedResource::ExternalView(view));
        resource.version += 1;

        true
    }

    pub fn debug_flags_arc(&self) -> Arc<RwLock<RenderDebugFlags>> {
        Arc::clone(&self.debug_flags)
    }

    pub fn add_pass<P: Pass>(&mut self, device: &Device, pass: P) -> NodeId {
        let node_id = self.ctx.register_pass(device, pass);
        self.nodes.push(GraphNode::Pass(node_id));
        self.compiled = None;

        node_id
    }

    pub fn add_subgraph(&mut self, nodes: Vec<GraphNode>) {
        self.nodes.push(GraphNode::SubGraph(nodes));
        self.compiled = None;
    }

    pub fn subgraph(&mut self) -> SubGraphBuilder<'_> {
        SubGraphBuilder {
            ctx: &mut self.ctx,
            nodes: Vec::new(),
        }
    }

    pub fn on_resize(&mut self, width: u32, height: u32) {
        self.surface_size = (width, height);
        for res in self.ctx.resources.values_mut() {
            match &mut res.desc {
                ResourceDescriptor::ScreenTexture { .. } => {
                    res.resource = None;
                    res.version += 1;
                }
                ResourceDescriptor::Texture { size, .. }
                    if size.width != width || size.height != height =>
                {
                    size.width = width;
                    size.height = height;
                    res.resource = None;
                    res.version += 1;
                }
                _ => {}
            }
        }

        for pass in self.ctx.passes.values_mut() {
            pass.on_resize(width, height);
        }

        self.ctx.bind_group_resources.clear();
    }

    fn flat_node_ids(&self) -> Vec<NodeId> {
        self.nodes.iter().flat_map(|n| n.flatten()).collect()
    }

    fn compile(&self, output: ResourceId) -> CompiledGraph {
        let writer_of: HashMap<ResourceId, NodeId> = self
            .flat_node_ids()
            .into_iter()
            .flat_map(|id| {
                self.ctx.passes[&id]
                    .writes()
                    .into_iter()
                    .map(move |r| (r, id))
            })
            .collect();

        // Backwards reachability from the output resource and from passes with side effects
        let mut stack = vec![output];
        let mut needed = HashSet::new();
        for id in self.flat_node_ids() {
            let pass = &self.ctx.passes[&id];
            if pass.has_side_effects() && needed.insert(id) {
                stack.extend(pass.reads());
            }
        }

        while let Some(res) = stack.pop() {
            let Some(&writer) = writer_of.get(&res) else {
                continue;
            };

            if needed.insert(writer) {
                stack.extend(self.ctx.passes[&writer].reads());
            }
        }

        // Kahn's topological sort over the needed nodes. The min-heap keeps the
        // order stable across frames, which texture aliasing depends on.
        let mut in_degree: HashMap<NodeId, usize> = needed.iter().map(|&k| (k, 0)).collect();
        let mut edges: HashMap<NodeId, Vec<NodeId>> = HashMap::new();

        for &id in &needed {
            for res in self.ctx.passes[&id].reads() {
                let Some(&writer) = writer_of.get(&res) else {
                    continue;
                };
                if needed.contains(&writer) && writer != id {
                    edges.entry(writer).or_default().push(id);
                    *in_degree.entry(id).or_insert(0) += 1;
                }
            }
        }

        let mut queue: BinaryHeap<Reverse<NodeId>> = in_degree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(id, _)| Reverse(*id))
            .collect();

        let mut order = Vec::new();
        while let Some(Reverse(id)) = queue.pop() {
            order.push(id);
            if let Some(deps) = edges.get(&id) {
                for &dep in deps {
                    let d = in_degree.get_mut(&dep).unwrap();
                    *d -= 1;
                    if *d == 0 {
                        queue.push(Reverse(dep));
                    }
                }
            }
        }

        debug_assert_eq!(order.len(), needed.len(), "render graph has a cycle: its passes would be dropped");

        CompiledGraph {
            output,
            order,
            writer_of,
        }
    }

    pub fn frame_stats(&self) -> &FrameStats {
        self.profiler.stats()
    }

    pub fn record_game_scopes(&mut self, scopes: Vec<(&'static str, f32)>) {
        self.profiler.record_game_scopes(scopes);
    }

    /// Scopes after the graph (overlay, submit, present), shown with the next frame's render scopes.
    pub fn record_render_tail(&mut self, scopes: Vec<(&'static str, f32)>) {
        self.render_tail = scopes;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output: ResourceId,
        surface_view: &wgpu::TextureView,
        surface_size: (u32, u32),
        output_rect: [u32; 4],
        world: &World,
    ) -> wgpu::CommandBuffer {
        if let Some(times) = self.gpu_profiler.as_mut().and_then(GpuProfiler::try_read_results) {
            self.profiler.apply_gpu_times(times);
        }

        self.profiler.begin_frame();
        if self.compiled.as_ref().is_none_or(|c| c.output != output) {
            self.compiled = Some(self.compile(output));
        }
        let compiled = self.compiled.as_ref().expect("graph compiled");
        let order = &compiled.order;
        let writer_of = &compiled.writer_of;

        let timing_features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if device.features().contains(timing_features)
            && self.gpu_profiler.as_ref().is_none_or(|gpu| gpu.num_passes() != order.len() as u32)
        {
            self.gpu_profiler = Some(GpuProfiler::new(device, queue, order.len() as u32));
        }

        self.surface_size = surface_size;
        if self.ctx.upload_arena.is_none() {
            self.ctx.build_upload_arena(device);
        }
        if let Some(camera) = crate::camera::active(world) {
            self.origin.follow(camera.eye);
        }
        let origin = self.origin;
        {
            let _s = engine_core::profiling::scope("geometry_sync");
            self.ctx
                .geometry
                .get_or_insert_with(|| GeometryArena::new(device))
                .sync(device, queue, world, origin, surface_size.1);
        }
        self.ctx
            .frame
            .get_or_insert_with(|| FrameArena::new(device))
            .begin_frame(device);
        self.ctx
            .alias_screen_textures(device, order, output, surface_size);
        let geometry = self.ctx.geometry.as_ref().expect("geometry arena");
        let frame = self.ctx.frame.as_ref().expect("frame arena");
        let mut render_scopes = std::mem::take(&mut self.render_tail);
        render_scopes.extend(engine_core::profiling::take_scopes());
        self.profiler.record_render_scopes(render_scopes);

        let (sw, sh) = surface_size;
        let output_size = (output_rect[2], output_rect[3]);
        let resize_outputs = std::mem::replace(&mut self.output_size, output_size) != output_size;
        for res in self.ctx.resources.values_mut() {
            if resize_outputs && matches!(res.desc, ResourceDescriptor::OutputTexture { .. }) {
                res.resource = None;
                res.version += 1;
            }
            let skip = matches!(
                res.desc,
                ResourceDescriptor::ExternalView | ResourceDescriptor::UploadBuffer { .. }
            );
            debug_assert!(
                res.resource.is_some()
                    || !matches!(res.desc, ResourceDescriptor::UploadBuffer { .. }),
                "UploadBuffer registered after the upload arena was sealed"
            );
            if res.resource.is_none() && !skip {
                res.resource = Some(Self::allocate_resource(device, &res.desc, (sw, sh), output_size));
            }
        }

        for node_id in self.flat_node_ids() {
            let Some(layout) = self.ctx.bind_group_layouts.get(&node_id) else {
                continue;
            };

            let binding_resources = self.ctx.passes[&node_id].binding_resources();
            if binding_resources.is_empty() {
                continue;
            }

            let sampler_descs = self.ctx.passes[&node_id].samplers();
            let samplers: HashMap<u32, wgpu::Sampler> = sampler_descs
                .into_iter()
                .map(|(slot, desc)| (slot, device.create_sampler(&desc)))
                .collect();

            let entries: Vec<wgpu::BindGroupEntry> = binding_resources
                .iter()
                .filter_map(|br| {
                    let res = self.ctx.resources.get(&br.resource_id)?.resource.as_ref()?;
                    Some(match res {
                        AllocatedResource::Buffer {
                            buffer,
                            offset,
                            size,
                        } => wgpu::BindGroupEntry {
                            binding: br.slot,
                            resource: BufferRange {
                                buffer,
                                offset: *offset,
                                size: *size,
                            }
                            .binding(),
                        },
                        AllocatedResource::Texture(_, view)
                        | AllocatedResource::ExternalView(view) => wgpu::BindGroupEntry {
                            binding: br.slot,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                    })
                })
                .chain(samplers.iter().map(|(slot, sampler)| wgpu::BindGroupEntry {
                    binding: *slot,
                    resource: wgpu::BindingResource::Sampler(sampler),
                }))
                .collect();

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            });

            self.ctx.bind_group_resources.insert(node_id, bg);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RenderGraph"),
        });

        for (pass_idx, &node_id) in order.iter().enumerate() {
            let reads = self.ctx.passes[&node_id].reads();
            let writes = self.ctx.passes[&node_id].writes();
            let history = self.ctx.passes[&node_id].history_reads();

            let mut views: HashMap<ResourceId, &wgpu::TextureView> = HashMap::new();
            let mut textures: HashMap<ResourceId, &wgpu::Texture> = HashMap::new();
            let mut buffers: HashMap<ResourceId, BufferRange> = HashMap::new();

            for id in reads.iter().chain(writes.iter()).chain(history.iter()) {
                if *id == output {
                    views.insert(*id, surface_view);
                    continue;
                }
                match self.ctx.resources.get(id).and_then(|r| r.resource.as_ref()) {
                    Some(AllocatedResource::Texture(tex, view)) => {
                        views.insert(*id, view);
                        textures.insert(*id, tex);
                    }
                    Some(AllocatedResource::ExternalView(view)) => {
                        views.insert(*id, view);
                    }
                    Some(AllocatedResource::Buffer {
                        buffer,
                        offset,
                        size,
                    }) => {
                        buffers.insert(
                            *id,
                            BufferRange {
                                buffer,
                                offset: *offset,
                                size: *size,
                            },
                        );
                    }
                    None => {}
                }
            }

            let bind_group = self
                .ctx
                .bind_group_resources
                .get(&node_id)
                .map(|bg| bg as &wgpu::BindGroup);

            let mut upstream: HashMap<NodeId, &wgpu::BindGroup> = HashMap::new();
            for res_id in &reads {
                let Some(&writer_node) = writer_of.get(res_id) else {
                    continue;
                };

                if let Some(bg) = self.ctx.bind_group_resources.get(&writer_node) {
                    upstream.insert(writer_node, bg);
                }
            }

            let ctx = PassContext {
                views,
                textures,
                buffers,
                bind_group,
                upstream,
                surface_size,
                output: output_rect,
                geometry,
                frame,
                origin,
            };

            if let Some(gpu) = &self.gpu_profiler {
                gpu.write_begin(&mut encoder, pass_idx as u32);
            }

            let pass = self.ctx.passes.get_mut(&node_id).unwrap();
            let pass_name = pass.name();
            let t0 = Instant::now();

            pass.execute(device, queue, &mut encoder, &ctx, world);
            self.profiler.record_pass(pass_name, t0.elapsed());
            self.profiler.record_scopes(pass_name, engine_core::profiling::take_scopes());
            self.profiler.record_draws(pass_name, pass.draw_counts());

            if let Some(gpu) = &self.gpu_profiler {
                gpu.write_end(&mut encoder, pass_idx as u32);
            }

            for res_id in &writes {
                if let Some(r) = self.ctx.resources.get_mut(res_id) {
                    r.version += 1;
                }
            }
        }

        let names: Vec<_> = order.iter().map(|id| self.ctx.passes[id].name()).collect();
        self.gpu_resolved = self.gpu_profiler.as_mut().is_some_and(|gpu| gpu.resolve(&mut encoder, names));

        self.profiler.end_frame();
        self.profiler.set_arena_stats(self.ctx.arena_stats(), self.surface_size.1);
        encoder.finish()
    }

    pub fn schedule_gpu_readback(&mut self, device: &wgpu::Device) {
        if !self.gpu_resolved {
            return;
        }

        if let Some(gpu) = &mut self.gpu_profiler {
            gpu.schedule_readback(device);
        }
    }

    fn allocate_resource(
        device: &wgpu::Device,
        desc: &ResourceDescriptor,
        (sw, sh): (u32, u32),
        (ow, oh): (u32, u32),
    ) -> AllocatedResource {
        let make_texture =
            |size: wgpu::Extent3d, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                });

                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                AllocatedResource::Texture(tex, view)
            };

        match desc {
            ResourceDescriptor::ExternalView => {
                panic!("ExternalView must be populated via update_imported, not allocated")
            }
            ResourceDescriptor::Texture {
                size,
                format,
                usage,
            } => make_texture(*size, *format, *usage),
            ResourceDescriptor::FixedTexture { size, format, usage } => {
                make_texture(*size, *format, *usage)
            }
            ResourceDescriptor::Fixed3DTexture { size, format, usage } => {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: size[2],
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: *format,
                    usage: *usage,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D3),
                    ..Default::default()
                });
                AllocatedResource::Texture(tex, view)
            }
            ResourceDescriptor::ScreenTexture { format, usage } => {
                let size = wgpu::Extent3d {
                    width: sw,
                    height: sh,
                    depth_or_array_layers: 1,
                };
                make_texture(size, *format, *usage)
            }
            ResourceDescriptor::OutputTexture { format, usage } => {
                make_texture(wgpu::Extent3d { width: ow.max(1), height: oh.max(1), depth_or_array_layers: 1 }, *format, *usage)
            }
            ResourceDescriptor::Buffer { size, usage } => AllocatedResource::Buffer {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: *size,
                    usage: *usage,
                    mapped_at_creation: false,
                }),
                offset: 0,
                size: *size,
            },
            ResourceDescriptor::UploadBuffer { .. } => {
                unreachable!("UploadBuffer is placed by the UploadArena")
            }
        }
    }
}
