//! Two-pass Hi-Z occlusion culling for `gbuffer` (`occlusion.wgsl`, embedded). The frustum-culled
//! meshes go up each frame in buckets (one pipeline and material each), split into groups sharing
//! geometry. The first phase draws the meshes that passed last frame's second phase; their depth
//! becomes a min-depth pyramid (from half the render size); the second phase tests every mesh's
//! screen rect against it and draws the ones the first phase skipped. Each phase is one
//! `multi_draw_indexed_indirect` per bucket, a command per group with the instances a compute pass
//! kept (none for an empty group, so the draws keep the CPU's order).

use bytemuck::{Pod, Zeroable};

use crate::{
    arena::{GrowableBuffer, MeshDraw},
    bounds::Aabb,
    shader::ShaderAsset,
};

/// Mirrors the workgroup size of both compute entry points.
const WORKGROUP: u32 = 64;
const DRAW_ARGS_SIZE: u64 = size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
const HIZ_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMesh {
    min: [f32; 3],
    instance: u32,
    max: [f32; 3],
    group: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuGroup {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    meshes: u32,
    groups: u32,
    hiz_levels: u32,
    _pad: u32,
    depth_size: [u32; 2],
    _pad2: [u32; 2],
}

struct Hiz {
    texture: wgpu::Texture,
    /// One per level, as render targets.
    levels: Vec<wgpu::TextureView>,
    /// Every level, for the culling.
    all: wgpu::TextureView,
}

pub(super) struct OcclusionCuller {
    phases: [wgpu::ComputePipeline; 2],
    commands: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    first: wgpu::RenderPipeline,
    reduce: wgpu::RenderPipeline,
    hiz: Option<Hiz>,
    params: wgpu::Buffer,
    meshes: GrowableBuffer,
    groups: GrowableBuffer,
    counts: GrowableBuffer,
    instance_ids: GrowableBuffer,
    draws: GrowableBuffer,
    visible: GrowableBuffer,
    bind_group: Option<wgpu::BindGroup>,
    /// Each bucket's groups (its draw commands' slots), this frame.
    buckets: Vec<std::ops::Range<u32>>,
    group_count: u32,
    mesh_count: u32,
}

impl OcclusionCuller {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = ShaderAsset::from_raw(include_str!("occlusion.wgsl")).compile(device).expect("occlusion.wgsl imports resolve");
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let buffer = |binding, ty| entry(binding, wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None });
        let storage = |binding, read_only| buffer(binding, wgpu::BufferBindingType::Storage { read_only });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                buffer(1, wgpu::BufferBindingType::Uniform),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                entry(8, wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("occlusion"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let compute = |entry_point, phase: f64| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &[("PHASE", phase)], ..Default::default() },
                cache: None,
            })
        };
        let render = |entry_point| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry_point),
                    targets: &[Some(HIZ_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::BufferUsages as U;
        Self {
            phases: [compute("cs_cull", 0.0), compute("cs_cull", 1.0)],
            commands: compute("cs_commands", 0.0),
            layout,
            first: render("fs_first"),
            reduce: render("fs_reduce"),
            hiz: None,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("occlusion_params"),
                size: size_of::<Params>() as u64,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            }),
            meshes: GrowableBuffer::new("occlusion_meshes", U::STORAGE | U::COPY_DST),
            groups: GrowableBuffer::new("occlusion_groups", U::STORAGE | U::COPY_DST),
            counts: GrowableBuffer::new("occlusion_counts", U::STORAGE | U::COPY_DST),
            instance_ids: GrowableBuffer::new("occlusion_instance_ids", U::STORAGE),
            draws: GrowableBuffer::new("occlusion_draws", U::STORAGE | U::INDIRECT),
            visible: GrowableBuffer::new("occlusion_visible", U::STORAGE),
            bind_group: None,
            buckets: Vec::new(),
            group_count: 0,
            mesh_count: 0,
        }
    }

    /// Uploads this frame's meshes: (bucket, origin-relative world bounds, draw), sorted by bucket
    /// and, within one, by geometry, so meshes drawn alike are adjacent. Buckets are numbered from
    /// 0 without gaps. `depth_size` sizes the Hi-Z pyramid.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: wgpu::BindingResource<'_>,
        depth_size: (u32, u32),
        meshes: &[(u32, Aabb, &MeshDraw)],
    ) {
        let (groups, gpu_meshes, buckets) = group(meshes);
        self.buckets = buckets;
        (self.group_count, self.mesh_count) = (groups.len() as u32, gpu_meshes.len() as u32);
        self.fit_hiz(device, depth_size);
        if gpu_meshes.is_empty() {
            self.bind_group = None;
            return;
        }
        let levels = self.hiz.as_ref().expect("fit_hiz").levels.len() as u32;
        let params = Params {
            meshes: self.mesh_count,
            groups: self.group_count,
            hiz_levels: levels,
            _pad: 0,
            depth_size: [depth_size.0, depth_size.1],
            _pad2: [0; 2],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let (meshes_n, groups_n) = (u64::from(self.mesh_count), u64::from(self.group_count));
        queue.write_buffer(self.meshes.fit(device, meshes_n * 32), 0, bytemuck::cast_slice(&gpu_meshes));
        queue.write_buffer(self.groups.fit(device, groups_n * 16), 0, bytemuck::cast_slice(&groups));
        self.counts.fit(device, groups_n * 4);
        self.instance_ids.fit(device, meshes_n * 4);
        self.draws.fit(device, groups_n * DRAW_ARGS_SIZE);
        let slots = meshes.iter().map(|(_, _, d)| u64::from(d.instance) + 1).max().unwrap_or(1);
        // A new buffer starts zeroed: everything is tested in the second phase that frame.
        self.visible.fit(device, slots * 4);
        let hiz = &self.hiz.as_ref().expect("fit_hiz").all;
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: camera },
                self.meshes.entry(2),
                self.groups.entry(3),
                self.counts.entry(4),
                self.instance_ids.entry(5),
                self.draws.entry(6),
                self.visible.entry(7),
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(hiz) },
            ],
        }));
    }

    /// The pyramid for a depth of `depth_size`, from half its size down to 1×1.
    fn fit_hiz(&mut self, device: &wgpu::Device, depth_size: (u32, u32)) {
        let (width, height) = ((depth_size.0 / 2).max(1), (depth_size.1 / 2).max(1));
        if self.hiz.as_ref().is_some_and(|h| (h.texture.width(), h.texture.height()) == (width, height)) {
            return;
        }
        let levels = 32 - width.max(height).leading_zeros();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("occlusion_hiz"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HIZ_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let levels = (0..levels)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let all = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.hiz = Some(Hiz { texture, levels, all });
    }

    /// Records a phase's culling (0: last frame's visible meshes; 1: the rest, against the Hi-Z
    /// `build_hiz` made since phase 0 was drawn). Run outside a render pass.
    pub(super) fn cull(&self, encoder: &mut wgpu::CommandEncoder, phase: usize) {
        let (Some(bind_group), Some(counts)) = (&self.bind_group, self.counts.get()) else { return };
        encoder.clear_buffer(counts, 0, Some(u64::from(self.group_count) * 4));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("occlusion_cull"), timestamp_writes: None });
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_pipeline(&self.phases[phase]);
        pass.dispatch_workgroups(self.mesh_count.div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.commands);
        pass.dispatch_workgroups(self.group_count.div_ceil(WORKGROUP), 1, 1);
    }

    /// Records the min-depth pyramid of `depth` (what phase 0 drew), from half its size.
    pub(super) fn build_hiz(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView) {
        let Some(hiz) = &self.hiz else { return };
        if self.bind_group.is_none() {
            return;
        }
        for (level, target) in hiz.levels.iter().enumerate() {
            let (pipeline, binding, source) = match level {
                0 => (&self.first, 1, depth),
                _ => (&self.reduce, 0, &hiz.levels[level - 1]),
            };
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("occlusion_hiz"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(source) }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occlusion_hiz"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// The instance slots the last `cull` wrote, for the draws' `instance_ids` binding. `None`
    /// when nothing is drawn this frame.
    pub(super) fn instance_ids(&self) -> Option<&wgpu::Buffer> {
        self.bind_group.as_ref().and(self.instance_ids.get())
    }

    /// Draws what the last `cull` kept of `bucket`, with its pipeline and bind groups set.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, bucket: usize) {
        let Some(draws) = self.draws.get() else { return };
        let groups = &self.buckets[bucket];
        pass.multi_draw_indexed_indirect(draws, u64::from(groups.start) * DRAW_ARGS_SIZE, groups.len() as u32);
    }

    /// Groups (draw commands per phase) and meshes this frame.
    pub(super) fn counts(&self) -> crate::profiler::DrawCounts {
        crate::profiler::DrawCounts { draws: self.group_count, instances: self.mesh_count }
    }
}

/// `meshes` (sorted by bucket, then geometry) as groups of adjacent meshes drawn alike, the meshes
/// pointing at them, and each bucket's groups.
fn group(meshes: &[(u32, Aabb, &MeshDraw)]) -> (Vec<GpuGroup>, Vec<GpuMesh>, Vec<std::ops::Range<u32>>) {
    let mut groups: Vec<GpuGroup> = Vec::new();
    let mut buckets: Vec<std::ops::Range<u32>> = Vec::new();
    let mut gpu_meshes = Vec::with_capacity(meshes.len());
    for (i, &(bucket, bounds, draw)) in meshes.iter().enumerate() {
        let same = buckets.len() as u32 == bucket + 1
            && groups.last().is_some_and(|g| {
                g.first_index == draw.indices.start && g.index_count == draw.indices.len() as u32 && g.base_vertex == draw.base_vertex
            });
        if !same {
            if buckets.len() as u32 <= bucket {
                debug_assert_eq!(buckets.len() as u32, bucket, "buckets are sorted and gapless");
                buckets.push(groups.len() as u32..groups.len() as u32);
            }
            groups.push(GpuGroup {
                index_count: draw.indices.len() as u32,
                first_index: draw.indices.start,
                base_vertex: draw.base_vertex,
                offset: i as u32,
            });
            buckets[bucket as usize].end += 1;
        }
        gpu_meshes.push(GpuMesh { min: bounds.min.into(), instance: draw.instance, max: bounds.max.into(), group: groups.len() as u32 - 1 });
    }
    (groups, gpu_meshes, buckets)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(geometry: u32, lod: u32, instance: u32) -> MeshDraw {
        let start = geometry * 100 + lod * 10;
        MeshDraw { base_vertex: geometry as i32 * 1000, indices: start..start + 6, instance, bounds: Aabb::empty(), geometry }
    }

    #[test]
    fn groups_split_on_bucket_geometry_and_lod() {
        let draws = [draw(1, 0, 0), draw(1, 0, 1), draw(1, 1, 2), draw(2, 0, 3), draw(2, 0, 4)];
        let b = Aabb::empty();
        let meshes = [(0, b, &draws[0]), (0, b, &draws[1]), (0, b, &draws[2]), (0, b, &draws[3]), (1, b, &draws[4])];
        let (groups, gpu_meshes, buckets) = group(&meshes);
        let summary: Vec<_> = groups.iter().map(|g| (g.first_index, g.offset)).collect();
        assert_eq!(summary, [(100, 0), (110, 2), (200, 3), (200, 4)]);
        assert_eq!(buckets, [0..3, 3..4]);
        assert_eq!(gpu_meshes.iter().map(|m| m.group).collect::<Vec<_>>(), [0, 0, 1, 2, 3]);
    }
}
