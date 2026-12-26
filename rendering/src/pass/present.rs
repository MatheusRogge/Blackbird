//! The last pass: the HDR frame through `present.wgsl`'s 3D LUT (white balance, AgX, the grading
//! look) and dither onto the surface, with the debug overlay over it. The LUT is pass-owned and
//! rebaked (`cs_lut`) whenever the grading flags change.

use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    debug_flags::{GBufferView, RenderDebugFlags},
    graph::NodeId,
    pass::{PassContext, Pass, PassDesc, exposure::{NightVision, SharedExposure, night_vision}},
    resource::ResourceId,
    shader::ShaderAsset,
};

/// Mirrors `LUT_SIZE` in present.wgsl.
const LUT_SIZE: u32 = 48;
const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Mirrors `Grading` in present.wgsl: the white balance matrix's columns, then the look.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Grading {
    white_balance: [[f32; 4]; 3],
    /// Saturation, contrast, unused, unused.
    look: [f32; 4],
    gain: [f32; 4],
    lift: [f32; 4],
    gamma: [f32; 4],
}

impl Grading {
    fn of(flags: &RenderDebugFlags) -> Self {
        let m = white_balance(flags.white_balance, flags.tint);
        Self {
            white_balance: std::array::from_fn(|c| [m[0][c], m[1][c], m[2][c], 0.0]),
            look: [flags.saturation, flags.contrast, 0.0, 0.0],
            gain: rgb(flags.gain),
            lift: rgb(flags.lift),
            gamma: rgb(flags.gamma),
        }
    }
}

fn rgb([r, g, b]: [f32; 3]) -> [f32; 4] {
    [r, g, b, 0.0]
}

type Mat3 = [[f32; 3]; 3];

fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn apply(m: &Mat3, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| (0..3).map(|k| m[r][k] * v[k]).sum())
}

/// Chromaticity of a Planckian radiator at `kelvin` (Kim et al. 2002, 1667–25000 K).
fn planckian_xy(kelvin: f32) -> [f32; 2] {
    let t = kelvin.clamp(1667.0, 25000.0) as f64;
    let x = if t <= 4000.0 {
        -0.2661239e9 / t.powi(3) - 0.2343589e6 / t.powi(2) + 0.8776956e3 / t + 0.179910
    } else {
        -3.0258469e9 / t.powi(3) + 2.1070379e6 / t.powi(2) + 0.2226347e3 / t + 0.240390
    };
    let y = if t <= 2222.0 {
        -1.1063814 * x.powi(3) - 1.34811020 * x.powi(2) + 2.18555832 * x - 0.20219683
    } else if t <= 4000.0 {
        -0.9549476 * x.powi(3) - 1.37418593 * x.powi(2) + 2.09137015 * x - 0.16748867
    } else {
        3.0817580 * x.powi(3) - 5.87338670 * x.powi(2) + 3.75112997 * x - 0.37001483
    };
    [x as f32, y as f32]
}

const NEUTRAL_KELVIN: f32 = 6500.0;
/// How far a tint of ±1 moves the assumed light's chromaticity off the locus (y, green).
const TINT_SCALE: f32 = 0.02;

/// Linear sRGB matrix that renders light of colour temperature `kelvin` (and `tint`, + magenta)
/// as white: a von Kries adaptation in Bradford LMS from that light to a 6500 K one, so 6500 K and
/// no tint is the identity, and lower temperatures (warm light) are cooled.
fn white_balance(kelvin: f32, tint: f32) -> Mat3 {
    const BRADFORD: Mat3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    const BRADFORD_INV: Mat3 = [[0.986_993, -0.147_054, 0.159_963], [0.432_305, 0.518_36, 0.049_291], [-0.008_529, 0.040_043, 0.968_487]];
    const RGB_TO_XYZ: Mat3 = [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]];
    const XYZ_TO_RGB: Mat3 = [[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]];
    let lms = |[x, y]: [f32; 2]| apply(&BRADFORD, [x / y, 1.0, (1.0 - x - y) / y]);
    let [x, y] = planckian_xy(kelvin);
    let (from, to) = (lms([x, y + tint * TINT_SCALE]), lms(planckian_xy(NEUTRAL_KELVIN)));
    let gain: Mat3 = std::array::from_fn(|r| std::array::from_fn(|c| if r == c { to[r] / from[r] } else { 0.0 }));
    mul(&XYZ_TO_RGB, &mul(&BRADFORD_INV, &mul(&gain, &mul(&BRADFORD, &RGB_TO_XYZ))))
}

struct Lut {
    view: wgpu::TextureView,
    bake: wgpu::ComputePipeline,
    bake_group: wgpu::BindGroup,
    grading: wgpu::Buffer,
    /// What the LUT was last baked with.
    baked: Option<Grading>,
}

pub struct PresentPass {
    node_id: Option<NodeId>,
    shader: ShaderAsset,
    pipeline: Option<wgpu::RenderPipeline>,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    sampler: Option<wgpu::Sampler>,
    lut: Option<Lut>,
    exposure: SharedExposure,
    night: Option<wgpu::Buffer>,
    lit_id: ResourceId,
    debug_overlay_id: ResourceId,
    surface_id: ResourceId,
    surface_format: wgpu::TextureFormat,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
}

impl PresentPass {
    pub fn new(
        lit_id: ResourceId,
        debug_overlay_id: ResourceId,
        surface_id: ResourceId,
        surface_format: wgpu::TextureFormat,
        shader: ShaderAsset,
        exposure: SharedExposure,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> Self {
        Self {
            node_id: None,
            shader,
            pipeline: None,
            bind_group_layout: None,
            sampler: None,
            lut: None,
            exposure,
            night: None,
            lit_id,
            debug_overlay_id,
            surface_id,
            surface_format,
            debug_flags,
        }
    }

    fn create(&mut self, device: &wgpu::Device) {
        let shader_module = self.shader.compile(device).expect("present shader compilation failed");
        let texture = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            count: None,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { multisampled: false, view_dimension, sample_type: wgpu::TextureSampleType::Float { filterable: true } },
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present_bgl"),
            entries: &[
                texture(0, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    count: None,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                },
                texture(2, wgpu::TextureViewDimension::D2),
                texture(3, wgpu::TextureViewDimension::D3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    count: None,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        self.pipeline = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &shader_module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState { format: self.surface_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        }));
        self.bind_group_layout = Some(bind_group_layout);
        self.sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("present_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }));

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("present_lut"),
            size: wgpu::Extent3d { width: LUT_SIZE, height: LUT_SIZE, depth_or_array_layers: LUT_SIZE },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: LUT_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let grading = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present_grading"),
            size: size_of::<Grading>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present_lut_bake"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: LUT_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        // `cs_lut` declares its resources in group 1; group 0 is the fragment stage's.
        let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("present_empty"), entries: &[] });
        let bake = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("present_lut_bake"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("present_lut_bake"),
                bind_group_layouts: &[Some(&empty), Some(&bake_layout)],
                immediate_size: 0,
            })),
            module: &shader_module,
            entry_point: Some("cs_lut"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bake_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present_lut_bake"),
            layout: &bake_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: grading.as_entire_binding() },
            ],
        });
        self.night = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present_night_vision"),
            size: size_of::<NightVision>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.lut = Some(Lut { view, bake, bake_group, grading, baked: None });
    }
}

impl PassDesc for PresentPass {
    fn name(&self) -> &'static str {
        "present"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.lit_id, self.debug_overlay_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.surface_id]
    }
}

impl Pass for PresentPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        if self.pipeline.is_none() {
            self.create(device);
        }
        let surface_view = ctx.views[&self.surface_id];
        let lit_view = ctx.views[&self.lit_id];
        let Some(&debug_view) = ctx.views.get(&self.debug_overlay_id) else { return };
        let (Some(pipeline), Some(bgl), Some(sampler), Some(night), Some(lut)) =
            (&self.pipeline, &self.bind_group_layout, &self.sampler, &self.night, &mut self.lut)
        else {
            return;
        };

        let (grading, view) = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            (Grading::of(&flags), flags.view)
        };
        let vision = if view == GBufferView::Lit { night_vision(world, &self.exposure) } else { NightVision::default() };
        queue.write_buffer(night, 0, bytemuck::bytes_of(&vision));
        if lut.baked != Some(grading) {
            queue.write_buffer(&lut.grading, 0, bytemuck::bytes_of(&grading));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("present_lut_bake"), timestamp_writes: None });
            pass.set_pipeline(&lut.bake);
            pass.set_bind_group(1, &lut.bake_group, &[]);
            pass.dispatch_workgroups(LUT_SIZE / 4, LUT_SIZE / 4, LUT_SIZE / 4);
            drop(pass);
            lut.baked = Some(grading);
        }

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(lit_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(debug_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&lut.view) },
                wgpu::BindGroupEntry { binding: 4, resource: night.as_entire_binding() },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { store: wgpu::StoreOp::Store, load: wgpu::LoadOp::Clear(wgpu::Color::BLACK) },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        let [x, y, w, h] = ctx.output;
        pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Mat3, b: &Mat3, tolerance: f32) -> bool {
        (0..3).all(|r| (0..3).all(|c| (a[r][c] - b[r][c]).abs() < tolerance))
    }

    #[test]
    fn neutral_white_balance_is_the_identity() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(close(&white_balance(NEUTRAL_KELVIN, 0.0), &identity, 2e-3));
    }

    #[test]
    fn warm_light_is_cooled_and_tint_adds_magenta() {
        let gray = [1.0, 1.0, 1.0];
        let [r, _, b] = apply(&white_balance(3000.0, 0.0), gray);
        assert!(b > r, "a 3000 K setting cools: {r} {b}");
        let [r, g, b] = apply(&white_balance(NEUTRAL_KELVIN, 1.0), gray);
        assert!(g < r && g < b, "positive tint takes green out: {r} {g} {b}");
    }

    #[test]
    fn planckian_locus_matches_known_points() {
        let [x, y] = planckian_xy(6500.0);
        assert!((x - 0.3135).abs() < 0.002 && (y - 0.3237).abs() < 0.002, "{x} {y}");
        let [x, y] = planckian_xy(2856.0);
        assert!((x - 0.4476).abs() < 0.002 && (y - 0.4074).abs() < 0.002, "illuminant A: {x} {y}");
    }
}
