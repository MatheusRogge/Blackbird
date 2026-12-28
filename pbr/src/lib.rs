use std::sync::{Arc, RwLock};

use rendering::{
    debug_flags::RenderDebugFlags,
    graph::RenderGraph,
    light::{SharedShadowCasters, emissive::SharedEmissiveLights, virtual_shadow::SharedPageRequests},
    pass::{
        ao::AoPass,
        shadow_pages::ShadowPagesPass,
        bvh_upload::BvhUploadPass,
        camera::CameraPass,
        clouds::CloudsPass,
        cluster_assignment::ClusterAssignmentPass,
        debug_overlay::DebugOverlayPass,
        fullscreen::{FullscreenInput, FullscreenPass},
        gbuffer::{GBufferOutputs, GBufferPass},
        light_upload::LightUploadPass,
        lighting::LightingPass,
        ocean_sim::OceanSimPass,
        particle_sim::ParticleSimPass,
        particles::ParticlesPass,
        distant_lights::DistantLightsPass,
        bloom::BloomPass,
        dof::DofPass,
        motion_blur::MotionBlurPass,
        exposure::{ExposurePass, SharedExposure},
        present::PresentPass,
        probe_atlas::{ProbeAtlasPass, ProbeGridConfig},
        probe_trace::ProbeTracePass,
        probe_update::ProbeUpdatePass,
        reflection_probe::ReflectionProbePass,
        reflection_trace::{ReflectionTraceInputs, ReflectionTracePass},
        prev_frame::{FrameHistory, PrevFramePass},
        ssr::{SsrInputs, SsrPass},
        ssr_temporal::SsrTemporalPass,
        sss::SssPass,
        far_beams::FarBeamsPass,
        fog_volume::FogVolumePass,
        taa::TaaPass,
        shadow::ShadowPass,
        sky::SkyPass,
        transparent::TransparentPass,
        water::WaterPass,
    },
    renderer::RenderGraphBuilder,
    resource::ResourceId,
    shader::ShaderAsset,
    wgpu,
};

#[derive(Default)]
pub struct RenderGraphPBRBuilder {
    debug_flags: Option<Arc<RwLock<RenderDebugFlags>>>,
}

impl RenderGraphPBRBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_debug_flags(mut self, flags: Arc<RwLock<RenderDebugFlags>>) -> Self {
        self.debug_flags = Some(flags);
        self
    }
}

impl RenderGraphBuilder for RenderGraphPBRBuilder {
    fn build(
        self,
        device: &wgpu::Device,
        surface_config: &wgpu::SurfaceConfiguration,
    ) -> (RenderGraph, ResourceId) {
        let mut graph = RenderGraph::default();
        if let Some(flags) = self.debug_flags {
            graph.debug_flags = flags;
        }

        let surface_view_id = graph.create_external_resource();
        let lighting = ShaderAsset::from_raw(include_str!("../shaders/lighting.wgsl"));

        let debug_flags = graph.debug_flags_arc();
        let (camera_pass, camera_buffer_id) = CameraPass::new(&mut graph, Arc::clone(&debug_flags));
        let camera_node_id = graph.add_pass(device, camera_pass);

        let shadow_casters: SharedShadowCasters = Arc::default();
        let emissive_lights: SharedEmissiveLights = Arc::default();
        let page_requests: SharedPageRequests = Arc::default();
        let exposure: SharedExposure = Arc::default();
        let (light_upload_pass, light_buffers) =
            LightUploadPass::new(&mut graph, Arc::clone(&debug_flags), Arc::clone(&shadow_casters), Arc::clone(&emissive_lights), Arc::clone(&exposure));
        graph.add_pass(device, light_upload_pass);

        let (bvh_pass, bvh_outputs) = BvhUploadPass::new(&mut graph, emissive_lights);
        graph.add_pass(device, bvh_pass);

        let (probe_atlas_pass, probe_atlas_outputs) =
            ProbeAtlasPass::new(&mut graph, ProbeGridConfig::default(), std::sync::Arc::clone(&debug_flags));
        graph.add_pass(device, probe_atlas_pass);

        let (probe_trace_pass, probe_trace_outputs) = ProbeTracePass::new(
            &mut graph,
            &bvh_outputs,
            &probe_atlas_outputs,
            &light_buffers,
            ShaderAsset::from_raw(include_str!("../shaders/probe_trace.wgsl")),
        );
        graph.add_pass(device, probe_trace_pass);

        let probe_update_pass = ProbeUpdatePass::new(
            &mut graph,
            &probe_atlas_outputs,
            &probe_trace_outputs,
            &light_buffers,
            ShaderAsset::from_raw(include_str!("../shaders/probe_update.wgsl")),
        );
        graph.add_pass(device, probe_update_pass);

        let (shadow_pass, shadow_outputs) =
            ShadowPass::new(&mut graph, ShaderAsset::from_raw(include_str!("../shaders/shadow.wgsl")), light_buffers.shadowed_buffer_id, shadow_casters, Arc::clone(&page_requests));
        graph.add_pass(device, shadow_pass);
        graph.add_pass(
            device,
            SkyPass::new(&light_buffers, &shadow_outputs, camera_buffer_id, ShaderAsset::from_raw(include_str!("../shaders/sky.wgsl")), Arc::clone(&debug_flags)),
        );

        let (gbuffer_pass, gbuffer_outputs) = GBufferPass::new(
            &mut graph,
            camera_node_id,
            camera_buffer_id,
            &shadow_outputs,
            surface_config,
            ShaderAsset::from_raw(include_str!("../shaders/gbuffer.wgsl")),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, gbuffer_pass);
        graph.add_pass(
            device,
            ShadowPagesPass::new(gbuffer_outputs.depth_id, camera_buffer_id, shadow_outputs.local_shadow_params_id, page_requests),
        );

        let (ao_pass, ao_outputs) = AoPass::new(
            &mut graph,
            gbuffer_outputs.depth_id,
            gbuffer_outputs.normal_id,
            gbuffer_outputs.material_id,
            camera_buffer_id,
            ShaderAsset::from_raw(include_str!("../shaders/ao.wgsl")),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, ao_pass);

        let (cluster_pass, cluster_outputs) =
            ClusterAssignmentPass::new(&mut graph, &light_buffers, ShaderAsset::from_raw(include_str!("../shaders/cluster_assignment.wgsl")), Arc::clone(&exposure));
        graph.add_pass(device, cluster_pass);

        let (reflection_probe_pass, reflection_outputs) = ReflectionProbePass::new(
            &mut graph,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            lighting.clone(),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, reflection_probe_pass);

        let (lighting_pass, lighting_outputs) = LightingPass::new(
            &mut graph,
            &gbuffer_outputs,
            &ao_outputs,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            &reflection_outputs,
            surface_config,
            lighting.clone(),
            std::sync::Arc::clone(&debug_flags),
        );
        graph.add_pass(device, lighting_pass);

        let sss_pass = SssPass::new(
            &mut graph,
            &lighting_outputs,
            &gbuffer_outputs,
            camera_buffer_id,
            ShaderAsset::from_raw(include_str!("../shaders/sss.wgsl")),
            Arc::clone(&debug_flags),
        );
        let sss_uniform_id = sss_pass.uniform_id;
        graph.add_pass(device, sss_pass);

        let (ocean_pass, ocean_outputs) =
            OceanSimPass::new(&mut graph, ShaderAsset::from_raw(include_str!("../shaders/ocean_sim.wgsl")), Arc::clone(&debug_flags));
        graph.add_pass(device, ocean_pass);
        let (water_pass, water_outputs) = WaterPass::new(
            &mut graph,
            &ocean_outputs,
            &bvh_outputs,
            &gbuffer_outputs,
            &ao_outputs,
            &lighting_outputs,
            sss_uniform_id,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            &reflection_outputs,
            lighting.clone(),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, water_pass);
        // What is in view, the sea included, for the passes that don't need the opaque scene alone.
        let visible = GBufferOutputs { depth_id: water_outputs.depth_id, velocity_id: water_outputs.velocity_id, ..gbuffer_outputs };

        let (fog_volume_pass, fog_volume_id) = FogVolumePass::new(
            &mut graph,
            &lighting_outputs,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            &reflection_outputs,
            lighting.clone(),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, fog_volume_pass);

        let (far_beams_pass, far_beams_id) = FarBeamsPass::new(
            &mut graph,
            visible.depth_id,
            &lighting_outputs,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            &reflection_outputs,
            lighting.clone(),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, far_beams_pass);

        let (clouds_pass, clouds_id) = CloudsPass::new(
            &mut graph,
            camera_buffer_id,
            gbuffer_outputs.depth_id,
            cluster_outputs.cluster_params_id,
            &light_buffers,
            ShaderAsset::from_raw(include_str!("../shaders/clouds.wgsl")),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, clouds_pass);

        let prev_frame = FrameHistory::default();
        let prev_glass_frame = FrameHistory::default();
        let (ssr_pass, ssr_id, ssr_ray_length_id) = SsrPass::new(
            &mut graph,
            SsrInputs {
                depth_id: gbuffer_outputs.depth_id,
                normal_id: gbuffer_outputs.normal_id,
                lit_id: lighting_outputs.lit_id,
                specular_weight_id: lighting_outputs.specular_weight_id,
                camera_buffer_id,
                debug_flags_id: lighting_outputs.debug_flags_id,
                prev_frame: prev_frame.clone(),
                glass_depth_id: ao_outputs.glass_depth_id,
                prev_glass_frame: prev_glass_frame.clone(),
            },
            ShaderAsset::from_raw(include_str!("../shaders/ssr.wgsl")),
        );
        graph.add_pass(device, ssr_pass);

        let (reflection_trace_pass, reflection_id, reflection_ray_length_id) = ReflectionTracePass::new(
            &mut graph,
            ReflectionTraceInputs {
                gbuffer: &gbuffer_outputs,
                lighting: &lighting_outputs,
                bvh: &bvh_outputs,
                ssr_id,
                ssr_ray_length_id,
                cluster: &cluster_outputs,
                light_buffers: &light_buffers,
                shadow: &shadow_outputs,
                probe_atlas: &probe_atlas_outputs,
                camera_buffer_id,
                reflection: &reflection_outputs,
            },
            lighting.clone(),
        );
        graph.add_pass(device, reflection_trace_pass);

        let (ssr_temporal_pass, ssr_resolved_id) = SsrTemporalPass::new(
            &mut graph,
            reflection_id,
            reflection_ray_length_id,
            gbuffer_outputs.depth_id,
            lighting_outputs.specular_weight_id,
            camera_buffer_id,
            ShaderAsset::from_raw(include_str!("../shaders/ssr_temporal.wgsl")),
        );
        graph.add_pass(device, ssr_temporal_pass);

        let (composite_pass, composite_id) = FullscreenPass::new(
            &mut graph,
            "composite",
            vec![
                FullscreenInput::Color(lighting_outputs.lit_id),
                FullscreenInput::Color(lighting_outputs.specular_weight_id),
                FullscreenInput::Color(lighting_outputs.specular_fallback_id),
                FullscreenInput::Color(ssr_resolved_id),
                FullscreenInput::Depth(gbuffer_outputs.depth_id),
                FullscreenInput::Color(ssr_id),
                FullscreenInput::Volume(light_buffers.aerial_perspective_id),
                FullscreenInput::Volume(fog_volume_id),
                FullscreenInput::Color(clouds_id),
                FullscreenInput::Color(light_buffers.cloud_shadow_id),
                FullscreenInput::Color(far_beams_id),
                FullscreenInput::Color(light_buffers.sky_panorama_id),
                FullscreenInput::DepthArray(shadow_outputs.shadow_map_id),
                FullscreenInput::Depth(visible.depth_id),
            ],
            vec![
                lighting_outputs.debug_flags_id,
                camera_buffer_id,
                cluster_outputs.cluster_params_id,
                light_buffers.cloud_shadow_params_id,
                shadow_outputs.shadow_params_id,
            ],
            wgpu::TextureFormat::Rgba16Float,
            ShaderAsset::from_raw(include_str!("../shaders/composite.wgsl")),
        );
        graph.add_pass(device, composite_pass);
        graph.add_pass(device, PrevFramePass::new(composite_id, wgpu::TextureFormat::Rgba16Float, prev_frame));

        let (transparent_pass, transparent_id) = TransparentPass::new(
            &mut graph,
            composite_id,
            &visible,
            &ao_outputs,
            &lighting_outputs,
            &bvh_outputs,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            &reflection_outputs,
            fog_volume_id,
            lighting.clone(),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, transparent_pass);
        graph.add_pass(device, PrevFramePass::new(transparent_id, wgpu::TextureFormat::Rgba16Float, prev_glass_frame));

        let (particle_sim_pass, particle_outputs) =
            ParticleSimPass::new(
                &mut graph,
                visible.depth_id,
                visible.normal_id,
                camera_buffer_id,
                &shadow_outputs,
                ShaderAsset::from_raw(include_str!("../shaders/particle_sim.wgsl")),
                Arc::clone(&debug_flags),
            );
        graph.add_pass(device, particle_sim_pass);

        let (particles_pass, particles_id) = ParticlesPass::new(
            &mut graph,
            transparent_id,
            &particle_outputs,
            &visible,
            &lighting_outputs,
            &cluster_outputs,
            &light_buffers,
            &shadow_outputs,
            &probe_atlas_outputs,
            camera_buffer_id,
            &reflection_outputs,
            fog_volume_id,
            lighting,
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, particles_pass);
        let (distant_lights_pass, distant_lights_id) = DistantLightsPass::new(
            &mut graph,
            particles_id,
            visible.depth_id,
            camera_buffer_id,
            Arc::clone(&exposure),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, distant_lights_pass);
        graph.add_pass(device, ExposurePass::new(distant_lights_id, Arc::clone(&exposure)));

        let (taa_pass, taa_id) = TaaPass::new(&mut graph, distant_lights_id, visible.depth_id, visible.velocity_id, camera_buffer_id, Arc::clone(&debug_flags));
        graph.add_pass(device, taa_pass);

        let (motion_blur_pass, motion_blur_id) = MotionBlurPass::new(
            &mut graph,
            taa_id,
            visible.depth_id,
            visible.velocity_id,
            camera_buffer_id,
            ShaderAsset::from_raw(include_str!("../shaders/motion_blur.wgsl")),
            Arc::clone(&debug_flags),
        );
        graph.add_pass(device, motion_blur_pass);

        let (dof_pass, dof_id) =
            DofPass::new(&mut graph, motion_blur_id, visible.depth_id, camera_buffer_id, ShaderAsset::from_raw(include_str!("../shaders/dof.wgsl")));
        graph.add_pass(device, dof_pass);

        let (bloom_pass, bloom_id) =
            BloomPass::new(&mut graph, dof_id, ShaderAsset::from_raw(include_str!("../shaders/bloom.wgsl")), Arc::clone(&debug_flags));
        graph.add_pass(device, bloom_pass);

        let (debug_overlay_pass, debug_overlay_outputs) = DebugOverlayPass::new(
            &mut graph,
            bvh_outputs.nodes_id,
            bvh_outputs.info_id,
            camera_buffer_id,
            probe_atlas_outputs.probe_params_id,
            bvh_outputs.node_count,
            Arc::clone(&debug_flags),
            ShaderAsset::from_raw(include_str!("../shaders/debug_overlay.wgsl")),
        );
        graph.add_pass(device, debug_overlay_pass);

        let present_pass = PresentPass::new(
            bloom_id,
            debug_overlay_outputs.debug_overlay_id,
            surface_view_id,
            surface_config.format,
            ShaderAsset::from_raw(include_str!("../shaders/present.wgsl")),
            exposure,
            debug_flags,
        );
        graph.add_pass(device, present_pass);

        (graph, surface_view_id)
    }
}
