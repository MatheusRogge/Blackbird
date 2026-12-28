use bytemuck::{Pod, Zeroable};
pub use engine_core::quality::{QualityPreset, QualityPresets, QualityTier};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DebugFlagsGpu {
    pub disable_albedo:   u32,
    pub disable_indirect: u32,
    pub disable_direct:   u32,
    pub disable_shadows:  u32,
    pub view:             u32,
    pub disable_specular: u32,
    pub disable_reflections: u32,
    pub disable_ssr:      u32,
    pub disable_contact_shadows: u32,
    pub disable_shadow_mask: u32,
    pub disable_traced_reflections: u32,
    pub far_fog_steps: u32,
}

/// What the `lighting` pass outputs: the lit image, or one G-buffer target as-is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GBufferView {
    #[default]
    Lit,
    Albedo,
    Normal,
    /// R = roughness, G = metallic, B = ambient occlusion.
    Material,
    /// Emitted radiance, exposed.
    Emissive,
    /// Cube shadow map visibility of the first three shadowed local lights, one per channel.
    LocalShadows,
    /// Virtual shadow map mip each pixel's local shadow resolved to, for the most important
    /// shadowed light reaching it: red = mip 0 (finest) through violet = the coarsest page.
    ShadowDetail,
    /// Screen-space AO × the material's AO, as it scales indirect light.
    AmbientOcclusion,
    /// Indirect diffuse light alone (DDGI probes × albedo × AO, plus diffuse transmission), exposed.
    IndirectDiffuse,
    /// The `ssr` pass's screen-space hits (premultiplied by their confidence), before the traced
    /// fill-in, temporal accumulation and blur. Drawn by `composite`.
    Ssr,
    /// The reflections `composite` adds to `lit`, alone.
    Reflections,
    /// Where each reflecting pixel's reflection comes from: green = SSR, blue = ray-traced
    /// (`reflection_trace`), red = the probe fallback. Drawn by `composite`.
    ReflectionSources,
}

impl GBufferView {
    pub const ALL: [Self; 12] = [
        Self::Lit,
        Self::Albedo,
        Self::Normal,
        Self::Material,
        Self::Emissive,
        Self::AmbientOcclusion,
        Self::IndirectDiffuse,
        Self::Ssr,
        Self::Reflections,
        Self::ReflectionSources,
        Self::LocalShadows,
        Self::ShadowDetail,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Lit => "Lit",
            Self::Albedo => "Albedo",
            Self::Normal => "Normal",
            Self::Material => "Roughness / metallic / AO",
            Self::Emissive => "Emissive",
            Self::LocalShadows => "Local light shadows",
            Self::ShadowDetail => "Local shadow detail",
            Self::AmbientOcclusion => "Ambient occlusion",
            Self::IndirectDiffuse => "Indirect diffuse (GI)",
            Self::Ssr => "Screen-space reflections",
            Self::Reflections => "Reflections",
            Self::ReflectionSources => "Reflection sources",
        }
    }
}

pub struct RenderDebugFlags {
    /// The tier last applied by `set_quality`. The settings it set can be changed afterwards.
    pub quality: QualityTier,
    /// What each tier sets (the project's, in the editor and the player).
    pub presets: QualityPresets,
    pub albedo:   bool,
    pub indirect: bool,
    pub direct:   bool,
    pub shadows:  bool,
    pub specular: bool,
    /// Area lights generated from flat emissive meshes (`light_upload`).
    pub emissive_lights: bool,
    /// SSR and the probe fallback. Direct highlights stay.
    pub reflections: bool,
    /// Screen-space reflections only: with this off, reflections come from the probe fallback alone.
    pub ssr: bool,
    /// Reflection rays traced through the GI's BVH where SSR found nothing (`reflection_trace`).
    /// Off: those pixels take the probe (or DDGI) fallback.
    pub traced_reflections: bool,
    /// The camera-following reflection probe (`reflection_probe` pass): with this off, reflections
    /// SSR misses fall back to DDGI irradiance around the reflection vector.
    pub reflection_probe: bool,
    /// Particle emitters (`particle_sim` + `particles`).
    pub particles: bool,
    /// Screen-space ambient occlusion of indirect light (`ao` pass).
    pub ambient_occlusion: bool,
    /// Short screen-space shadow rays toward the sky light and shadowed local lights (`lighting`).
    pub contact_shadows: bool,
    /// Local light shadows (maps and contact) of the most important lights at half resolution,
    /// upsampled (`lighting`'s shadow mask). Off: every pixel looks its shadows up itself.
    pub shadow_mask: bool,
    /// Temporal anti-aliasing (`taa`) and the camera jitter it resolves.
    pub taa: bool,
    /// Physically based bloom (`bloom`).
    pub bloom: bool,
    /// Share of the light bloom scatters (0.04 is a lens's few percent).
    pub bloom_intensity: f32,
    /// Moving things smear over the shutter's open time (`motion_blur`).
    pub motion_blur: bool,
    /// Subsurface materials' diffuse light scatters under the surface (`sss`).
    pub subsurface: bool,
    /// Surfaces with a height map get parallax relief (`gbuffer`'s `fs_relief`).
    pub relief: bool,
    /// Camera motion smears too, not just moving objects.
    pub camera_motion_blur: bool,
    /// The weather's fog, if it has any.
    pub fog: bool,
    /// Share of a frame the shutter is open, in degrees (360 = the whole frame), for cameras
    /// without a physical shutter speed.
    pub shutter_angle: f32,
    /// Colour temperature (K) of the light rendered as white (`present`'s LUT): lower values cool
    /// the image to neutralise warm light. 6500 is neutral.
    pub white_balance: f32,
    /// Green (−) to magenta (+) correction on top, −1 … 1.
    pub tint: f32,
    /// Saturation around luma after tone mapping; 1 keeps AgX's.
    pub saturation: f32,
    /// A power on the tone-mapped image; 1 keeps AgX's contrast.
    pub contrast: f32,
    /// Per-channel slope on the AgX-encoded image (ASC CDL), 1 = none.
    pub gain: [f32; 3],
    /// Per-channel offset on it, 0 = none.
    pub lift: [f32; 3],
    /// Per-channel power on it, times `contrast`, 1 = none.
    pub gamma: [f32; 3],
    /// How many of the most important shadowed lights get the shadow mask's PCSS and contact
    /// shadows (up to `light::SHADOW_MASK_LAYERS`); the rest get four bilinear taps.
    pub shadow_mask_lights: usize,
    /// Local shadow pages rendered per frame beyond the pinned coarse ones (`shadow`, up to its
    /// `LOCAL_PAGE_BUDGET`). Fewer leaves detail missing longer after a light or mesh moves.
    pub shadow_page_budget: usize,
    /// Local lights that cast shadows at all (`light_upload`, up to `light::MAX_SHADOWED_LIGHTS`).
    pub max_shadowed_lights: usize,
    /// Flat emissive meshes `light_upload` turns into area lights (up to the free area light slots).
    pub max_emissive_lights: usize,
    /// Share of the output the graph renders at, in percent (`Renderer`; `present` upscales).
    pub render_scale: u32,
    /// Skinned mesh triangles `bvh_upload` re-poses per frame; 0 keeps their first pose.
    pub skin_refit_triangles: usize,
    pub view:     GBufferView,

    pub show_bvh:        bool,
    pub bvh_leaves_only: bool,
    pub show_probes:     bool,
    pub show_grid:       bool,
    pub show_texture_aliasing: bool,
    /// Whether `DebugLayer`'s Render settings window is open, for hosts to open it from their own UI.
    pub show_render_settings: bool,

    pub ddgi_hysteresis:    f32,
    pub ddgi_normal_bias:   f32,
    pub ddgi_view_bias:     f32,
    pub ddgi_probe_spacing: f32,
    pub ddgi_grid_anchor:   [f32; 3],
    /// Multiplier on indirect diffuse light wherever the probes are sampled.
    pub ddgi_indirect_intensity: f32,
    /// Share of the probes' own irradiance their rays' hits reflect (`probe_trace`): 0 = a single
    /// bounce, 1 = every bounce.
    pub ddgi_bounce: f32,
    /// Frames between probe updates (`probe_trace` + `probe_update`). Multi-bounce light builds
    /// up one bounce per update, so fewer frames between them converge faster, at their cost on
    /// every update frame.
    pub ddgi_update_interval: u32,
    /// Rays each probe traces per update (`probe_trace`, up to `probe_atlas::RAYS_PER_PROBE`).
    pub ddgi_rays_per_probe: u32,
    /// Metres the sun's sharp cascades reach (`shadow`); past it a cached coarse cascade.
    pub shadow_distance: u32,
    /// Most steps a cloud ray takes through the layer (`clouds`).
    pub cloud_steps: u32,
    /// Side of the pixel blocks `clouds` marches one pixel of per frame (1–4).
    pub cloud_checker: u32,
    /// Frames between cloud shadow map updates (`clouds`).
    pub cloud_shadow_interval: u32,
    /// Sunlit steps `composite` takes through the height fog past its froxel volume (0: unlit).
    pub far_fog_steps: u32,
    /// Percent of `bvh_upload`'s built-in simplification of still meshes (0–200; 0: traced in full).
    pub trace_simplification: u32,
    /// How fine the sea is (0–3, `ocean::WaterDetail`).
    pub water_detail: u32,
    /// Trace the sea's reflections of the scene at half resolution (`water`; CPU only).
    pub half_water_reflections: bool,
}

impl Default for RenderDebugFlags {
    fn default() -> Self {
        Self {
            quality: QualityTier::Ultra,
            presets: QualityPresets::default(),
            albedo:   true,
            indirect: true,
            direct:   true,
            shadows:  true,
            specular: true,
            emissive_lights: true,
            reflections: true,
            ssr: true,
            traced_reflections: true,
            reflection_probe: true,
            particles: true,
            ambient_occlusion: true,
            contact_shadows: true,
            taa: true,
            bloom: true,
            bloom_intensity: 0.04,
            motion_blur: true,
            subsurface: true,
            relief: true,
            camera_motion_blur: false,
            fog: true,
            shutter_angle: 180.0,
            white_balance: 6500.0,
            tint: 0.0,
            saturation: 1.0,
            contrast: 1.0,
            gain: [1.0; 3],
            lift: [0.0; 3],
            gamma: [1.0; 3],
            shadow_mask: true,
            shadow_mask_lights: 4,
            shadow_page_budget: 64,
            max_shadowed_lights: 32,
            max_emissive_lights: 32,
            render_scale: 100,
            skin_refit_triangles: 50_000,
            view:     GBufferView::Lit,

            show_bvh:        false,
            bvh_leaves_only: false,
            show_probes:     false,
            show_grid:       false,
            show_texture_aliasing: false,
            show_render_settings: false,

            ddgi_hysteresis:    0.97,
            ddgi_normal_bias:   0.2,
            ddgi_view_bias:     0.1,
            ddgi_probe_spacing: 5.0,
            ddgi_grid_anchor:      [0.0, 0.0, 0.0],
            ddgi_indirect_intensity: 1.0,
            ddgi_bounce: 1.0,
            ddgi_update_interval: 2,
            ddgi_rays_per_probe: 128,
            shadow_distance: 400,
            cloud_steps: 128,
            cloud_checker: 2,
            cloud_shadow_interval: 4,
            far_fog_steps: 12,
            trace_simplification: 100,
            water_detail: 3,
            half_water_reflections: false,
        }
    }
}

/// A starting point for the colour grading (`RenderDebugFlags::set_look`): AgX's base look and two
/// of its common looks (Blender's Punchy; Golden, from Wrensch's AgX approximation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    Base,
    Punchy,
    Golden,
}

impl Look {
    pub const ALL: [Self; 3] = [Self::Base, Self::Punchy, Self::Golden];

    pub fn label(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::Punchy => "Punchy",
            Self::Golden => "Golden",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.label().eq_ignore_ascii_case(name))
    }

    /// Saturation, contrast, gain, lift, gamma.
    fn values(self) -> (f32, f32, [f32; 3], [f32; 3], [f32; 3]) {
        match self {
            Self::Base => (1.0, 1.0, [1.0; 3], [0.0; 3], [1.0; 3]),
            Self::Punchy => (1.4, 1.35, [1.0; 3], [0.0; 3], [1.0; 3]),
            Self::Golden => (1.3, 0.8, [1.0, 0.9, 0.5], [0.0; 3], [1.0; 3]),
        }
    }
}

impl RenderDebugFlags {
    /// Sets the grading's look controls (not white balance or tint) to `look`'s.
    pub fn set_look(&mut self, look: Look) {
        (self.saturation, self.contrast, self.gain, self.lift, self.gamma) = look.values();
    }

    /// The look the grading's look controls match, if any (else they were tweaked: "Custom").
    pub fn look(&self) -> Option<Look> {
        Look::ALL.into_iter().find(|l| l.values() == (self.saturation, self.contrast, self.gain, self.lift, self.gamma))
    }

    /// Applies `presets`' values for `tier`; settings no preset holds (debug views, GI tuning but
    /// its update interval) stay as they are.
    pub fn set_quality(&mut self, tier: QualityTier) {
        let p = *self.presets.get(tier);
        self.quality = tier;
        self.ssr = p.ssr;
        self.traced_reflections = p.traced_reflections;
        self.reflection_probe = p.reflection_probe;
        self.ambient_occlusion = p.ambient_occlusion;
        self.contact_shadows = p.contact_shadows;
        self.shadow_mask = p.shadow_mask;
        self.taa = p.taa;
        self.bloom = p.bloom;
        self.motion_blur = p.motion_blur;
        self.subsurface = p.subsurface;
        self.relief = p.relief;
        self.shadow_mask_lights = p.shadow_mask_lights as usize;
        self.shadow_page_budget = p.shadow_page_budget as usize;
        self.ddgi_update_interval = p.ddgi_update_interval;
        self.render_scale = p.render_scale;
        self.ddgi_rays_per_probe = p.ddgi_rays_per_probe;
        self.max_shadowed_lights = p.max_shadowed_lights as usize;
        self.max_emissive_lights = p.max_emissive_lights as usize;
        self.skin_refit_triangles = p.skin_refit_triangles as usize;
        self.shadow_distance = p.shadow_distance;
        self.cloud_steps = p.cloud_steps;
        self.cloud_checker = p.cloud_checker;
        self.cloud_shadow_interval = p.cloud_shadow_interval;
        self.far_fog_steps = p.far_fog_steps;
        self.trace_simplification = p.trace_simplification;
        self.water_detail = p.water_detail;
        self.half_water_reflections = p.half_water_reflections;
    }

    pub fn to_gpu(&self) -> DebugFlagsGpu {
        DebugFlagsGpu {
            disable_albedo:   !self.albedo as u32,
            disable_indirect: !self.indirect as u32,
            disable_direct:   !self.direct as u32,
            disable_shadows:  !self.shadows as u32,
            view:             self.view as u32,
            disable_specular: !self.specular as u32,
            disable_reflections: !self.reflections as u32,
            disable_ssr:      !self.ssr as u32,
            disable_contact_shadows: !self.contact_shadows as u32,
            disable_shadow_mask: !self.shadow_mask as u32,
            disable_traced_reflections: !self.traced_reflections as u32,
            far_fog_steps: self.far_fog_steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knobs(f: &RenderDebugFlags) -> QualityPreset {
        QualityPreset {
            ssr: f.ssr,
            traced_reflections: f.traced_reflections,
            reflection_probe: f.reflection_probe,
            ambient_occlusion: f.ambient_occlusion,
            contact_shadows: f.contact_shadows,
            shadow_mask: f.shadow_mask,
            taa: f.taa,
            bloom: f.bloom,
            motion_blur: f.motion_blur,
            subsurface: f.subsurface,
            relief: f.relief,
            shadow_mask_lights: f.shadow_mask_lights as u32,
            shadow_page_budget: f.shadow_page_budget as u32,
            ddgi_update_interval: f.ddgi_update_interval,
            render_scale: f.render_scale,
            ddgi_rays_per_probe: f.ddgi_rays_per_probe,
            max_shadowed_lights: f.max_shadowed_lights as u32,
            max_emissive_lights: f.max_emissive_lights as u32,
            skin_refit_triangles: f.skin_refit_triangles as u32,
            shadow_distance: f.shadow_distance,
            cloud_steps: f.cloud_steps,
            cloud_checker: f.cloud_checker,
            cloud_shadow_interval: f.cloud_shadow_interval,
            far_fog_steps: f.far_fog_steps,
            trace_simplification: f.trace_simplification,
            water_detail: f.water_detail,
            half_water_reflections: f.half_water_reflections,
            // Not a render flag: the player reads it from the preset.
            ..*f.presets.get(f.quality)
        }
    }

    #[test]
    fn default_flags_are_the_ultra_preset() {
        assert_eq!(knobs(&RenderDebugFlags::default()), QualityPreset::defaults(QualityTier::Ultra));
    }

    #[test]
    fn looks_round_trip_and_tweaks_are_custom() {
        let mut flags = RenderDebugFlags::default();
        assert_eq!(flags.look(), Some(Look::Base), "the defaults are base AgX");
        flags.set_look(Look::Punchy);
        assert_eq!((flags.look(), flags.saturation, flags.contrast), (Some(Look::Punchy), 1.4, 1.35));
        flags.gain[2] = 0.8;
        assert_eq!(flags.look(), None);
        assert_eq!(Look::from_name("GOLDEN"), Some(Look::Golden));
    }

    #[test]
    fn set_quality_applies_the_edited_preset() {
        let mut flags = RenderDebugFlags::default();
        flags.presets.low.shadow_page_budget = 7;
        flags.set_quality(QualityTier::Low);
        assert_eq!(knobs(&flags), flags.presets.low);
        assert_eq!(flags.quality, QualityTier::Low);
    }
}
