use bytemuck::{Pod, Zeroable};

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
    pub _pad: u32,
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
    pub view:     GBufferView,

    pub show_bvh:        bool,
    pub bvh_leaves_only: bool,
    pub show_probes:     bool,
    pub show_grid:       bool,
    pub show_texture_aliasing: bool,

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
}

impl Default for RenderDebugFlags {
    fn default() -> Self {
        Self {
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
            shadow_mask: true,
            view:     GBufferView::Lit,

            show_bvh:        false,
            bvh_leaves_only: false,
            show_probes:     false,
            show_grid:       false,
            show_texture_aliasing: false,

            ddgi_hysteresis:    0.97,
            ddgi_normal_bias:   0.2,
            ddgi_view_bias:     0.1,
            ddgi_probe_spacing: 5.0,
            ddgi_grid_anchor:      [0.0, 0.0, 0.0],
            ddgi_indirect_intensity: 1.0,
            ddgi_bounce: 1.0,
            ddgi_update_interval: 2,
        }
    }
}

impl RenderDebugFlags {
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
            _pad: 0,
        }
    }
}
