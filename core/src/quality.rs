//! Rendering quality presets: a named tier per hardware target, each a set of setting values a
//! project can tune (saved in `project.json`) and the renderer applies
//! (`rendering::debug_flags::RenderDebugFlags::set_quality`).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize), serde(rename_all = "lowercase"))]
pub enum QualityTier {
    Low,
    Medium,
    High,
    #[default]
    Ultra,
}

impl QualityTier {
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    /// The tier whose label is `name`, ignoring case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.label().eq_ignore_ascii_case(name))
    }
}

/// The value of every setting a tier controls. Fields missing from a saved preset take Ultra's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize), serde(default))]
pub struct QualityPreset {
    pub ssr: bool,
    pub traced_reflections: bool,
    pub reflection_probe: bool,
    pub ambient_occlusion: bool,
    pub contact_shadows: bool,
    /// Half-resolution shadow mask for the most important local lights.
    pub shadow_mask: bool,
    pub taa: bool,
    pub bloom: bool,
    pub motion_blur: bool,
    /// Screen-space subsurface scattering for skin and wax.
    pub subsurface: bool,
    /// Parallax relief on surfaces with a height map; drawn flat without.
    pub relief: bool,
    /// Shadowed lights that get the mask's PCSS and contact shadows (0–4).
    pub shadow_mask_lights: u32,
    /// Local shadow pages rendered per frame beyond the pinned coarse ones (0–64).
    pub shadow_page_budget: u32,
    /// Frames between DDGI probe updates.
    pub ddgi_update_interval: u32,
    /// Share of the output resolution the scene renders at, in percent (50–100); `present`
    /// upscales the rest.
    pub render_scale: u32,
    /// Rays each DDGI probe traces per update (1–128).
    pub ddgi_rays_per_probe: u32,
    /// Local lights that cast shadows at all, most important first (0–32).
    pub max_shadowed_lights: u32,
    /// Flat emissive meshes turned into area lights, brightest first (0–32).
    pub max_emissive_lights: u32,
    /// Skinned mesh triangles re-posed in the GI BVH per frame; 0 keeps their first pose.
    pub skin_refit_triangles: u32,
    /// GPU memory (MiB) the streamed scene's geometry and textures may hold; past it the cells
    /// farthest from the camera unload. Read by the player, not the renderer.
    pub streaming_memory_mb: u32,
    /// Optional levels of streamed content loaded (0–3: none, high, high and medium, all), as
    /// nodes mark them (`blackbird_streaming`). Read by the player.
    pub streaming_optional_levels: u32,
    /// Metres the sun's sharp shadow cascades reach; past it a coarse cached cascade takes over.
    pub shadow_distance: u32,
    /// Most steps a cloud ray takes through the layer.
    pub cloud_steps: u32,
    /// Side of the pixel blocks clouds march one pixel of per frame (1–4); the rest reproject.
    pub cloud_checker: u32,
    /// Frames between cloud shadow map updates.
    pub cloud_shadow_interval: u32,
    /// Steps through the height fog past its froxel volume, for the sun and for each spot light's beam
    /// (0: lit by its colour alone).
    pub far_fog_steps: u32,
    /// How far still meshes are simplified for ray tracing, in percent of the built-in amount (0–200);
    /// 0 traces them in full.
    pub trace_simplification: u32,
    /// The sea's waves (0–3): how fine they are and how finely its surface follows them.
    pub water_detail: u32,
    /// What the sea mirrors of the scene traced at half resolution; the sky in it stays sharp.
    pub half_water_reflections: bool,
}

impl QualityPreset {
    /// The built-in values for `tier`: Low targets 1080p at 60 fps on a GTX 970, Ultra is everything
    /// at full.
    pub fn defaults(tier: QualityTier) -> Self {
        let (detail, shadow_mask_lights, shadow_page_budget, ddgi_update_interval) = match tier {
            QualityTier::Low => (false, 1, 16, 4),
            QualityTier::Medium => (true, 2, 32, 3),
            QualityTier::High => (true, 3, 48, 2),
            QualityTier::Ultra => (true, 4, 64, 2),
        };
        let (render_scale, ddgi_rays_per_probe, max_shadowed_lights, max_emissive_lights) = match tier {
            QualityTier::Low => (75, 64, 12, 16),
            QualityTier::Medium => (90, 96, 20, 24),
            QualityTier::High | QualityTier::Ultra => (100, 128, 32, 32),
        };
        let (skin_refit_triangles, streaming_memory_mb, streaming_optional_levels, shadow_distance) = match tier {
            QualityTier::Low => (10_000, 1024, 1, 150),
            QualityTier::Medium => (20_000, 1536, 2, 200),
            QualityTier::High => (35_000, 2048, 3, 300),
            QualityTier::Ultra => (50_000, 3072, 3, 400),
        };
        let (cloud_steps, cloud_checker, cloud_shadow_interval, far_fog_steps) = match tier {
            QualityTier::Low => (48, 4, 16, 0),
            QualityTier::Medium => (64, 4, 8, 6),
            QualityTier::High => (96, 2, 4, 8),
            QualityTier::Ultra => (128, 2, 4, 12),
        };
        Self {
            ssr: true,
            traced_reflections: detail,
            reflection_probe: true,
            ambient_occlusion: true,
            contact_shadows: detail,
            shadow_mask: true,
            taa: true,
            bloom: true,
            motion_blur: true,
            subsurface: true,
            relief: detail,
            shadow_mask_lights,
            shadow_page_budget,
            ddgi_update_interval,
            render_scale,
            ddgi_rays_per_probe,
            max_shadowed_lights,
            max_emissive_lights,
            skin_refit_triangles,
            streaming_memory_mb,
            streaming_optional_levels,
            shadow_distance,
            cloud_steps,
            cloud_checker,
            cloud_shadow_interval,
            far_fog_steps,
            trace_simplification: 100,
            water_detail: tier as u32,
            half_water_reflections: matches!(tier, QualityTier::Low | QualityTier::Medium),
        }
    }
}

impl Default for QualityPreset {
    fn default() -> Self {
        Self::defaults(QualityTier::Ultra)
    }
}

/// One preset per tier. Tiers missing from a saved set take their built-in values.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize), serde(default))]
pub struct QualityPresets {
    pub low: QualityPreset,
    pub medium: QualityPreset,
    pub high: QualityPreset,
    pub ultra: QualityPreset,
}

impl Default for QualityPresets {
    fn default() -> Self {
        Self {
            low: QualityPreset::defaults(QualityTier::Low),
            medium: QualityPreset::defaults(QualityTier::Medium),
            high: QualityPreset::defaults(QualityTier::High),
            ultra: QualityPreset::defaults(QualityTier::Ultra),
        }
    }
}

impl QualityPresets {
    pub fn get(&self, tier: QualityTier) -> &QualityPreset {
        match tier {
            QualityTier::Low => &self.low,
            QualityTier::Medium => &self.medium,
            QualityTier::High => &self.high,
            QualityTier::Ultra => &self.ultra,
        }
    }

    pub fn get_mut(&mut self, tier: QualityTier) -> &mut QualityPreset {
        match tier {
            QualityTier::Low => &mut self.low,
            QualityTier::Medium => &mut self.medium,
            QualityTier::High => &mut self.high,
            QualityTier::Ultra => &mut self.ultra,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_parse_by_label() {
        for tier in QualityTier::ALL {
            assert_eq!(QualityTier::from_name(&tier.label().to_uppercase()), Some(tier));
        }
        assert_eq!(QualityTier::from_name("epic"), None);
    }
}
