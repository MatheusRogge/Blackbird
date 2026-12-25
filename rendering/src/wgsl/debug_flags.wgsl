struct DebugFlags {
    disable_albedo:   u32,
    disable_indirect: u32,
    disable_direct:   u32,
    disable_shadows:  u32,
    // 0 lit, 1 albedo, 2 normal, 3 material, 4 emissive, 5 local shadows, 6 shadow detail, 7 AO,
    // 8 indirect diffuse; 9–11 are drawn by composite.wgsl (rendering::debug_flags::GBufferView).
    view:             u32,
    disable_specular: u32,
    disable_reflections: u32,
    disable_ssr:      u32,
    disable_contact_shadows: u32,
    disable_shadow_mask: u32,
    disable_traced_reflections: u32,
    // Sunlit steps composite.wgsl takes through the height fog past its froxel volume (0: unlit).
    far_fog_steps: u32,
}
