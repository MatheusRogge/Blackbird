#import camera
#import debug_flags
#import gbuffer
#import lights
#import bvh
#import probes
#import particles
#import local_shadows
#import model
#import ocean
#import rain
#import math
#import sky
#import ssr
#import surf

// GBuffer inputs
@group(0) @binding(0) var t_albedo:   texture_2d<f32>;
@group(0) @binding(1) var t_normal:   texture_2d<f32>;
@group(0) @binding(2) var t_material: texture_2d<f32>;
@group(0) @binding(3) var t_depth:    texture_depth_2d;
@group(0) @binding(4) var s_linear:   sampler;
// Emitted radiance (texture × factor × strength), not yet exposed.
@group(0) @binding(5) var t_emissive: texture_2d<f32>;
// The shading model's parameters (`#import gbuffer`), by the material target's alpha.
@group(0) @binding(15) var t_params: texture_2d<f32>;
// From the `ao` pass's glass prepass, for contact shadows: linear depth of the opaque surface (r)
// and of the nearest glass in front of it (g), 0 for none; and the light that glass lets through
// (rgb).
@group(0) @binding(17) var t_contact_depth: texture_2d<f32>;
@group(0) @binding(18) var t_glass_transmittance: texture_2d<f32>;
// Half-resolution shadow mask (`fs_shadow_mask`), a layer per masked light. Only `fs_main` reads
// it: the mask pass binds a placeholder here.
@group(0) @binding(19) var t_shadow_mask: texture_2d_array<f32>;

@group(3) @binding(0) var irradiance_atlas: texture_2d<f32>;
@group(3) @binding(1) var visibility_atlas:  texture_2d<f32>;
@group(3) @binding(2) var<uniform> probe_params: ProbeGridParams;
@group(3) @binding(3) var probe_sampler: sampler;
@group(3) @binding(4) var<uniform> camera: CameraUniform;

// Mirrors rendering::pass::reflection_probe::ReflectionProbeParams.
struct ReflectionProbeParams {
    // Per cube: xyz: world-space center it was captured from; w: 1 once captured.
    centers: array<vec4<f32>, 2>,
    max_lod: f32,
    // Share of cube 1 (t_reflection_b): the newer capture fades in over one capture cycle.
    blend:   f32,
}

// The camera-following reflection probe, GGX-prefiltered: mip = perceptual roughness × max_lod.
// rgb: unexposed radiance; a: distance from the center to what was captured in that direction.
// Two captures, crossfaded (see `blend`).
@group(3) @binding(5) var t_reflection: texture_cube<f32>;
@group(3) @binding(8) var t_reflection_b: texture_cube<f32>;
@group(3) @binding(6) var<uniform> reflection: ReflectionProbeParams;
@group(3) @binding(7) var s_reflection: sampler;
// The sky's radiance by direction (rendering::pass::sky), lit by the first sky light.
// The clear sky by direction from the sun (`sky_view_uv`), for the background, which composite
// lays the clouds over; and the sky with its clouds by world direction (`panorama_uv`).
@group(3) @binding(9) var t_sky_view: texture_2d<f32>;
@group(3) @binding(10) var t_sky: texture_2d<f32>;
// The sun's transmittance through the clouds (rendering::pass::clouds) and where it lies.
@group(3) @binding(11) var t_cloud_shadow: texture_2d<f32>;
@group(3) @binding(12) var<uniform> cloud_shadow: CloudShadow;

@group(4) @binding(0) var<uniform> debug: DebugFlags;

// Mirrors rendering::light::ShadowedLights. Lights point at their slot through `shadow_slot`; the
// slot's maps and the light they were rendered for are in `local_shadow.faces`.
struct ShadowedLights {
    count: u32,
    // The slot in each shadow mask layer (SHADOW_SLOT_NONE for none), and each slot's layer at
    // (slot / 4, slot % 4), SHADOW_SLOT_NONE if it has none.
    mask_slots: vec4<u32>,
    layer: array<vec4<u32>, 8>,
}


// Mirrors rendering::light::SHADOW_SLOT_NONE.
const SHADOW_SLOT_NONE: u32 = 0xffffffffu;

@group(4) @binding(1) var<uniform> shadowed: ShadowedLights;


// Widest blocker search and PCF kernel of a local light shadow, in texels of its face: 12 taps
// get sparse beyond this.
const MAX_PENUMBRA_TEXELS: f32 = 16.0;

// 12-tap Poisson disc on the unit disc, for local light shadow PCF. The first EARLY_OUT_TAPS
// spread around the whole disc (56°, 147°, 251°, 315°), since the search and the filter decide
// from them whether to stop.
const POISSON: array<vec2<f32>, 12> = array<vec2<f32>, 12>(
    vec2f( 0.519,  0.767), vec2f(-0.696,  0.457), vec2f(-0.322, -0.933),
    vec2f( 0.473, -0.480), vec2f(-0.326, -0.406), vec2f(-0.840, -0.074),
    vec2f(-0.203,  0.621), vec2f( 0.962, -0.195), vec2f( 0.185, -0.893),
    vec2f( 0.507,  0.064), vec2f( 0.896,  0.412), vec2f(-0.792, -0.598),
);
// Taps after which the blocker search stops if none found a blocker (lit), and the filter stops
// if all agree (fully lit or fully shadowed): most texels are one or the other, and the search
// was the costliest part of the shadow mask.
const EARLY_OUT_TAPS: u32 = 4u;

// Local light shadows are virtual shadow maps (rendering::light::virtual_shadow): each face is a
// VSM_SIZE² map with VSM_MIPS mips in VSM_PAGE² pages, of which the ones visible pixels asked for
// (rendering::pass::shadow_pages) are backed by physical pages of the atlas. `local_pages` holds a
// physical page + 1 per virtual page, 0 where none is resident; the coarsest mip always is.
const VSM_SIZE: f32 = 8192.0;
const VSM_PAGES0: u32 = 64u;
const VSM_MIPS: u32 = 7u;
const VSM_PAGES_PER_FACE: u32 = 5461u;
const VSM_PAGE: f32 = 128.0;
const VSM_POOL_SIDE: u32 = 32u;
@group(2) @binding(7) var<storage, read> local_pages: array<u32>;
// The mip the last `light_shadow` call resolved to (-1 if it had no map), for the Shadow detail
// debug view.
var<private> vsm_resolved_mip: f32 = -1.0;
// Moves `light_shadow`'s per-pixel noise. `fs_forward` moves it every frame `taa` can average:
// glass has no blurred shadow mask to hide it, and a highlight shows it as dots.
var<private> shadow_noise_offset: f32 = 0.0;

// Pages of the mips before `mip`: Σ (64 >> m)² = 4096 · (1 − 4^−mip) / (3/4), exact in integers.
fn vsm_mip_offset(mip: u32) -> u32 {
    return (16384u - (16384u >> (2u * mip))) / 3u;
}

// One resident page of a face at a given mip, for kernels whose taps mostly fall inside it.
struct VsmPage {
    // Physical page origin in the atlas, in pages.
    origin: vec2<f32>,
    // The page's coordinates at its mip, and the mip's pages per side.
    page: vec2<f32>,
    n: f32,
    mip: u32,
    resident: bool,
}

// The page under face UV `uv` at exactly `mip` (not resident: `resident` is false).
fn vsm_page(face_index: u32, uv: vec2<f32>, mip: u32) -> VsmPage {
    let n = VSM_PAGES0 >> mip;
    let page = min(vec2<u32>(clamp(uv, vec2f(0.0), vec2f(1.0)) * f32(n)), vec2<u32>(n - 1u));
    let entry = local_pages[face_index * VSM_PAGES_PER_FACE + vsm_mip_offset(mip) + page.y * n + page.x];
    let physical = max(entry, 1u) - 1u;
    return VsmPage(vec2f(f32(physical % VSM_POOL_SIDE), f32(physical / VSM_POOL_SIDE)), vec2f(page), f32(n), mip, entry != 0u);
}

// `vsm_lookup` for a kernel tap: taps inside the kernel centre's page `centre` (resident at the
// tap's mip) are addressed directly, the rest looked up. Every PCSS tap used to walk the page table
// and mip chain itself, though a kernel of ≤ MAX_PENUMBRA_TEXELS rarely leaves its 128² page.
fn vsm_tap(face_index: u32, centre: VsmPage, uv: vec2<f32>) -> vec4<f32> {
    if centre.resident {
        let p = clamp(uv, vec2f(0.0), vec2f(1.0)) * centre.n;
        if all(min(floor(p), vec2f(centre.n - 1.0)) == centre.page) {
            let inside = clamp(p - centre.page, vec2f(0.5 / VSM_PAGE), vec2f(1.0 - 0.5 / VSM_PAGE));
            let atlas = f32(textureDimensions(t_local_shadow).x);
            return vec4f((centre.origin + inside) * VSM_PAGE / atlas, f32(centre.mip), 1.0);
        }
    }
    return vsm_lookup(face_index, uv, centre.mip);
}

// Where face UV `uv` of face `face_index` is in the atlas (xy, atlas UV) at `mip`, or at the
// nearest coarser mip with a resident page (z), with w = 1; w = 0 if no page is resident at all.
// The position is kept half a texel inside its page, so bilinear taps never read a neighbour's.
fn vsm_lookup(face_index: u32, uv: vec2<f32>, mip: u32) -> vec4<f32> {
    let atlas = f32(textureDimensions(t_local_shadow).x);
    for (var m = mip; m < VSM_MIPS; m++) {
        let n = VSM_PAGES0 >> m;
        let p = clamp(uv, vec2f(0.0), vec2f(1.0)) * f32(n);
        let page = min(vec2<u32>(p), vec2<u32>(n - 1u));
        let entry = local_pages[face_index * VSM_PAGES_PER_FACE + vsm_mip_offset(m) + page.y * n + page.x];
        if entry != 0u {
            let physical = entry - 1u;
            let inside = clamp(p - vec2f(page), vec2f(0.5 / VSM_PAGE), vec2f(1.0 - 0.5 / VSM_PAGE));
            let origin = vec2f(f32(physical % VSM_POOL_SIDE), f32(physical / VSM_POOL_SIDE));
            return vec4f((origin + inside) * VSM_PAGE / atlas, f32(m), 1.0);
        }
    }
    return vec4f(0.0);
}

// The mip `kernel_texels` (texels at `mip`) needs to fit within MAX_PENUMBRA_TEXELS, and the
// kernel in that mip's texels: wide penumbrae move to coarser mips rather than shrink.
fn vsm_kernel_mip(mip: u32, kernel_texels: f32) -> vec2<f32> {
    let up = u32(clamp(ceil(log2(max(kernel_texels / MAX_PENUMBRA_TEXELS, 1.0))), 0.0, f32(VSM_MIPS - 1u - mip)));
    return vec2f(f32(mip + up), kernel_texels / f32(1u << up));
}

// Visibility of shadowed light `slot` at world position `pos` (normal `N`), from its virtual
// shadow map: a cube picks the face by the dominant axis of the light-to-point direction, a spot
// has one. The lookup mip is the one whose texels match a screen pixel here (the rule the page
// requests use), or the nearest coarser resident one. Area and sphere lights get penumbrae from
// their size (PCSS): a blocker search finds the average occluder depth, opaque or glass, and the
// PCF radius is the light's size × (receiver − blocker) / blocker, so shadows are sharp at contact
// and soften away from it. Search and filter move to coarser mips when wider than
// MAX_PENUMBRA_TEXELS, so a penumbra keeps its world size whatever the mip.
fn light_shadow(slot: u32, pos: vec3<f32>, N: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    let first = local_shadow.faces[slot * 6u];
    let light = first.light;
    let shape = first.shape;
    let d = pos - light.xyz;
    let dist = length(d);
    var face = 0u;
    if shape.x > 1.5 {
        let a = abs(d);
        if a.x >= a.y && a.x >= a.z {
            face = select(1u, 0u, d.x > 0.0);
        } else if a.y >= a.z {
            face = select(3u, 2u, d.y > 0.0);
        } else {
            face = select(5u, 4u, d.z > 0.0);
        }
    }
    let face_index = slot * 6u + face;
    let f = local_shadow.faces[face_index];
    // No pages: no shadowed light, or behind a one-sided light (which gives no light there anyway).
    if shape.x == 0.0 || f.info.x == 0u {
        return vec3f(1.0);
    }
    let tan_half = shape.y;
    let vp = f.view_proj;

    let eye = camera.inv_view[3].xyz;
    let footprint = max(dot(pos - eye, -camera.inv_view[2].xyz), 0.0) * local_shadow.lod.x;
    let texel0 = 2.0 * (vp * vec4f(pos, 1.0)).w * tan_half / VSM_SIZE;
    let wanted = u32(clamp(floor(log2(max(footprint / texel0, 1.0))), 0.0, f32(VSM_MIPS - 1u)));

    // Offset ~1.5 texels along the normal, at the mip actually resident there.
    var mip = wanted;
    var resolved = vec4f(0.0);
    var p = pos;
    var clip = vec4f(0.0);
    var uv = vec2f(0.0);
    for (var attempt = 0u; attempt < 2u; attempt++) {
        let texel = 2.0 * dist * tan_half / (VSM_SIZE / f32(1u << mip));
        p = pos + N * (1.5 * texel);
        clip = vp * vec4f(p, 1.0);
        uv = (clip.xy / clip.w) * vec2f(0.5, -0.5) + 0.5;
        resolved = vsm_lookup(face_index, uv, mip);
        if resolved.w == 0.0 || u32(resolved.z) == mip {
            break;
        }
        mip = u32(resolved.z);
    }
    let ndc = clip.xyz / clip.w;
    // Outside a spot's map is outside its cone, where it gives no light anyway. A cube lookup can
    // land just past its face's edge (normal offset); `vsm_lookup` clamps it onto the face.
    if resolved.w == 0.0 || (shape.x < 1.5 && (clip.w <= 0.0 || any(abs(ndc.xy) > vec2f(1.0)))) {
        return vec3f(1.0);
    }
    vsm_resolved_mip = f32(mip);
    let size = VSM_SIZE / f32(1u << mip);
    let texel = 2.0 * dist * tan_half / size;

    // Receiver-plane depth bias: the depth slope of the receiver's tangent plane in face UV, from
    // two projected tangent points, so each tap of a wide kernel is compared against the plane's
    // depth under that tap instead of the center's (no self-shadowing grain on surfaces tilted
    // away from the light). The slope is clamped where the plane turns edge-on.
    let t1 = normalize(cross(N, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.9)));
    let t2 = cross(N, t1);
    let c1 = vp * vec4f(p + t1 * texel, 1.0);
    let c2 = vp * vec4f(p + t2 * texel, 1.0);
    let du1 = (c1.xy / c1.w) * vec2f(0.5, -0.5) + 0.5 - uv;
    let du2 = (c2.xy / c2.w) * vec2f(0.5, -0.5) + 0.5 - uv;
    let dz1 = c1.z / c1.w - ndc.z;
    let dz2 = c2.z / c2.w - ndc.z;
    let det = du1.x * du2.y - du1.y * du2.x;
    var slope = vec2f(0.0);
    if abs(det) > 1e-12 {
        slope = vec2f(dz1 * du2.y - dz2 * du1.y, du1.x * dz2 - du2.x * dz1) / det;
    }
    // The slope's offset is capped at the depth change of moving along the light ray by as far
    // as the tap moved sideways: per texel of `mip` here, times the kernel radius below.
    let cap = vp * vec4f(p - (d / dist) * texel, 1.0);
    let max_dz_per_texel = abs(cap.z / cap.w - ndc.z);

    let angle = fract(52.9829189 * fract(dot(pixel + shadow_noise_offset, vec2f(0.06711056, 0.00583715)))) * 6.28318531;
    let rot = mat2x2<f32>(cos(angle), sin(angle), -sin(angle), cos(angle));
    // Tangent of the field of view to texels of this face at `mip`.
    let to_texels = size / (2.0 * tan_half);
    // Glass in the tint atlas (alpha: its distance along the face axis, like `clip.w`) shadows the
    // receiver when it's in front by more than one texel, so glass doesn't tint itself.
    let atlas = vec2f(textureDimensions(t_local_shadow));
    let tint_atlas = vec2f(textureDimensions(t_local_glass_tint));
    let glass_reference = clip.w - texel;

    var radius_texels = 1.5;
    var filter_mip = mip;
    if light.w > 0.0 {
        // Blocker search over where occluders as far as two thirds of the way back to the light
        // can still partly hide it: light size × (receiver − blocker) / (receiver × blocker).
        // Glass counts as a blocker too, so its shadows soften with distance like opaque ones.
        // The search stays at `mip`, capped at MAX_PENUMBRA_TEXELS: at a coarser mip, a tilted
        // receiver's own coarse depth reads as an occluder.
        let receiver = clip.w;
        let search_texels = clamp(2.0 * light.w / receiver * to_texels, 1.5, MAX_PENUMBRA_TEXELS);
        let max_dz = max_dz_per_texel * search_texels;
        var blockers = 0.0;
        var blocker_depth = 0.0;
        let search_page = vsm_page(face_index, uv, mip);
        for (var i = 0u; i < 12u; i++) {
            if i == EARLY_OUT_TAPS && blockers == 0.0 {
                break;
            }
            let offset = rot * POISSON[i] * (search_texels / size);
            let at = vsm_tap(face_index, search_page, uv + offset);
            if at.w == 0.0 {
                continue;
            }
            let reference = ndc.z + clamp(dot(slope, offset), -max_dz, max_dz);
            let z = textureLoad(t_local_shadow, vec2<i32>(at.xy * atlas), 0);
            if z < reference {
                blockers += 1.0;
                blocker_depth += shape.z * shape.w / (shape.w - z * (shape.w - shape.z));
            }
            let glass = textureLoad(t_local_glass_tint, vec2<i32>(at.xy * tint_atlas), 0).a;
            if glass < glass_reference {
                blockers += 1.0;
                blocker_depth += glass;
            }
        }
        if blockers == 0.0 {
            return local_glass_tint(resolved.xy, glass_reference);
        }
        let blocker = blocker_depth / blockers;
        let radius = vsm_kernel_mip(mip, light.w * max(receiver - blocker, 0.0) / (receiver * blocker) * to_texels);
        filter_mip = u32(radius.x);
        radius_texels = max(radius.y, 1.5);
    }

    // Each tap is the opaque comparison times the glass transmittance there, so glass shadows get
    // the same kernel (and penumbra) as opaque ones. A coarser filter mip stores depth at coarser
    // texel centres, off the receiver plane by up to its texel's depth slope, so the reference
    // moves toward the light by that much more than the normal offset at `mip` covers.
    let filter_scale = f32(1u << (filter_mip - mip));
    let radius = radius_texels * filter_scale / size;
    let max_dz = max_dz_per_texel * filter_scale * radius_texels;
    let coarse_bias = max_dz_per_texel * (filter_scale - 1.0);
    var lit = vec3f(0.0);
    var taps = 0.0;
    let filter_page = vsm_page(face_index, uv, filter_mip);
    var opaque_min = 1.0;
    var opaque_max = 0.0;
    for (var i = 0u; i < 12u; i++) {
        if i == EARLY_OUT_TAPS && taps == f32(EARLY_OUT_TAPS) && (opaque_max == 0.0 || opaque_min == 1.0) {
            break;
        }
        let offset = rot * POISSON[i] * radius;
        let at = vsm_tap(face_index, filter_page, uv + offset);
        if at.w == 0.0 {
            continue;
        }
        taps += 1.0;
        let depth = ndc.z + clamp(dot(slope, offset), -max_dz, max_dz) - coarse_bias;
        let opaque = textureSampleCompareLevel(t_local_shadow, s_shadow, at.xy, depth);
        opaque_min = min(opaque_min, opaque);
        opaque_max = max(opaque_max, opaque);
        if opaque > 0.0 {
            lit += opaque * local_glass_tint(at.xy, glass_reference);
        }
    }
    return lit / max(taps, 1.0);
}

// Visibility of a local light at this pixel, tinted by glass: its shadow if it has a shadow slot,
// else 1.
fn local_shadow_of(slot: u32, pos: vec3<f32>, N: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    if debug.disable_shadows != 0u || slot == SHADOW_SLOT_NONE { return vec3f(1.0); }
    return light_shadow(slot, pos, N, pixel);
}

// Mirrors rendering::light::SHADOW_MASK_LAYERS.
const SHADOW_MASK_LAYERS: u32 = 4u;
// The mask layer after the masked local lights (`mask_slots` is filled from the front) holds the
// first sky light's contact shadow when one is free: marched at full resolution in `fs_main`, it
// cost as much as the mask's own marches. SHADOW_MASK_LAYERS = none.
fn sky_mask_layer() -> u32 {
    var layer = 0u;
    while layer < SHADOW_MASK_LAYERS && shadowed.mask_slots[layer] != SHADOW_SLOT_NONE {
        layer++;
    }
    return select(SHADOW_MASK_LAYERS, layer, cp.num_sky_lights > 0u);
}
// This pixel's upsampled shadow mask, one entry per layer (set by `fs_main` only).
var<private> mask_vis: array<vec3<f32>, 4>;
// Whether `fs_main` shades local shadows from the mask (`local_visibility`'s `deferred`). A
// pipeline constant, so the full lookup path compiles out of `fs_main`: compiled in (unreachable
// but for the debug toggle), it cost 2 ms in Osaka through the shader's register count. Off for
// the `shadow_mask` debug flag's pipeline (rendering::pass::lighting), where every pixel looks its
// local shadows up itself.
override SHADOW_MASK: bool = true;
// Set by the reflection probe capture (`shade_probe`).
var<private> probe_shading: bool = false;

// Shadow map and contact visibility of a local light (`slot`, toward `L_ws` over `max_length`).
// 1 for a light without a slot. With `deferred` (`fs_main`, rendering::light::ShadowedLights): from
// the shadow mask, or past it from
// `light_shadow_tap`'s four bilinear taps without contact shadows (PCSS and the contact march were
// ~70 % and ~25 % of `lighting` with 24 shadowed lights; a 12-tap PCF for 8 of them still cost
// 21 ms in Osaka, four taps cost what one does). The reflection probe capture
// takes one tap for every light: the cube is prefiltered and mostly seen blurred or behind SSR, so
// full PCSS there (Osaka 5.9 / 14.1 ms mean / max) looked the same as this (2.0 / 5.3).
// Elsewhere looked up here in full. `shadow_N` offsets the shadow map lookup, `geo_N` starts the
// contact march.
fn local_visibility(slot: u32, pos_ws: vec3<f32>, shadow_N: vec3<f32>, pixel: vec2<f32>, geo_N: vec3<f32>, L_ws: vec3<f32>, max_length: f32, contact_glass: bool, deferred: bool) -> vec3<f32> {
    if slot == SHADOW_SLOT_NONE {
        return vec3f(1.0);
    }
    if probe_shading {
        return light_shadow_tap(slot, pos_ws, L_ws, false);
    }
    if deferred {
        let layer = shadowed.layer[slot / 4u][slot % 4u];
        if layer < SHADOW_MASK_LAYERS {
            return mask_vis[layer];
        }
        return light_shadow_tap(slot, pos_ws, L_ws, true);
    }
    let shadow = local_shadow_of(slot, pos_ws, shadow_N, pixel);
    // Already black in the mask's 8 bits: the contact march can only keep it there.
    if max(shadow.r, max(shadow.g, shadow.b)) < 0.5 / 255.0 {
        return shadow;
    }
    return min(shadow, contact_shadow(geo_N, pos_ws, L_ws, max_length, contact_glass));
}

fn irradiance_atlas_uv(probe_index: u32, oct_uv: vec2<f32>) -> vec2<f32> {
    let ts    = f32(probe_params.irradiance_texel_size);
    let tile  = ts + 2.0;
    let col   = f32(probe_index % PROBES_PER_ROW);
    let row   = f32(probe_index / PROBES_PER_ROW);
    let px    = oct_uv * ts + 1.0;
    let aw    = f32(PROBES_PER_ROW) * tile;
    let ah    = f32(PROBES_PER_COL) * tile;
    return vec2f((col * tile + px.x) / aw, (row * tile + px.y) / ah);
}

fn visibility_atlas_uv(probe_index: u32, oct_uv: vec2<f32>) -> vec2<f32> {
    let ts    = f32(probe_params.visibility_texel_size);
    let tile  = ts + 2.0;
    let col   = f32(probe_index % PROBES_PER_ROW);
    let row   = f32(probe_index / PROBES_PER_ROW);
    let px    = oct_uv * ts + 1.0;
    let aw    = f32(PROBES_PER_ROW) * tile;
    let ah    = f32(PROBES_PER_COL) * tile;
    return vec2f((col * tile + px.x) / aw, (row * tile + px.y) / ah);
}

// How far `probe_update` relocated the probe in `slot` off its grid point, kept in the alpha of
// its first three visibility texels.
fn probe_offset(slot: u32) -> vec3<f32> {
    let tile = probe_params.visibility_texel_size + 2u;
    let o = vec2<i32>(i32((slot % PROBES_PER_ROW) * tile + 1u), i32((slot / PROBES_PER_ROW) * tile + 1u));
    return vec3f(
        textureLoad(visibility_atlas, o, 0).a,
        textureLoad(visibility_atlas, o + vec2<i32>(1, 0), 0).a,
        textureLoad(visibility_atlas, o + vec2<i32>(2, 0), 0).a,
    );
}

// Cells over which a cascade fades into the next, coarser one toward its edge.
const CASCADE_BLEND_CELLS: f32 = 1.0;
// Cells past the coarsest grid's edge over which it fades into the open sky (`open_sky`).
const SKY_BLEND_CELLS: f32 = 2.0;
// Share of the sky's light the ground below the horizon sends back, for `open_sky`.
const GROUND_BOUNCE: f32 = 0.2;
const OPEN_SKY_SAMPLES: u32 = 8u;

// `dir` is the direction the irradiance is looked up in: the normal for diffuse, or near the
// reflection vector as a stand-in for glossy reflections. Bias and visibility always follow `N_ws`.
// The finest cascade holding the point lights it, fading into the next one over its last cell; past
// the coarsest grid, where no probe sees, it fades into the open sky's light, so distant terrain
// under cloud isn't left black (a scene that fits the grid has nothing out there).
fn sample_probe_irradiance(pos_ws: vec3<f32>, N_ws: vec3<f32>, dir: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    var irradiance = vec3f(0.0);
    let flashing = camera.origin.w > 0.0 && !probe_shading;
    var opening = 0.0;
    var remaining = 1.0;
    for (var c = 0u; c < probe_params.cascade_count; c++) {
        let grid = probe_params.cascades[c];
        // The bias grows with the spacing, as the visibility it steps around is coarser.
        let scale = grid.probe_spacing / probe_params.cascades[0].probe_spacing;
        let biased_pos = pos_ws + (N_ws * probe_params.normal_bias + view_dir * probe_params.view_bias) * scale;
        let grid_pos = (biased_pos - grid.grid_origin) / grid.probe_spacing;
        let last = c + 1u == probe_params.cascade_count;
        let inset = grid_inset(grid_pos, grid);
        let w = select(saturate(inset / CASCADE_BLEND_CELLS), saturate(1.0 + inset / SKY_BLEND_CELLS), last);
        if w <= 0.0 { continue; }
        irradiance += remaining * w * sample_cascade(c, grid_pos, biased_pos, pos_ws, N_ws, dir);
        if flashing { opening += remaining * w * sky_opening(c, grid_pos); }
        remaining *= 1.0 - w;
        if remaining <= 0.0 { break; }
    }
    if remaining > 0.0 {
        irradiance += remaining * open_sky(dir);
    }
    if opening > 0.0 {
        irradiance += opening * flash_light(dir);
    }
    return irradiance * probe_params.indirect_intensity;
}

// How much of `open_sky`'s sample along `d` is sky rather than ground: fading over about the spacing
// of its few samples. Switched at the horizon, each drew a hard line across distant mountains where
// their slope tipped it from a sunrise's glow to the ground, like a crisp shadow.
fn above_horizon(d: vec3<f32>) -> f32 {
    return smoothstep(-0.35, 0.35, d.y);
}

// The cosine-weighted mean radiance around `dir` (unit) under the open sky, as the probes store
// it: the sky panorama, clouds included, above the horizon, and the ground's bounce of the zenith's
// light below. No occlusion: only for points past every probe.
fn open_sky(dir: vec3<f32>) -> vec3<f32> {
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(dir.y) > 0.99);
    let t = normalize(cross(up, dir));
    let b = cross(dir, t);
    let ground = sky_color(vec3f(0.0, 1.0, 0.0)) * GROUND_BOUNCE;
    var sum = vec3f(0.0);
    for (var i = 0u; i < OPEN_SKY_SAMPLES; i++) {
        // Cosine-distributed on a golden-angle spiral, so a plain mean is the cosine-weighted one.
        let r = sqrt((f32(i) + 0.5) / f32(OPEN_SKY_SAMPLES));
        let phi = f32(i) * 2.39996323;
        let d = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + dir * sqrt(1.0 - r * r));
        sum += mix(ground, sky_color(vec3f(d.x, max(d.y, 0.0), d.z)), above_horizon(d));
    }
    return sum / f32(OPEN_SKY_SAMPLES);
}

// `open_sky`'s share from lightning, which probes don't hold (`sample_sky` in probe_trace.wgsl).
fn flash_light(dir: vec3<f32>) -> vec3<f32> {
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(dir.y) > 0.99);
    let t = normalize(cross(up, dir));
    let b = cross(dir, t);
    let ground = textureSampleLevel(t_sky, probe_sampler, panorama_uv(vec3f(0.0, 1.0, 0.0)), 0.0).a * GROUND_BOUNCE;
    var sum = 0.0;
    for (var i = 0u; i < OPEN_SKY_SAMPLES; i++) {
        let r = sqrt((f32(i) + 0.5) / f32(OPEN_SKY_SAMPLES));
        let phi = f32(i) * 2.39996323;
        let d = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + dir * sqrt(1.0 - r * r));
        sum += mix(ground, textureSampleLevel(t_sky, probe_sampler, panorama_uv(d), 0.0).a, above_horizon(d));
    }
    return FLASH_COLOR * (sum / f32(OPEN_SKY_SAMPLES));
}

// How open the sky is above `grid_pos` (0..1): how far cascade `c`'s probes around it see upward,
// as a share of what their rays reach.
fn sky_opening(c: u32, grid_pos: vec3<f32>) -> f32 {
    let grid = probe_params.cascades[c];
    let dim = vec3<i32>(probe_params.grid_dim);
    let base = vec3<i32>(floor(grid_pos));
    let frac = grid_pos - floor(grid_pos);
    let up_uv = octahedral_encode(vec3f(0.0, 1.0, 0.0));
    var sum = 0.0;
    for (var i = 0; i < 8; i++) {
        let step = vec3i(i & 1, (i >> 1u) & 1, i >> 2u);
        let cell = grid.cell_origin + clamp(base + step, vec3i(0), dim - 1);
        let s = (cell % dim + dim) % dim;
        let slot = c * probe_params.probe_count + u32(s.x + dim.x * (s.y + dim.y * s.z));
        let w = mix(1.0 - frac, frac, vec3f(step));
        let seen = textureSampleLevel(visibility_atlas, probe_sampler, visibility_atlas_uv(slot, up_uv), 0.0).r;
        sum += w.x * w.y * w.z * smoothstep(0.3, 0.9, seen / grid.max_ray_distance);
    }
    return sum;
}

// Cascade `c`'s probes around `grid_pos` (`biased_pos` in its cells), trilinear and weighted.
fn sample_cascade(c: u32, grid_pos: vec3<f32>, biased_pos: vec3<f32>, pos_ws: vec3<f32>, N_ws: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let grid     = probe_params.cascades[c];
    let base_f   = floor(grid_pos);
    let base_i   = vec3<i32>(base_f);
    let frac     = grid_pos - base_f;
    let dim      = vec3<i32>(probe_params.grid_dim);
    let dir_uv   = octahedral_encode(dir);
    // A probe's atlas slot is its world cell modulo the grid, so it keeps its history while the
    // grid slides with the camera (mirrors probe_update.wgsl). The base corner's is wrapped once and
    // stepped per neighbour: integer modulo by a uniform is slow, and eight probes did six each.
    let base_s   = ((grid.cell_origin + base_i) % dim + dim) % dim;
    let first    = c * probe_params.probe_count;

    var irradiance   = vec3f(0.0);
    var weight_total = 0.0;

    for (var dz = 0; dz <= 1; dz++) {
        for (var dy = 0; dy <= 1; dy++) {
            for (var dx = 0; dx <= 1; dx++) {
                let ci = base_i + vec3<i32>(dx, dy, dz);
                if any(ci < vec3<i32>(0)) || any(ci >= dim) { continue; }

                var s = base_s + vec3<i32>(dx, dy, dz);
                s = select(s, vec3<i32>(0), s >= dim);
                let probe_index = first + u32(s.x + dim.x * (s.y + dim.y * s.z));

                let wx = select(1.0 - frac.x, frac.x, dx == 1);
                let wy = select(1.0 - frac.y, frac.y, dy == 1);
                let wz = select(1.0 - frac.z, frac.z, dz == 1);
                let w_tri = wx * wy * wz;

                let probe_ws = grid.grid_origin
                    + vec3f(f32(ci.x), f32(ci.y), f32(ci.z)) * grid.probe_spacing
                    + probe_offset(probe_index);
                let from_probe = biased_pos - probe_ws;
                let probe_dist = length(from_probe);

                let vis_uv = visibility_atlas_uv(probe_index, octahedral_encode(from_probe / max(probe_dist, 1e-4)));
                let vis    = textureSampleLevel(visibility_atlas, probe_sampler, vis_uv, 0.0).rg;

                let irr_uv = irradiance_atlas_uv(probe_index, dir_uv);
                let irr    = textureSampleLevel(irradiance_atlas, probe_sampler, irr_uv, 0.0).rgb;

                let w = probe_weight(pos_ws, N_ws, probe_ws, vis, probe_dist) * w_tri;
                irradiance   += irr * w;
                weight_total += w;
            }
        }
    }

    return irradiance / max(weight_total, 1e-5);
}

// Keeps the GGX peak finite so point lights don't turn into single-pixel fireflies.
const MIN_ROUGHNESS: f32 = 0.045;

struct Surface {
    N: vec3<f32>,
    V: vec3<f32>,
    diffuse_color: vec3<f32>,
    f0: vec3<f32>,
    // GGX alpha (perceptual roughness squared).
    alpha: f32,
    // Diffuse transmission (KHR_materials_diffuse_transmission, color × factor): Lambertian light
    // arriving from behind the surface, for thin foliage.
    transmission: vec3<f32>,
    // The shading model (`#import gbuffer`) and its lobe, in this surface's space: clear coat
    // (layer.x factor, layer.y GGX alpha), sheen (layer.rgb color, layer.w alpha), anisotropic
    // (layer.x strength, layer.yzw the direction highlights stretch along, ⟂ N), hair (layer.xyz
    // the strand direction, layer.w the highlight shift in radians).
    model: u32,
    layer: vec4<f32>,
}

// Internal model for `fs_subsurface`: specular off, so `direct_lighting` returns the diffuse light
// `sss` blurs.
const SHADING_DIFFUSE_ONLY: u32 = 255u;

fn standard_surface(N: vec3<f32>, V: vec3<f32>, diffuse_color: vec3<f32>, f0: vec3<f32>, alpha: f32, transmission: vec3<f32>) -> Surface {
    return Surface(N, V, diffuse_color, f0, alpha, transmission, SHADING_STANDARD, vec4f(0.0));
}

// `v_dot_h` can round to just above 1 when L is tiny (a point on an area light's rectangle), and
// pow of a negative base is NaN.
fn fresnel_schlick(f0: vec3<f32>, v_dot_h: f32) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(saturate(1.0 - v_dot_h), 5.0);
}

fn d_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// Height-correlated Smith, with the 1 / (4 N.L N.V) folded in.
fn v_smith_ggx(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let gl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

// Anisotropic GGX (Burley 2012, as Filament writes it): `at` along the tangent, `ab` across.
fn d_ggx_aniso(at: f32, ab: f32, t_dot_h: f32, b_dot_h: f32, n_dot_h: f32) -> f32 {
    let a2 = at * ab;
    let v = vec3f(ab * t_dot_h, at * b_dot_h, a2 * n_dot_h);
    let w2 = a2 / dot(v, v);
    return a2 * w2 * w2 / PI;
}

// Height-correlated anisotropic Smith (Heitz 2014), with the 1 / (4 N.L N.V) folded in.
fn v_smith_ggx_aniso(at: f32, ab: f32, t_dot_v: f32, b_dot_v: f32, t_dot_l: f32, b_dot_l: f32, n_dot_v: f32, n_dot_l: f32) -> f32 {
    let lv = n_dot_l * length(vec3f(at * t_dot_v, ab * b_dot_v, n_dot_v));
    let ll = n_dot_v * length(vec3f(at * t_dot_l, ab * b_dot_l, n_dot_l));
    return 0.5 / max(lv + ll, 1e-5);
}

// The "Charlie" sheen distribution (Estevez & Kulla 2017).
fn d_charlie(n_dot_h: f32, alpha: f32) -> f32 {
    let inv = 1.0 / alpha;
    let sin2 = max(1.0 - n_dot_h * n_dot_h, 0.0078125);
    return (2.0 + inv) * pow(sin2, inv * 0.5) / (2.0 * PI);
}

// Neubelt & Pettineo's sheen visibility, with the 1 / (4 N.L N.V) folded in.
fn v_neubelt(n_dot_v: f32, n_dot_l: f32) -> f32 {
    return 1.0 / (4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v));
}

// What a clear coat reflects at `v_dot_h` (a dielectric, F0 0.04, times its factor); the base gets
// the rest. 0 for other models.
fn coat_fresnel(s: Surface, v_dot_h: f32) -> f32 {
    return select(0.0, fresnel_schlick(vec3f(0.04), v_dot_h).x * s.layer.x, s.model == SHADING_CLEARCOAT);
}

// Cook-Torrance specular times N.L, for light arriving from `L`, with the shading model's lobe:
// glTF's anisotropic GGX (the lobe stretched along T toward rough by strength²), a clear coat's
// GGX over the base, or sheen on top. `alpha` is `s.alpha` widened for a large light, and the
// coat's widens by as much.
fn specular_brdf(s: Surface, L: vec3<f32>, alpha: f32) -> vec3<f32> {
    let n_dot_l = max(dot(s.N, L), 0.0);
    if n_dot_l <= 0.0 { return vec3f(0.0); }
    let H = normalize(s.V + L);
    let n_dot_v = max(dot(s.N, s.V), 1e-4);
    let n_dot_h = max(dot(s.N, H), 0.0);
    let v_dot_h = max(dot(s.V, H), 0.0);
    let F = fresnel_schlick(s.f0, v_dot_h);
    if s.model == SHADING_DIFFUSE_ONLY {
        return vec3f(0.0);
    }
    if s.model == SHADING_STANDARD || s.model == SHADING_TRANSMISSIVE || s.model == SHADING_SUBSURFACE {
        let spec = d_ggx(n_dot_h, alpha) * v_smith_ggx(n_dot_v, n_dot_l, alpha) * F;
        return select(spec, vec3f(0.0), debug.disable_specular != 0u) * n_dot_l;
    }
    var spec: vec3<f32>;
    if s.model == SHADING_ANISOTROPIC {
        let T = s.layer.yzw;
        let B = cross(s.N, T);
        let at = mix(alpha, 1.0, s.layer.x * s.layer.x);
        let d = d_ggx_aniso(at, alpha, dot(T, H), dot(B, H), n_dot_h);
        let v = v_smith_ggx_aniso(at, alpha, dot(T, s.V), dot(B, s.V), dot(T, L), dot(B, L), n_dot_v, n_dot_l);
        spec = d * v * F;
    } else {
        spec = d_ggx(n_dot_h, alpha) * v_smith_ggx(n_dot_v, n_dot_l, alpha) * F;
    }
    if s.model == SHADING_CLEARCOAT {
        let coat_alpha = saturate(s.layer.y + alpha - s.alpha);
        let fc = coat_fresnel(s, v_dot_h);
        spec = spec * (1.0 - fc) + vec3f(d_ggx(n_dot_h, coat_alpha) * v_smith_ggx(n_dot_v, n_dot_l, coat_alpha) * fc);
    } else if s.model == SHADING_SHEEN {
        spec += s.layer.rgb * d_charlie(n_dot_h, s.layer.w) * v_neubelt(n_dot_v, n_dot_l);
    }
    return select(spec, vec3f(0.0), debug.disable_specular != 0u) * n_dot_l;
}

// Lambert, minus the energy Fresnel sent to specular (and to a clear coat), times N.L.
fn diffuse_brdf(s: Surface, L: vec3<f32>) -> vec3<f32> {
    let n_dot_l = max(dot(s.N, L), 0.0);
    let H = normalize(s.V + L);
    let v_dot_h = max(dot(s.V, H), 0.0);
    let F = select(fresnel_schlick(s.f0, v_dot_h), vec3f(0.0), debug.disable_specular != 0u);
    let through = 1.0 - coat_fresnel(s, v_dot_h);
    return ((1.0 - F) * s.diffuse_color / PI * n_dot_l + s.transmission / PI * max(-dot(s.N, L), 0.0)) * through;
}

// A longitudinal lobe: a unit Gaussian of width `b` at `x` (sin θ_L + sin θ_V, shifted).
fn hair_lobe(b: f32, x: f32) -> f32 {
    return exp(-0.5 * x * x / (b * b)) / (sqrt(2.0 * PI) * b);
}

// Marschner et al. 2003's three paths through a strand, as Karis 2016 approximates them: R (the
// white highlight off the cuticles), TT (through the fibre: the glow of back-lit hair) and TRT
// (back out after an internal bounce: the second, colored highlight), each a longitudinal Gaussian
// shifted by the cuticle tilt times an azimuthal term. Hair's albedo is its absorption, so TT and
// TRT take its color by the path length. Per unit light, cosine included; any side of the strand.
fn hair_specular(s: Surface, L: vec3<f32>, alpha: f32) -> vec3<f32> {
    let T = s.layer.xyz;
    let shift = s.layer.w;
    let sin_l = clamp(dot(T, L), -1.0, 1.0);
    let sin_v = clamp(dot(T, s.V), -1.0, 1.0);
    let cos_d = max(cos(0.5 * abs(asin(sin_v) - asin(sin_l))), 1e-3);
    let lp = L - sin_l * T;
    let vp = s.V - sin_v * T;
    let cos_phi = dot(lp, vp) * inverseSqrt(dot(lp, lp) * dot(vp, vp) + 1e-4);
    let cos_half_phi = sqrt(saturate(0.5 + 0.5 * cos_phi));
    let x = sin_l + sin_v;
    let b = max(alpha, 2e-3);
    let f0 = vec3f(0.046);

    let r = hair_lobe(b, x + 2.0 * shift) * 0.25 * cos_half_phi
        * fresnel_schlick(f0, sqrt(saturate(0.5 + 0.5 * dot(L, s.V)))).x;

    let a = 1.0 / (1.19 / cos_d + 0.36 * cos_d);
    let h = cos_half_phi * (1.0 + a * (0.6 - 0.8 * cos_phi));
    let f_tt = fresnel_schlick(f0, cos_d * sqrt(saturate(1.0 - h * h))).x;
    let tt = hair_lobe(b * 0.5, x - shift) * exp(-3.65 * cos_phi - 3.98) * (1.0 - f_tt) * (1.0 - f_tt)
        * pow(s.diffuse_color, vec3f(0.5 * sqrt(saturate(1.0 - h * h * a * a)) / cos_d));

    let f_trt = fresnel_schlick(f0, cos_d * 0.5).x;
    let trt = hair_lobe(b * 2.0, x - 4.0 * shift) * exp(17.0 * cos_phi - 16.78) * (1.0 - f_trt) * (1.0 - f_trt) * f_trt
        * pow(s.diffuse_color, vec3f(0.8 / cos_d));

    return vec3f(r) + tt + trt;
}

// Light scattered many times among the strands: Kajiya-Kay's diffuse (by the angle to the strand)
// blended with Lambert wrapped around the card, so the far side of a lock isn't black.
fn hair_diffuse(s: Surface, L: vec3<f32>) -> vec3<f32> {
    let t_dot_l = dot(s.layer.xyz, L);
    let kajiya = sqrt(saturate(1.0 - t_dot_l * t_dot_l));
    let wrapped = saturate((dot(s.N, L) + 1.0) * 0.25);
    return s.diffuse_color / PI * mix(wrapped, kajiya, 0.33);
}

// Skin's two specular lobes (The Callisto Protocol, after Unreal's dual specular): GGX at these
// multiples of the perceptual roughness, the sharp one (wet sweat highlights) weighted 1 − mix.
const SKIN_LOBE_ROUGHNESS: vec2<f32> = vec2<f32>(0.75, 1.3);
const SKIN_LOBE_MIX: f32 = 0.15;
// How far past the terminator skin's diffuse wraps, in N.L.
const SKIN_WRAP: f32 = 0.25;

fn skin_specular(s: Surface, L: vec3<f32>, alpha: f32) -> vec3<f32> {
    let n_dot_l = max(dot(s.N, L), 0.0);
    if n_dot_l <= 0.0 { return vec3f(0.0); }
    let H = normalize(s.V + L);
    let n_dot_v = max(dot(s.N, s.V), 1e-4);
    let n_dot_h = max(dot(s.N, H), 0.0);
    let a = clamp(alpha * SKIN_LOBE_ROUGHNESS * SKIN_LOBE_ROUGHNESS, vec2f(MIN_ROUGHNESS * MIN_ROUGHNESS), vec2f(1.0));
    let d = mix(d_ggx(n_dot_h, a.x) * v_smith_ggx(n_dot_v, n_dot_l, a.x), d_ggx(n_dot_h, a.y) * v_smith_ggx(n_dot_v, n_dot_l, a.y), SKIN_LOBE_MIX);
    return d * fresnel_schlick(s.f0, max(dot(s.V, H), 0.0)) * n_dot_l;
}

// Skin's diffuse, times the cosine: Burley's diffuse Fresnel (darker at grazing angles when smooth)
// and retroreflection (brighter toward the light when rough), over a cosine wrapped SKIN_WRAP past
// the terminator and squared, so light fades into shadow with no edge; scaled by 3 / (2 (1 + w))
// to keep its integral over the sphere π.
fn skin_diffuse(s: Surface, L: vec3<f32>) -> vec3<f32> {
    let n_dot_l = dot(s.N, L);
    let wrapped = saturate((n_dot_l + SKIN_WRAP) / (1.0 + SKIN_WRAP));
    let terminator = wrapped * wrapped * 1.5 / (1.0 + SKIN_WRAP);
    let l_dot_h2 = 0.5 + 0.5 * dot(L, s.V);
    let fd90 = 0.5 + 2.0 * sqrt(s.alpha) * l_dot_h2;
    let burley = (1.0 + (fd90 - 1.0) * pow(1.0 - saturate(n_dot_l), 5.0))
        * (1.0 + (fd90 - 1.0) * pow(1.0 - max(dot(s.N, s.V), 1e-4), 5.0));
    return s.diffuse_color / PI * burley * terminator;
}

// `direct_lighting`'s lobes: the shading model's (a literal LOBES_MODEL everywhere but the two
// draws below, which compiles the others away: in `fs_main` hair's registers cost every pixel
// 1.3 ms in Osaka), hair's (`fs_hair`) or skin's (`fs_subsurface`).
const LOBES_MODEL: u32 = 0u;
const LOBES_HAIR: u32 = 1u;
const LOBES_SKIN: u32 = 2u;

fn diffuse_term(s: Surface, L: vec3<f32>, lobes: u32) -> vec3<f32> {
    if lobes == LOBES_HAIR {
        return hair_diffuse(s, L);
    }
    if lobes == LOBES_SKIN {
        return skin_diffuse(s, L);
    }
    return diffuse_brdf(s, L);
}

fn specular_term(s: Surface, L: vec3<f32>, alpha: f32, lobes: u32) -> vec3<f32> {
    if lobes == LOBES_HAIR {
        return select(hair_specular(s, L, alpha), vec3f(0.0), debug.disable_specular != 0u);
    }
    if lobes == LOBES_SKIN {
        return select(skin_specular(s, L, alpha), vec3f(0.0), debug.disable_specular != 0u);
    }
    return specular_brdf(s, L, alpha);
}

// The specular share of the last `light_brdf` under hair's or skin's lobes, and what
// `direct_lighting` summed of it under skin's (callers zero it), so `fs_subsurface` can keep the
// specular out of what `sss` blurs without a second light loop.
var<private> last_specular: vec3<f32>;
var<private> skin_specular_sum: vec3<f32>;

// `sphere_light_brdf`, or for hair and skin both lobes toward the light's center, widened by its size.
fn light_brdf(s: Surface, to_light: vec3<f32>, dist: f32, source_radius: f32, lobes: u32) -> vec3<f32> {
    if lobes != LOBES_MODEL {
        let L = to_light / dist;
        last_specular = specular_term(s, L, saturate(s.alpha + source_radius / (2.0 * dist)), lobes);
        return diffuse_term(s, L, lobes) + last_specular;
    }
    return sphere_light_brdf(s, to_light, dist, source_radius);
}

// The normal to offset shadow lookups along: toward the light, which is behind transmissive surfaces.
fn shadow_normal(N: vec3<f32>, N_vs: vec3<f32>, to_light_vs: vec3<f32>) -> vec3<f32> {
    return select(N, -N, dot(N_vs, to_light_vs) < 0.0);
}

fn diffuse_transmission(t: vec4<f32>, metallic: f32) -> vec3<f32> {
    return t.rgb * t.a * (1.0 - metallic);
}

// Light through thin subsurface parts lit from behind (ears, nostrils; Jimenez et al. 2010's
// transmittance, from an authored `thickness` rather than shadow-map depth): each channel fades
// over the same Gaussian width `sss` blurs it by (radius × color / 3), so red gets through.
fn subsurface_transmission(albedo: vec3<f32>, metallic: f32, params: vec4<f32>, thickness: f32) -> vec3<f32> {
    if thickness <= 0.0 {
        return vec3f(0.0);
    }
    let sigma = max(params.a * MAX_SUBSURFACE_RADIUS * params.rgb / 3.0, vec3f(1e-5));
    return albedo * (1.0 - metallic) * exp(-thickness / sigma);
}

fn brdf(s: Surface, L: vec3<f32>) -> vec3<f32> {
    return diffuse_brdf(s, L) + specular_brdf(s, L, s.alpha);
}

// A spherical light of radius `source_radius` at `to_light` (Karis 2013, representative point):
// diffuse from its center, specular from the point on the sphere closest to the reflection ray,
// with the roughness widened by the sphere's angular size, as for area lights.
fn sphere_light_brdf(s: Surface, to_light: vec3<f32>, dist: f32, source_radius: f32) -> vec3<f32> {
    let L = to_light / dist;
    if source_radius <= 0.0 {
        return brdf(s, L);
    }
    let R = reflect(-s.V, s.N);
    let center_to_ray = dot(to_light, R) * R - to_light;
    let closest = to_light + center_to_ray * saturate(source_radius / max(length(center_to_ray), 1e-4));
    let spec_alpha = saturate(s.alpha + source_radius / (2.0 * dist));
    return diffuse_brdf(s, L) + specular_brdf(s, normalize(closest), spec_alpha);
}

// Radiance (unexposed) reflected toward `view_dir` at `pos_ws`, for reflections SSR can't resolve:
// the reflection probe once captured, else DDGI irradiance around the reflection vector. The probe was captured from its
// center, not from `pos_ws`, so the lookup direction is parallax-corrected with the captured
// distance: a few fixed-point steps find where the ray from `pos_ws` meets the captured surface.
fn reflected_radiance(pos_ws: vec3<f32>, N: vec3<f32>, view_dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    // Around the dominant direction, leaning toward N as roughness grows (Filament).
    let R = normalize(mix(reflect(-view_dir, N), N, roughness * roughness));
    if reflection.centers[0].w + reflection.centers[1].w < 0.5 {
        return sample_probe_irradiance(pos_ws, N, R, view_dir);
    }
    let lod = roughness * reflection.max_lod;
    var radiance = vec3f(0.0);
    if reflection.blend < 1.0 {
        radiance += parallax_probe(t_reflection, reflection.centers[0].xyz, pos_ws, R, lod) * (1.0 - reflection.blend);
    }
    if reflection.blend > 0.0 {
        radiance += parallax_probe(t_reflection_b, reflection.centers[1].xyz, pos_ws, R, lod) * reflection.blend;
    }
    return radiance;
}

fn parallax_probe(cube: texture_cube<f32>, c: vec3<f32>, pos_ws: vec3<f32>, R: vec3<f32>, lod: f32) -> vec3<f32> {
    var dir = R;
    var t = textureSampleLevel(cube, s_reflection, R, 0.0).a;
    for (var i = 0u; i < 4u; i++) {
        let v = pos_ws + R * t - c;
        dir = select(R, normalize(v), dot(v, v) > 1e-6);
        let hit = c + dir * textureSampleLevel(cube, s_reflection, dir, 0.0).a;
        t = max(dot(hit - pos_ws, R), 0.0);
    }
    let v = pos_ws + R * t - c;
    dir = select(R, normalize(v), dot(v, v) > 1e-6);
    let radiance = textureSampleLevel(cube, s_reflection, dir, lod).rgb;
    if camera.origin.w > 0.0 && textureSampleLevel(cube, s_reflection, dir, 0.0).a > 0.5 * PROBE_SKY_DISTANCE {
        return radiance + FLASH_COLOR * textureSampleLevel(t_sky, probe_sampler, panorama_uv(R), 0.0).a;
    }
    return radiance;
}

// Fades an area light out over the last quarter of its range.
fn area_range_fade(dist2: f32, range: f32) -> f32 {
    let w = saturate((range - sqrt(dist2)) / (0.25 * range));
    return w * w;
}

// Cosine at an area light for light leaving along `dir`. One-sided lights are dark behind.
fn area_facing(light: GpuAreaLight, dir: vec3<f32>, normal: vec3<f32>) -> f32 {
    let c = dot(dir, normal);
    return select(max(c, 0.0), abs(c), (light.flags & AREA_TWO_SIDED) != 0u);
}

@group(1) @binding(0) var<uniform>         cp:            ClusterParams;
@group(1) @binding(1) var<storage, read>   point_lights:  array<GpuPointLight>;
@group(1) @binding(2) var<storage, read>   light_grid:    array<u32>;
@group(1) @binding(3) var<storage, read>   light_indices: array<u32>;
@group(1) @binding(4) var<storage, read>   sky_lights:    array<GpuSkyLight>;
@group(1) @binding(5) var<storage, read>   spot_lights:   array<GpuSpotLight>;
@group(1) @binding(6) var<storage, read>   area_lights:   array<GpuAreaLight>;
@group(1) @binding(7) var<uniform>         light_counts:  LightCounts;

// Shadow
@group(2) @binding(0) var<uniform> sp:       ShadowParams;
@group(2) @binding(1) var          t_shadow: texture_depth_2d_array;
@group(2) @binding(2) var          s_shadow: sampler_comparison;
// Physical pages of the local lights' virtual shadow maps (rendering::light::virtual_shadow).
@group(2) @binding(3) var          t_local_shadow: texture_depth_2d;

@group(2) @binding(4) var<uniform> local_shadow: LocalShadowParams;
// Glass tint maps, one layer per cascade / cube face (rendering::pass::shadow): rgb = transmittance
// of all glass along the light ray, a = depth of the glass nearest the light (clip z for cascades,
// clip w for cube faces).
@group(2) @binding(5) var          t_glass_tint: texture_2d_array<f32>;
@group(2) @binding(6) var          t_local_glass_tint: texture_2d<f32>;

// Transmittance of the glass in front of a receiver at `depth` (same units as the map's alpha).
// Each of the 4 bilinear taps is depth-tested before filtering, so glass behind the receiver never
// tints it and edges stay soft.
// The sky shadow's 3×3 grid of bilinear comparisons one texel apart, in 4: along each axis the grid
// weighs texels i−1 … i+2 by (1 − f, 1, 1, f), which one bilinear tap between i−1 and i and one
// between i+1 and i+2 reproduce (Castaño 2013).
fn sky_shadow_pcf(uv: vec2<f32>, cascade: u32, ref_depth: f32) -> f32 {
    let t = uv / sp.inv_shadow_map_size - 0.5;
    let i = floor(t);
    let f = t - i;
    let a = i - 1.0 + 1.0 / (2.0 - f) + 0.5;
    let b = i + 1.0 + f / (1.0 + f) + 0.5;
    let wa = 2.0 - f;
    let wb = 1.0 + f;
    let s = sp.inv_shadow_map_size;
    let c = i32(cascade);
    return (wa.x * wa.y * textureSampleCompareLevel(t_shadow, s_shadow, vec2f(a.x, a.y) * s, c, ref_depth)
        + wb.x * wa.y * textureSampleCompareLevel(t_shadow, s_shadow, vec2f(b.x, a.y) * s, c, ref_depth)
        + wa.x * wb.y * textureSampleCompareLevel(t_shadow, s_shadow, vec2f(a.x, b.y) * s, c, ref_depth)
        + wb.x * wb.y * textureSampleCompareLevel(t_shadow, s_shadow, vec2f(b.x, b.y) * s, c, ref_depth)) / 9.0;
}

fn glass_tint(t: texture_2d_array<f32>, uv: vec2<f32>, layer: u32, depth: f32) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(t));
    let p = uv * vec2f(size) - 0.5;
    let base = floor(p);
    let f = p - base;
    var tint = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let o = vec2f(f32(i & 1u), f32(i >> 1u));
        let texel = clamp(vec2<i32>(base + o), vec2<i32>(0), size - 1);
        let s = textureLoad(t, texel, i32(layer), 0);
        let w = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y);
        tint += select(vec3f(1.0), s.rgb, s.a < depth) * w;
    }
    return tint;
}

// `glass_tint` at `atlas_uv` in the local tint atlas (from `vsm_lookup`), which has the depth
// atlas's page layout at a lower resolution: the 4 taps are clamped onto the page. One gather of their depths first: glass
// in front of the receiver is rare, and the four Rgba16Float loads everywhere else were 1.4 ms of
// Osaka's `lighting` and 2.6 of the corridor's with 24 more lights. A glass flag per shadow page
// saved nothing: page frusta reach far enough that 86 % of that corridor's lookups had one.
fn local_glass_tint(atlas_uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let size = vec2f(textureDimensions(t_local_glass_tint));
    let page_texels = VSM_PAGE * size.x / f32(textureDimensions(t_local_shadow).x);
    let page = floor(atlas_uv * size / page_texels) * page_texels;
    let p = atlas_uv * size - 0.5;
    let base = clamp(floor(p), page, page + page_texels - 2.0);
    let f = saturate(p - base);
    if all(textureGather(3, t_local_glass_tint, probe_sampler, (base + 1.0) / size) >= vec4f(depth)) {
        return vec3f(1.0);
    }
    var tint = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let o = vec2f(f32(i & 1u), f32(i >> 1u));
        let s = textureLoad(t_local_glass_tint, vec2<i32>(base + o), 0);
        let w = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y);
        tint += select(vec3f(1.0), s.rgb, s.a < depth) * w;
    }
    return tint;
}

fn select_cascade(pos_vs: vec3<f32>, depth_vs: f32) -> u32 {
    if depth_vs < sp.cascade_splits.x { return 0u; }
    if depth_vs < sp.cascade_splits.y { return 1u; }
    if depth_vs < sp.cascade_splits.z { return 2u; }
    let far = (sp.view_to_shadow[3] * vec4f(pos_vs, 1.0)).xy;
    return select(3u, 4u, any(abs(far) > vec2f(0.99)) && sp.view_to_shadow[4][3].w > 0.0);
}

// The cluster at `pixel`: its point, spot and area light counts are `light_grid[c × 4 + 0..3]`, and
// their indices, in that order, start at `light_indices[c × MAX_LIGHTS_PER_CLUSTER]`.
fn cluster_index(pixel: vec2<f32>, depth_vs: f32) -> u32 {
    let cx = u32(pixel.x / cp.tile_w);
    let cy = u32(pixel.y / cp.tile_h);
    let cz = min(u32(log(depth_vs / cp.z_near) * cp.log_ratio_recip), CLUSTER_Z - 1u);
    return cx + CLUSTER_X * (cy + CLUSTER_Y * cz);
}

// Contact shadows: a short march toward the light through the depth buffer catches the small-scale
// contact the shadow maps are too coarse for. After Bend Studio's screen-space shadows (Days Gone):
// the ray is stepped about a pixel at a time in screen space with no jitter, and each sample
// occludes by how far behind the depth buffer it is, so edges come out soft and stable without
// temporal accumulation.
const CONTACT_LENGTH: f32 = 0.15;
const CONTACT_MAX_STEPS: u32 = 16u;
// A sample starts to be occluded once the depth buffer is in front of it by this fraction of its
// depth (self-shadowing margin), fully by twice that, and stops past CONTACT_THICKNESS (so it
// doesn't hide behind everything in front of it).
const CONTACT_BIAS: f32 = 0.004;
const CONTACT_THICKNESS: f32 = 0.1;
// Occlusion fades out over this last fraction of the ray, so its end leaves no edge.
const CONTACT_END_FADE: f32 = 0.25;

// Transmittance along `L_ws` from `pos_ws` over up to `max_length`: down to 0 past an opaque
// occluder, and with `glass`, toward the transmittance of the glass prepass's glass it passes
// behind. `geo_N` is the surface's geometric normal (not the shading normal), or 0 for none. Lights
// behind the geometric surface are left to the shadow maps: normal-mapped detail facing them would
// otherwise march into the surface. Blended surfaces don't march the glass, which holds their own
// surface.
//
// Combine it with a shadow map's visibility by `min`, not a product: glass the tint map already
// caught would otherwise tint twice.
fn contact_shadow(geo_N: vec3<f32>, pos_ws: vec3<f32>, L_ws: vec3<f32>, max_length: f32, glass: bool) -> vec3<f32> {
    if all(geo_N == vec3f(0.0)) || dot(geo_N, L_ws) <= 0.0 || debug.disable_shadows != 0u
        || debug.disable_contact_shadows != 0u {
        return vec3f(1.0);
    }
    let dims = vec2f(cp.screen_w, cp.screen_h);
    let surface = pos_ws - relief_lift;
    let start = surface + geo_N * (CONTACT_BIAS * distance(surface, camera.inv_view[3].xyz));
    let h0 = camera.view_proj * vec4f(start, 1.0);
    var h1 = camera.view_proj * vec4f(start + L_ws * min(CONTACT_LENGTH, max_length), 1.0);
    // Clip the ray at the near plane (clip w is linear along it).
    let near = camera.depth_params.x;
    if h1.w < near {
        h1 = mix(h0, h1, (h0.w - near) / (h0.w - h1.w));
    }
    let k0 = 1.0 / h0.w;
    let k1 = 1.0 / h1.w;
    let p0 = clip_to_pixel(h0, dims);
    let delta = clip_to_pixel(h1, dims) - p0;
    // Steps land on pixel centers along the ray's dominant screen axis, and depth is interpolated
    // across the other: a point-sampled pixel's depth is off the ray's own by up to half a pixel of
    // the surface's slope, which speckles surfaces the light grazes with self-shadowing.
    let x_major = abs(delta.x) >= abs(delta.y);
    let major = select(vec2f(delta.y, p0.y), vec2f(delta.x, p0.x), x_major);
    let pixels = abs(major.x);
    let stride = max(ceil(pixels / f32(CONTACT_MAX_STEPS)), 1.0);
    let first = floor(major.y) + 0.5;

    var shadow = 0.0;
    var through = vec3f(1.0);
    for (var i = 1u; i <= CONTACT_MAX_STEPS; i++) {
        let s = (first + sign(major.x) * f32(i) * stride - major.y) / major.x;
        if s > 1.0 || pixels < 0.5 {
            break;
        }
        let px = p0 + delta * s;
        if any(px < vec2f(0.0)) || any(px >= dims) {
            break;
        }
        let k = mix(k0, k1, s);
        let ray_w = 1.0 / k;
        // `s` is linear in screen space; the fade wants the distance along the ray.
        let t = s * k1 / k;
        let fade = saturate((1.0 - t) / CONTACT_END_FADE);
        let depths = contact_depth(px, x_major);
        let scene_w = depths.x;
        if scene_w > 0.0 {
            shadow = max(shadow, contact_occlusion(ray_w - scene_w, ray_w) * fade);
            if shadow >= 1.0 {
                return vec3f(0.0);
            }
        }
        if glass && depths.y != 0.0 {
            let occlusion = contact_occlusion(ray_w - depths.y, ray_w) * fade;
            through = min(through, mix(vec3f(1.0), textureLoad(t_glass_transmittance, vec2<i32>(px), 0).rgb, occlusion));
        }
    }
    return through * (1.0 - shadow);
}

// Linear depth of the opaque surface at `px` (x), interpolated across the minor axis (y when
// `x_major`) between the two nearest pixel centers, 0 for sky; and of the glass in front of it at
// `px` (y), 0 for none. Across a depth edge (the two differ by more than the contact thickness) it
// takes the nearer, so silhouettes don't blend into what's behind them.
fn contact_depth(px: vec2<f32>, x_major: bool) -> vec2<f32> {
    let minor = select(px.x, px.y, x_major) - 0.5;
    let base = floor(minor);
    let a = vec2<i32>(select(vec2f(base, px.y), vec2f(px.x, base), x_major));
    let b = a + select(vec2<i32>(1, 0), vec2<i32>(0, 1), x_major);
    let size = vec2<i32>(i32(cp.screen_w), i32(cp.screen_h)) - 1;
    let da = textureLoad(t_contact_depth, clamp(a, vec2<i32>(0), size), 0).rg;
    let db = textureLoad(t_contact_depth, clamp(b, vec2<i32>(0), size), 0).rg;
    // `px`'s own pixel is the nearer of the two.
    let glass = select(db.y, da.y, minor - base < 0.5);
    if da.x == 0.0 || db.x == 0.0 {
        return vec2f(max(da.x, db.x), glass);
    }
    if abs(da.x - db.x) > CONTACT_THICKNESS {
        return vec2f(min(da.x, db.x), glass);
    }
    return vec2f(mix(da.x, db.x, minor - base), glass);
}

// How much a sample `in_front` behind the depth buffer is occluded.
fn contact_occlusion(in_front: f32, ray_w: f32) -> f32 {
    let bias = CONTACT_BIAS * ray_w;
    return saturate((in_front - bias) / bias) * f32(in_front < CONTACT_THICKNESS);
}

// From the pixel's surface back to the flat mesh its height map is on (`fs_relief` in gbuffer.wgsl),
// where shadow maps and traced rays know the surface to be: under it they would find it in its own
// shadow. Positions given to the lights have it added; `contact_shadow`, which marches the depth
// buffer, takes it off again.
var<private> relief_lift: vec3<f32> = vec3f(0.0);
// Share of the sun the relief lets through.
var<private> relief_sun: f32 = 1.0;

// How open the relief is there (`fs_relief`'s params), 1 off relief. Set by `fs_main`.
// shortcut: standard materials only; the others' params have no room for it.
var<private> relief_open: f32 = 1.0;

fn read_relief(pixel: vec2<i32>, view_dir: vec3<f32>) {
    let relief = textureLoad(t_normal, pixel, 0).a;
    relief_lift = view_dir * relief_offset(relief);
    relief_sun = relief_sunlight(relief);
}

// The share of a local light at cosine `n_dot_l` that gets into the relief's gaps: micro-shadowing
// (Chan 2018), the occlusion taken as a cone open around the normal. The sun has `relief_sun`.
fn relief_light(n_dot_l: f32) -> f32 {
    return saturate(max(n_dot_l, 0.0) + 2.0 * relief_open * relief_open - 1.0);
}

fn gbuffer_pos_ws(pixel: vec2<i32>) -> vec4<f32> {
    let p = clamp(pixel, vec2<i32>(0), vec2<i32>(i32(cp.screen_w), i32(cp.screen_h)) - 1);
    let d = textureLoad(t_depth, p, 0);
    let ndc = vec2f((f32(p.x) + 0.5) / cp.screen_w * 2.0 - 1.0, 1.0 - (f32(p.y) + 0.5) / cp.screen_h * 2.0);
    let h = camera.inv_view_proj * vec4f(ndc, d, 1.0);
    return vec4f(h.xyz / h.w, d);
}

// The normal of the depth buffer's surface at `pixel`, facing `view_dir`. Each axis takes the
// neighbour nearer in depth, so it holds up at object edges.
fn geometric_normal(pixel: vec2<i32>, pos_ws: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    var axes: array<vec3<f32>, 2>;
    for (var a = 0; a < 2; a++) {
        let step = vec2<i32>(i32(a == 0), i32(a == 1));
        let fwd = gbuffer_pos_ws(pixel + step);
        let back = gbuffer_pos_ws(pixel - step);
        let to_fwd = fwd.xyz - pos_ws;
        let from_back = pos_ws - back.xyz;
        let use_back = fwd.w == 0.0 || (back.w != 0.0 && dot(from_back, from_back) < dot(to_fwd, to_fwd));
        axes[a] = select(to_fwd, from_back, use_back);
    }
    let n = normalize(cross(axes[0], axes[1]));
    return select(n, -n, dot(n, view_dir) < 0.0);
}

fn view_to_world_dir(v: vec3<f32>) -> vec3<f32> {
    return (camera.inv_view * vec4f(v, 0.0)).xyz;
}

// Direct light from every light, with shadows. `surf_vs` / `surf_ws` are the same surface in view
// and world space, and `pixel` is the fragment position (cluster lookup, PCF rotation).
// `probe_capture` is for points seen by the reflection probe rather than the camera: the camera's
// light clusters don't apply, so every point light is looped over, and the sky shadow comes from
// whichever cascade contains the point. A nonzero `geo_N` (the geometric normal) adds contact
// shadows, which march the camera view's depth, so the probe capture passes 0; `contact_glass` is
// `contact_shadow`'s `glass`.
// Exposed radiance below which a local light's unshadowed contribution at a pixel is dropped,
// shadow lookup and all: a quarter of the darkest 8-bit step after ACES (MIN_VISIBLE_RADIANCE in
// rendering::pass::light_upload). Osaka's lights reach far past where they show (point lights to
// 144–387 m, emissive meshes' to 50 m), and their shadow lookups at pixels where they add nothing
// were 6 of `lighting`'s 35 ms; skipping them darkened 0.14 % of pixels by more than a level.
const FAINT_LIGHT_RADIANCE: f32 = 3.5e-4;

// `through`: the thickness (m) of a thin subsurface part light from behind passes through, so
// those lights' shadow lookups start that far further toward them, past the part's own far side,
// without contact shadows or the shadow mask (both see the part itself). Callers other than
// `fs_subsurface` pass a literal 0, which compiles that away. `lobes`: LOBES_MODEL, LOBES_HAIR or
// LOBES_SKIN, a literal everywhere; under LOBES_SKIN the specular is also summed into
// `skin_specular_sum`.
fn direct_lighting(surf_vs: Surface, surf_ws: Surface, pos_vs: vec3<f32>, pos_ws: vec3<f32>, pixel: vec2<f32>, depth_vs: f32, probe_capture: bool, geo_N: vec3<f32>, contact_glass: bool, deferred: bool, through: f32, lobes: u32) -> vec3<f32> {
    let N = surf_ws.N;
    let N_vs = surf_vs.N;
    let alpha = surf_vs.alpha;
    // A probe capture loops over every light; the camera's view only its cluster's.
    var cluster_idx = 0u;
    var light_count = light_counts.num_point;
    var spot_count = light_counts.num_spot;
    var area_count = light_counts.num_area;
    if !probe_capture {
        cluster_idx = cluster_index(pixel, depth_vs);
        light_count = light_grid[cluster_idx * 4u];
        spot_count = light_grid[cluster_idx * 4u + 1u];
        area_count = light_grid[cluster_idx * 4u + 2u];
    }
    let first_index = cluster_idx * MAX_LIGHTS_PER_CLUSTER;

    // Lights the surface can't see (wholly below its plane unless it transmits light from behind,
    // outside a spot's cone, behind a one-sided area light) skip their shadow lookup, and so do
    // lights whose unshadowed contribution here is below FAINT_LIGHT_RADIANCE. The same
    // horizon test for area lights made the pass slower (+4 ms in the corridor), so they keep theirs.
    let transmits = any(surf_vs.transmission > vec3f(0.0)) || lobes != LOBES_MODEL;
    var color = vec3f(0.0);
    for (var i = 0u; i < light_count; i++) {
        var li = i;
        if !probe_capture {
            li = light_indices[first_index + i];
        }
        let light = point_lights[li];

        let to_light = light.position_vs - pos_vs;
        let dist     = length(to_light);
        if dist >= light.radius || (!transmits && dot(N_vs, to_light) <= -light.source_radius) {
            continue;
        }

        let falloff = range_attenuation(max(dist, light.source_radius), light.radius);
        let radiance = light.color * (light.intensity * falloff * relief_light(dot(N_vs, to_light) / dist));
        let lit = light_brdf(surf_vs, to_light, dist, light.source_radius, lobes) * radiance;
        if max(lit.r, max(lit.g, lit.b)) * cp.exposure < FAINT_LIGHT_RADIANCE {
            continue;
        }
        let shift = select(0.0, through, dot(N_vs, to_light) < 0.0);
        let vis = local_visibility(light.shadow_slot, pos_ws - N * shift, shadow_normal(N, N_vs, to_light), pixel,
            select(geo_N, vec3f(0.0), shift > 0.0), view_to_world_dir(to_light / dist), dist, contact_glass, deferred && shift == 0.0);
        color += lit * vis;
        if lobes == LOBES_SKIN {
            skin_specular_sum += last_specular * radiance * vis;
        }
    }

    for (var i = 0u; i < spot_count; i++) {
        var li = i;
        if !probe_capture {
            li = light_indices[first_index + light_count + i];
        }
        let light = spot_lights[li];

        let to_light = light.position_vs - pos_vs;
        let dist     = length(to_light);
        if dist >= light.radius {
            continue;
        }

        let L  = to_light / dist;
        let cd = dot(-L, normalize(light.direction_vs));
        let t  = clamp((cd - light.outer_cos) / max(light.inner_cos - light.outer_cos, 1e-4), 0.0, 1.0);
        if t <= 0.0 || (!transmits && dot(N_vs, to_light) <= -light.source_radius) {
            continue;
        }
        let falloff = range_attenuation(max(dist, light.source_radius), light.radius);
        let radiance = light.color * (light.intensity * t * t * falloff * relief_light(dot(N_vs, L)));
        let lit = light_brdf(surf_vs, to_light, dist, light.source_radius, lobes) * radiance;
        if max(lit.r, max(lit.g, lit.b)) * cp.exposure < FAINT_LIGHT_RADIANCE {
            continue;
        }
        let shift = select(0.0, through, dot(N_vs, to_light) < 0.0);
        let vis = local_visibility(light.shadow_slot, pos_ws - N * shift, shadow_normal(N, N_vs, to_light), pixel,
            select(geo_N, vec3f(0.0), shift > 0.0), view_to_world_dir(L), dist, contact_glass, deferred && shift == 0.0);
        color += lit * vis;
        if lobes == LOBES_SKIN {
            skin_specular_sum += last_specular * radiance * vis;
        }
    }

    // Area lights, representative-point approximation. Diffuse takes light from the closest point
    // on the rectangle, specular from where the reflection ray meets it, both scaled by the area so
    // the falloff stays bounded as the surface approaches the light. Emissive meshes' lights end at
    // their range (unranged, they washed over the reflections of Osaka's signs, which the reflection
    // passes already show); the scene's have `range` f32::MAX. One loop for both: a second copy of
    // the body cost 3.5 ms in Osaka through the shader's register count.
    for (var i = 0u; i < area_count; i++) {
        var li = i;
        if !probe_capture {
            li = light_indices[first_index + light_count + spot_count + i];
        }
        let light = area_lights[li];
        let half_r = length(light.right_vs);
        let half_u = length(light.up_vs);
        if half_r <= 0.0 || half_u <= 0.0 {
            continue;
        }
        let r_dir = light.right_vs / half_r;
        let u_dir = light.up_vs / half_u;
        let normal = normalize(cross(r_dir, u_dir));
        let rel = pos_vs - light.position_vs;
        if (light.flags & AREA_TWO_SIDED) == 0u && dot(rel, normal) <= 0.0 {
            continue;
        }
        let closest = light.position_vs
            + r_dir * clamp(dot(rel, r_dir), -half_r, half_r)
            + u_dir * clamp(dot(rel, u_dir), -half_u, half_u);
        let to_light = closest - pos_vs;
        let dist2 = max(dot(to_light, to_light), 1e-4);
        if dist2 >= light.range * light.range {
            continue;
        }
        let L = to_light * inverseSqrt(dist2);
        let area = 4.0 * half_r * half_u;
        let radiance = light.color * (light.intensity * area_range_fade(dist2, light.range) * relief_light(dot(N_vs, L)));
        var lit = diffuse_term(surf_vs, L, lobes) * radiance * (area_facing(light, -L, normal) * area / (dist2 + area));

        let R = reflect(-surf_vs.V, N_vs);
        let r_dot = dot(R, normal);
        let t_hit = dot(light.position_vs - pos_vs, normal) / select(r_dot, 1.0, abs(r_dot) < 1e-4);
        var spec_point = closest;
        if abs(r_dot) >= 1e-4 && t_hit > 0.0 {
            let hit = pos_vs + R * t_hit - light.position_vs;
            spec_point = light.position_vs
                + r_dir * clamp(dot(hit, r_dir), -half_r, half_r)
                + u_dir * clamp(dot(hit, u_dir), -half_u, half_u);
        }
        let to_spec = spec_point - pos_vs;
        let spec_dist2 = max(dot(to_spec, to_spec), 1e-4);
        let L_spec = to_spec * inverseSqrt(spec_dist2);
        let spec_alpha = clamp(surf_vs.alpha + sqrt(area / PI) / (2.0 * sqrt(spec_dist2)), 0.0, 1.0);
        let spec_lit = specular_term(surf_vs, L_spec, spec_alpha, lobes) * radiance
            * (area_facing(light, -L_spec, normal) * area / (spec_dist2 + area));
        lit += spec_lit;
        if max(lit.r, max(lit.g, lit.b)) * cp.exposure < FAINT_LIGHT_RADIANCE {
            continue;
        }
        let shift = select(0.0, through, dot(N_vs, to_light) < 0.0);
        let vis = local_visibility(light.shadow_slot, pos_ws - N * shift, shadow_normal(N, N_vs, to_light), pixel,
            select(geo_N, vec3f(0.0), shift > 0.0), view_to_world_dir(L), sqrt(dist2), contact_glass, deferred && shift == 0.0);
        color += lit * vis;
        if lobes == LOBES_SKIN {
            skin_specular_sum += spec_lit * vis;
        }
    }

    for (var i = 0u; i < cp.num_sky_lights; i++) {
        let sky = sky_lights[i];
        let L = normalize((camera.inv_view * vec4f(-sky.direction_vs, 0.0)).xyz);
        if L.y < 0.0 { continue; }

        // Select cascade based on view-space depth and project into shadow space. The cascades
        // only cover the camera's frustum, so a probe capture takes the first cascade containing
        // the point and treats a point none covers as shadowed: indoor reflections must not gain
        // moonlight.
        var cascade = select_cascade(pos_vs, depth_vs);
        var covered = true;
        if probe_capture {
            covered = false;
            for (var c = 0u; c < 4u; c++) {
                let clip = sp.view_to_shadow[c] * vec4f(pos_vs, 1.0);
                let ndc = clip.xyz / clip.w;
                if all(abs(ndc.xy) <= vec2f(0.98)) && ndc.z >= 0.0 && ndc.z <= 1.0 {
                    cascade = c;
                    covered = true;
                    break;
                }
            }
        }
        let sky_shift = select(0.0, through, dot(N, L) < 0.0);
        // Offset along the normal by the reach of `sky_shadow_pcf`, as `light_shadow` is.
        let texel = cascade_texel(sp.view_to_shadow[cascade], sp.inv_shadow_map_size);
        let offset_N = select(N_vs, -N_vs, dot(N, L) < 0.0);
        let shadow_clip = sp.view_to_shadow[cascade] * vec4<f32>(pos_vs - N_vs * sky_shift + offset_N * (1.5 * texel.x), 1.0);
        let shadow_ndc  = shadow_clip.xyz / shadow_clip.w;
        let shadow_uv   = shadow_ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
        let ref_depth   = shadow_ndc.z - texel.y;

        var lit = vec3f(1.0);
        if debug.disable_shadows == 0u && !covered {
            lit = vec3f(0.0);
        } else if debug.disable_shadows == 0u &&
            shadow_uv.x >= 0.0 && shadow_uv.x <= 1.0 &&
            shadow_uv.y >= 0.0 && shadow_uv.y <= 1.0 &&
            ref_depth >= 0.0 && ref_depth <= 1.0 {
            lit = sky_shadow_pcf(shadow_uv, cascade, ref_depth) * glass_tint(t_glass_tint, shadow_uv, cascade, ref_depth);
        }

        let sky_layer = sky_mask_layer();
        if deferred && i == 0u && sky_layer < SHADOW_MASK_LAYERS && sky_shift == 0.0 {
            lit = min(lit, mask_vis[sky_layer]);
        } else if sky_shift == 0.0 {
            lit = min(lit, contact_shadow(geo_N, pos_ws, L, CONTACT_LENGTH, contact_glass));
        }
        let sky_radiance = sky.color * (sky.intensity * lit * select(1.0, cloud_transmittance(pos_ws) * relief_sun, i == 0u));
        color += light_brdf(surf_ws, L, 1.0, 0.0, lobes) * sky_radiance;
        if lobes == LOBES_SKIN {
            skin_specular_sum += last_specular * sky_radiance;
        }
    }

    return color;
}

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// Fullscreen triangle — no vertex buffer needed.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VertexOutput;
    out.pos = vec4<f32>(positions[vi], 0.0, 1.0);
    out.uv  = uvs[vi];
    return out;
}

// The sun's angular radius (rad).
const SUN_RADIUS: f32 = 0.00465;

fn sun_direction() -> vec3<f32> {
    return normalize((camera.inv_view * vec4f(-sky_lights[0].direction_vs, 0.0)).xyz);
}

// The share of the first sky light the clouds let through to `pos_ws`.
fn cloud_transmittance(pos_ws: vec3<f32>) -> f32 {
    let c = cloud_shadow_coord(cloud_shadow, pos_ws);
    if c.z <= 0.0 { return 1.0; }
    return mix(1.0, textureSampleLevel(t_cloud_shadow, probe_sampler, c.xy, 0.0).r, c.z);
}

// The sky's radiance along `ray_dir` (world, unit), clouds included, without the sun's disc. The
// reflection probe takes a dozen frames to replace a capture, so it is kept free of lightning
// (`parallax_probe` adds it back).
fn sky_color(ray_dir: vec3<f32>) -> vec3<f32> {
    if cp.num_sky_lights == 0u {
        return vec3f(0.0);
    }
    let sky = textureSampleLevel(t_sky, probe_sampler, panorama_uv(ray_dir), 0.0);
    return sky.rgb + select(FLASH_COLOR * sky.a, vec3f(0.0), probe_shading);
}

// The sun's disc: the first sky light's illuminance at the camera spread over its solid angle.
fn sun_disc(ray_dir: vec3<f32>) -> vec3<f32> {
    let cos_radius = cos(SUN_RADIUS);
    let solid_angle = 2.0 * PI * (1.0 - cos_radius);
    let edge = smoothstep(cos_radius - 2e-6, cos_radius + 2e-6, dot(ray_dir, sun_direction()));
    return sky_lights[0].color * sky_lights[0].intensity / solid_angle * edge;
}

// Stars over the sky: one in every few cells of a lattice ~0.5° wide around the camera, at a random
// spot in its cell and a random brightness, each about a pixel across, fading toward the horizon.
// shortcut: they don't turn with the hour nor show in reflections; rotate `dir` about the celestial
// pole if a timelapse looks wrong.
fn stars(dir: vec3<f32>) -> f32 {
    let p = dir * 120.0;
    let cell = floor(p);
    let h = fract(sin(vec4f(dot(cell, vec3f(12.9898, 78.233, 37.719)), dot(cell, vec3f(39.346, 11.135, 83.155)), dot(cell, vec3f(73.156, 52.235, 9.151)), dot(cell, vec3f(27.73, 61.17, 45.33)))) * 43758.5453);
    if h.w < 0.96 { return 0.0; }
    let d = length(p - (cell + 0.2 + h.xyz * 0.6));
    return pow((h.w - 0.96) / 0.04, 3.0) * smoothstep(0.15, 0.0, d) * smoothstep(0.0, 0.15, dir.y);
}

struct LightingOutput {
    // Diffuse + direct specular.
    @location(0) lit: vec4<f32>,
    // rgb: env BRDF weight for reflections (0 = no reflection), a: roughness.
    @location(1) specular_weight: vec4<f32>,
    // Probe-based reflection × weight, exposed. The composite pass uses it where SSR misses.
    @location(2) specular_fallback: vec4<f32>,
}

// Ambient occlusion brightened by interreflections off the occluders, assumed to share the
// surface's albedo (Jimenez et al. 2016, cubic fit).
fn multi_bounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    return max(vec3f(ao), ((ao * a + b) * ao + c) * ao);
}

// Occlusion of reflections from ambient occlusion (Lagarde & de Rousiers 2014): creases lose
// reflections, more so for rough surfaces and at grazing angles.
fn specular_occlusion(n_dot_v: f32, ao: f32, roughness: f32) -> f32 {
    return saturate(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

fn unreflective(color: vec3<f32>) -> LightingOutput {
    return LightingOutput(vec4f(color, 1.0), vec4f(0.0), vec4f(0.0));
}

@fragment
fn fs_main(in: VertexOutput) -> LightingOutput {
    let frag_xy = vec2<i32>(i32(in.pos.x), i32(in.pos.y));

    let ndc_x = in.pos.x / cp.screen_w * 2.0 - 1.0;
    let ndc_y = 1.0 - in.pos.y / cp.screen_h * 2.0;

    let depth_v  = textureLoad(t_depth, frag_xy, 0);

    // Reversed-Z: depth_v == 0 means "at far plane / sky" — no geometry.
    if depth_v == 0.0 {
        if cp.num_sky_lights == 0u {
            return unreflective(vec3f(0.0));
        }
        let far_ws4  = camera.inv_view_proj * vec4f(ndc_x, ndc_y, 0.0, 1.0);
        let near_ws4 = camera.inv_view_proj * vec4f(ndc_x, ndc_y, 1.0, 1.0);
        let ray_dir  = normalize(far_ws4.xyz / far_ws4.w - near_ws4.xyz / near_ws4.w);
        var sky = textureSampleLevel(t_sky_view, probe_sampler, sky_view_uv(ray_dir, sun_direction()), 0.0).rgb;
        // The panorama's ground, clear of its blurry horizon.
        sky = mix(sky, sky_color(ray_dir), smoothstep(0.0, 0.05, -ray_dir.y));
        return unreflective((sky + sun_disc(ray_dir) + stars(ray_dir) * cloud_shadow.light.w) * cp.exposure);
    }

    switch debug.view {
        case 1u: { return unreflective(textureSample(t_albedo, s_linear, in.uv).rgb); }
        case 2u: { return unreflective(textureSample(t_normal, s_linear, in.uv).rgb); }
        case 3u: {
            let material = textureSample(t_material, s_linear, in.uv);
            return unreflective(material.rgb);
        }
        case 4u: { return unreflective(textureSample(t_emissive, s_linear, in.uv).rgb * cp.exposure); }
        case 7u: { return unreflective(vec3f(textureSample(t_material, s_linear, in.uv).b)); }
        default: {}
    }

    let albedo_raw = textureSample(t_albedo, s_linear, in.uv).rgb;
    let albedo     = select(albedo_raw, vec3f(1.0), debug.disable_albedo != 0u);
    let norm_enc   = textureSample(t_normal, s_linear, in.uv).rgb;
    let material   = textureSample(t_material, s_linear, in.uv);
    let roughness  = max(material.r, MIN_ROUGHNESS);
    let metallic   = material.g;
    let emissive   = textureSample(t_emissive, s_linear, in.uv).rgb;
    let params     = textureSample(t_params, s_linear, in.uv);
    let shading    = decode_shading(material.a);
    let transmission_raw = select(vec4f(0.0), params, shading == SHADING_TRANSMISSIVE);
    // The material's occlusion times `ao`'s (rendering::pass::ao writes it into this channel).
    let ao         = material.b;

    // Reconstruct view-space depth from reversed-Z depth buffer value.
    // z_view_pos = z_near * z_far / (depth * (z_far - z_near) + z_near)
    let depth_vs = cp.z_near * cp.z_far / (depth_v * (cp.z_far - cp.z_near) + cp.z_near);
    let pos_vs = vec3<f32>(
        ndc_x * depth_vs * cp.inv_proj_00,
        ndc_y * depth_vs * cp.inv_proj_11,
        -depth_vs,
    );

    // Decode world-space normal (stored as (N + 1) / 2 in GBuffer)
    let N = normalize(norm_enc * 2.0 - vec3<f32>(1.0));
    // Local lights are in view space. inv_view is rigid, so N * M == transpose(M) * N maps world -> view.
    let N_vs = normalize(N * mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz));

    // Reconstruct world-space position from NDC + raw depth
    let pos_ws4 = camera.inv_view_proj * vec4f(ndc_x, ndc_y, depth_v, 1.0);
    let pos_ws  = pos_ws4.xyz / pos_ws4.w;

    if debug.view == 6u {
        let colors = array<vec3<f32>, 7>(
            vec3f(1.0, 0.0, 0.0), vec3f(1.0, 0.5, 0.0), vec3f(1.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0),
            vec3f(0.0, 1.0, 1.0), vec3f(0.0, 0.0, 1.0), vec3f(0.5, 0.0, 1.0),
        );
        for (var slot = 0u; slot < shadowed.count; slot++) {
            vsm_resolved_mip = -1.0;
            let first = local_shadow.faces[slot * 6u];
            if first.shape.x == 0.0 || distance(pos_ws, first.light.xyz) > first.shape.w {
                continue;
            }
            light_shadow(slot, pos_ws, N, in.pos.xy);
            if vsm_resolved_mip >= 0.0 {
                return unreflective(colors[u32(vsm_resolved_mip)] * 0.5 + albedo * 0.5);
            }
        }
        return unreflective(albedo * 0.3);
    }
    if debug.view == 5u {
        var vis = vec3f(1.0);
        for (var slot = 0u; slot < min(shadowed.count, 3u); slot++) {
            vis[slot] = dot(light_shadow(slot, pos_ws, N, in.pos.xy), vec3f(1.0 / 3.0));
        }
        return unreflective(vis);
    }

    // Debug: visualise light density per cluster.
    if cp.debug_mode == 1u {
        let c = cluster_index(in.pos.xy, depth_vs) * 4u;
        let heat = f32(light_grid[c] + light_grid[c + 1u] + light_grid[c + 2u]) / f32(MAX_LIGHTS_PER_CLUSTER);
        return unreflective(vec3f(heat, 0.3, 1.0 - heat));
    }

    let cam_pos  = camera.inv_view[3].xyz;
    let view_dir = normalize(cam_pos - pos_ws);

    let diffuse_color = albedo * (1.0 - metallic) * (1.0 - transmission_raw.a);
    // A thin subsurface part's light from behind is `fs_subsurface`'s.
    let transmission = diffuse_transmission(transmission_raw, metallic);
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let alpha = roughness * roughness;
    // The shading model's lobe: GGX alphas from perceptual roughness, the anisotropic direction
    // in world space.
    var layer = vec4f(0.0);
    var T = vec3f(0.0);
    if shading == SHADING_CLEARCOAT {
        let coat_roughness = max(params.g, MIN_ROUGHNESS);
        layer = vec4f(params.r, coat_roughness * coat_roughness, 0.0, 0.0);
    } else if shading == SHADING_SHEEN {
        let sheen_roughness = max(params.a, MIN_ROUGHNESS);
        layer = vec4f(params.rgb, sheen_roughness * sheen_roughness);
    } else if shading == SHADING_ANISOTROPIC {
        layer = vec4f(params.r, 0.0, 0.0, 0.0);
        T = decode_tangent(N, params.g);
    } else if shading == SHADING_HAIR {
        // For the reflection only: hair's direct light is `fs_hair`'s.
        T = decode_tangent(N, params.r);
    }
    let view_rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    // Local lights are shaded in view space, sky lights and probes in world space.
    let layer_vs = select(layer, vec4f(layer.x, T * view_rot), shading == SHADING_ANISOTROPIC);
    let surf_vs = Surface(N_vs, normalize(-pos_vs), diffuse_color, f0, alpha, transmission, shading, layer_vs);
    let surf_ws = Surface(N, view_dir, diffuse_color, f0, alpha, transmission, shading, select(layer, vec4f(layer.x, T), shading == SHADING_ANISOTROPIC));
    let n_dot_v = max(dot(N, view_dir), 1e-4);
    let coat_v = coat_fresnel(surf_ws, n_dot_v);

    var color = vec3f(0.0);
    var out: LightingOutput;
    if debug.disable_indirect == 0u {
        color = diffuse_color * (1.0 - coat_v) * multi_bounce_ao(ao, albedo) * sample_probe_irradiance(pos_ws, N, N, view_dir);
        if any(transmission > vec3f(0.0)) {
            color += transmission * sample_probe_irradiance(pos_ws, -N, -N, view_dir);
        }

        // Reflections are added by the composite pass: SSR where it hits, else the probe. A clear
        // coat adds its own reflection over what reaches the base, at its roughness (one lookup:
        // the coat's dominates); anisotropy bends the lookup normal across the stretch (as the glTF
        // sample viewer does).
        if debug.disable_specular == 0u && debug.disable_reflections == 0u {
            // A strand always has a side facing the viewer: no grazing boost from the card's normal,
            // and the azimuthal spread makes its reflection rougher.
            let hair = shading == SHADING_HAIR;
            var weight = env_brdf_approx(f0, roughness, select(n_dot_v, 1.0, hair));
            var reflect_roughness = select(roughness, sqrt(roughness), hair);
            var reflect_N = N;
            if shading == SHADING_CLEARCOAT {
                weight = weight * (1.0 - coat_v) + vec3f(coat_v);
                reflect_roughness = mix(roughness, sqrt(layer.y), layer.x);
            } else if shading == SHADING_ANISOTROPIC || shading == SHADING_HAIR {
                let across = cross(N, T);
                let bent = normalize(cross(cross(across, view_dir), across));
                let strength = select(layer.x, 1.0, shading == SHADING_HAIR);
                let a = pow(1.0 - strength * (1.0 - roughness), 4.0);
                reflect_N = normalize(mix(bent, N, a));
            }
            weight *= specular_occlusion(n_dot_v, ao, reflect_roughness);
            let env = reflected_radiance(pos_ws, reflect_N, view_dir, reflect_roughness);
            out.specular_weight = vec4f(weight, reflect_roughness);
            out.specular_fallback = vec4f(env * weight * cp.exposure, 1.0);
        }
    }
    if debug.view == 8u {
        return unreflective(color * cp.exposure);
    }

    // Hair's direct light is `fs_hair`'s, skin's `fs_subsurface`'s.
    if debug.disable_direct == 0u && shading != SHADING_HAIR && shading != SHADING_SUBSURFACE {
        if SHADOW_MASK && (shadowed.mask_slots.x != SHADOW_SLOT_NONE || sky_mask_layer() == 0u) {
            upsample_shadow_mask(frag_xy, pos_ws, N, depth_vs);
        }
        read_relief(frag_xy, view_dir);
        relief_open = select(1.0, 1.0 - params.a, shading == SHADING_STANDARD);
        color += direct_lighting(surf_vs, surf_ws, pos_vs + relief_lift * view_rot, pos_ws + relief_lift, in.pos.xy, depth_vs, false, geometric_normal(frag_xy, pos_ws, view_dir), true, SHADOW_MASK, 0.0, LOBES_MODEL);
    }

    color += emissive;
    out.lit = vec4<f32>(color * cp.exposure, 1.0);
    return out;
}

struct SubsurfaceOutput {
    // `sss`'s input: the pixel's diffuse light, front and through (exposed).
    @location(0) diffuse: vec4<f32>,
    // Added onto `lit` (which `fs_main` lit indirectly only): the direct light, front and through.
    @location(1) through: vec4<f32>,
}

// Subsurface pixels' diffuse light, for `sss` to blur: the indirect light `fs_main` put in `lit`,
// the direct light from the front under skin's lobes (`skin_diffuse`, `skin_specular`; `fs_main`
// leaves it out) and what passes through a thin part from behind; all but the indirect also go
// onto `lit`, with the specular, which `sss` doesn't blur. 0 elsewhere. A draw of its own, made
// only while a mesh scatters, so `fs_main` (whose register count every pixel pays for) carries
// neither the skin lobes nor the shifted shadows.
@fragment
fn fs_subsurface(in: VertexOutput) -> SubsurfaceOutput {
    let frag_xy = vec2<i32>(in.pos.xy);
    let depth_v = textureLoad(t_depth, frag_xy, 0);
    let material = textureLoad(t_material, frag_xy, 0);
    var out: SubsurfaceOutput;
    if depth_v == 0.0 || decode_shading(material.a) != SHADING_SUBSURFACE || debug.view != 0u || cp.debug_mode != 0u {
        return out;
    }
    let albedo = select(textureLoad(t_albedo, frag_xy, 0).rgb, vec3f(1.0), debug.disable_albedo != 0u);
    let roughness = max(material.r, MIN_ROUGHNESS);
    let metallic = material.g;
    let ndc_x = in.pos.x / cp.screen_w * 2.0 - 1.0;
    let ndc_y = 1.0 - in.pos.y / cp.screen_h * 2.0;
    let depth_vs = cp.z_near * cp.z_far / (depth_v * (cp.z_far - cp.z_near) + cp.z_near);
    let pos_vs = vec3<f32>(ndc_x * depth_vs * cp.inv_proj_00, ndc_y * depth_vs * cp.inv_proj_11, -depth_vs);
    let N = normalize(textureLoad(t_normal, frag_xy, 0).rgb * 2.0 - 1.0);
    let N_vs = normalize(N * mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz));
    let pos_ws4 = camera.inv_view_proj * vec4f(ndc_x, ndc_y, depth_v, 1.0);
    let pos_ws = pos_ws4.xyz / pos_ws4.w;
    let view_dir = normalize(camera.inv_view[3].xyz - pos_ws);
    let diffuse_color = albedo * (1.0 - metallic);
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let thickness = textureLoad(t_emissive, frag_xy, 0).a;
    let transmission = subsurface_transmission(albedo, metallic, textureLoad(t_params, frag_xy, 0), thickness);
    let alpha = roughness * roughness;
    // The front (skin's lobes), then the back (transmission only, shadows past the part).
    let front_vs = standard_surface(N_vs, normalize(-pos_vs), diffuse_color, f0, alpha, vec3f(0.0));
    let front_ws = standard_surface(N, view_dir, diffuse_color, f0, alpha, vec3f(0.0));
    var back_vs = front_vs;
    var back_ws = front_ws;
    back_vs.model = SHADING_DIFFUSE_ONLY;
    back_ws.model = SHADING_DIFFUSE_ONLY;
    back_vs.diffuse_color = vec3f(0.0);
    back_ws.diffuse_color = vec3f(0.0);
    back_vs.transmission = transmission;
    back_ws.transmission = transmission;

    var front = vec3f(0.0);
    var direct = vec3f(0.0);
    var through = vec3f(0.0);
    if debug.disable_indirect == 0u {
        front = diffuse_color * multi_bounce_ao(material.b, albedo) * sample_probe_irradiance(pos_ws, N, N, view_dir);
        if any(transmission > vec3f(0.0)) {
            through = transmission * sample_probe_irradiance(pos_ws, -N, -N, view_dir);
        }
    }
    if debug.disable_direct == 0u {
        if SHADOW_MASK && (shadowed.mask_slots.x != SHADOW_SLOT_NONE || sky_mask_layer() == 0u) {
            upsample_shadow_mask(frag_xy, pos_ws, N, depth_vs);
        }
        let geo_N = geometric_normal(frag_xy, pos_ws, view_dir);
        skin_specular_sum = vec3f(0.0);
        direct = direct_lighting(front_vs, front_ws, pos_vs, pos_ws, in.pos.xy, depth_vs, false, geo_N, true, SHADOW_MASK, 0.0, LOBES_SKIN);
        if any(transmission > vec3f(0.0)) {
            through += direct_lighting(back_vs, back_ws, pos_vs, pos_ws, in.pos.xy, depth_vs, false, geo_N, true, SHADOW_MASK, thickness, LOBES_MODEL);
        }
    }
    out.diffuse = vec4f((front + direct - skin_specular_sum + through) * cp.exposure, 1.0);
    out.through = vec4f((direct + through) * cp.exposure, 0.0);
    return out;
}

// Hair pixels' direct light (`hair_specular`, `hair_diffuse`), added onto `lit` after `fs_main`
// (which lit them indirectly only); other pixels are discarded. A draw of its own, made only while
// a mesh is hair, so `fs_main` doesn't carry the hair lobes. Writes 0 to `sss`'s diffuse target.
@fragment
fn fs_hair(in: VertexOutput) -> SubsurfaceOutput {
    let frag_xy = vec2<i32>(in.pos.xy);
    let depth_v = textureLoad(t_depth, frag_xy, 0);
    let material = textureLoad(t_material, frag_xy, 0);
    if depth_v == 0.0 || decode_shading(material.a) != SHADING_HAIR || debug.view != 0u || cp.debug_mode != 0u || debug.disable_direct != 0u {
        discard;
    }
    let albedo = select(textureLoad(t_albedo, frag_xy, 0).rgb, vec3f(1.0), debug.disable_albedo != 0u);
    let roughness = max(material.r, MIN_ROUGHNESS);
    let metallic = material.g;
    let params = textureLoad(t_params, frag_xy, 0);
    let ndc_x = in.pos.x / cp.screen_w * 2.0 - 1.0;
    let ndc_y = 1.0 - in.pos.y / cp.screen_h * 2.0;
    let depth_vs = cp.z_near * cp.z_far / (depth_v * (cp.z_far - cp.z_near) + cp.z_near);
    let pos_vs = vec3<f32>(ndc_x * depth_vs * cp.inv_proj_00, ndc_y * depth_vs * cp.inv_proj_11, -depth_vs);
    let N = normalize(textureLoad(t_normal, frag_xy, 0).rgb * 2.0 - 1.0);
    let view_rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let N_vs = normalize(N * view_rot);
    let pos_ws4 = camera.inv_view_proj * vec4f(ndc_x, ndc_y, depth_v, 1.0);
    let pos_ws = pos_ws4.xyz / pos_ws4.w;
    let view_dir = normalize(camera.inv_view[3].xyz - pos_ws);
    let T = decode_tangent(N, params.r);
    let shift = params.g * MAX_HAIR_SHIFT;
    let diffuse_color = albedo * (1.0 - metallic);
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let alpha = roughness * roughness;
    let surf_vs = Surface(N_vs, normalize(-pos_vs), diffuse_color, f0, alpha, vec3f(0.0), SHADING_HAIR, vec4f(T * view_rot, shift));
    let surf_ws = Surface(N, view_dir, diffuse_color, f0, alpha, vec3f(0.0), SHADING_HAIR, vec4f(T, shift));
    if SHADOW_MASK && (shadowed.mask_slots.x != SHADOW_SLOT_NONE || sky_mask_layer() == 0u) {
        upsample_shadow_mask(frag_xy, pos_ws, N, depth_vs);
    }
    let direct = direct_lighting(surf_vs, surf_ws, pos_vs, pos_ws, in.pos.xy, depth_vs, false, geometric_normal(frag_xy, pos_ws, view_dir), true, SHADOW_MASK, 0.0, LOBES_HAIR);
    var out: SubsurfaceOutput;
    out.through = vec4f(direct * cp.exposure, 0.0);
    return out;
}

// Shadow mask texels further than this fraction of the view depth from a pixel's tangent plane
// don't contribute to it.
const MASK_PLANE_TOLERANCE: f32 = 0.02;

// The shadow mask at full-resolution `pixel`. Mask texel q holds pixel 2q, so an even pixel reads
// its own texel and the others interpolate their 2 or 4 neighbours, weighted by how close each
// one's surface is to this pixel's tangent plane and normal, so shadows don't bleed across depth
// edges or creases. Where none is close it takes the closest.
fn upsample_shadow_mask(pixel: vec2<i32>, pos_ws: vec3<f32>, N: vec3<f32>, depth_vs: f32) {
    let size = vec2<i32>(textureDimensions(t_shadow_mask));
    let p = vec2f(pixel) * 0.5;
    let base = vec2<i32>(floor(p));
    let f = p - floor(p);
    var weights = vec4f(0.0);
    var texels: array<vec2<i32>, 4>;
    var closest = 0u;
    var closest_dist = 1e30;
    for (var i = 0u; i < 4u; i++) {
        let o = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let bilinear = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y));
        texels[i] = min(base + o, size - 1);
        if bilinear == 0.0 {
            continue;
        }
        let at = gbuffer_pos_ws(texels[i] * 2);
        let plane_dist = select(abs(dot(at.xyz - pos_ws, N)), 1e20, at.w == 0.0);
        let n = normalize(textureLoad(t_normal, texels[i] * 2, 0).rgb * 2.0 - 1.0);
        weights[i] = bilinear * saturate(1.0 - plane_dist / (MASK_PLANE_TOLERANCE * depth_vs))
            * pow(saturate(dot(n, N)), 4.0);
        if plane_dist < closest_dist {
            closest_dist = plane_dist;
            closest = i;
        }
    }
    let total = weights.x + weights.y + weights.z + weights.w;
    if total < 1e-3 {
        weights = vec4f(0.0);
        weights[closest] = 1.0;
    } else {
        weights /= total;
    }
    let sky_layer = sky_mask_layer();
    for (var layer = 0u; layer < SHADOW_MASK_LAYERS; layer++) {
        if shadowed.mask_slots[layer] == SHADOW_SLOT_NONE && layer != sky_layer {
            break;
        }
        var vis = vec3f(0.0);
        for (var i = 0u; i < 4u; i++) {
            if weights[i] > 0.0 {
                vis += weights[i] * textureLoad(t_shadow_mask, texels[i], layer, 0).rgb;
            }
        }
        mask_vis[layer] = vis;
    }
}

struct ShadowMaskOutput {
    @location(0) layer0: vec4<f32>,
    @location(1) layer1: vec4<f32>,
    @location(2) layer2: vec4<f32>,
    @location(3) layer3: vec4<f32>,
}

// The shadow mask: shadow map and contact visibility (`local_visibility`) of the lights in
// `shadowed.mask_slots`, one per target, at every other pixel in both axes. Lights are seen from
// their shadow origin, so area lights' contact rays aim at their centre rather than the closest
// point. Out of a light's range it's 1. The next free layer gets the first sky light's contact
// shadow (`sky_mask_layer`).
@fragment
fn fs_shadow_mask(in: VertexOutput) -> ShadowMaskOutput {
    var vis = array<vec3<f32>, 4>(vec3f(1.0), vec3f(1.0), vec3f(1.0), vec3f(1.0));
    let size = vec2<i32>(i32(cp.screen_w), i32(cp.screen_h));
    let pixel = min(vec2<i32>(in.pos.xy) * 2, size - 1);
    let at = gbuffer_pos_ws(pixel);
    if at.w != 0.0 {
        let pos_ws = at.xyz;
        let N = normalize(textureLoad(t_normal, pixel, 0).rgb * 2.0 - 1.0);
        let view_dir = normalize(camera.inv_view[3].xyz - pos_ws);
        let geo_N = geometric_normal(pixel, pos_ws, view_dir);
        read_relief(pixel, view_dir);
        let flat_ws = pos_ws + relief_lift;
        let frag = vec2f(pixel) + 0.5;
        for (var layer = 0u; layer < SHADOW_MASK_LAYERS; layer++) {
            let slot = shadowed.mask_slots[layer];
            if slot == SHADOW_SLOT_NONE {
                break;
            }
            let face = local_shadow.faces[slot * 6u];
            let to_light = face.light.xyz - pos_ws;
            let dist = length(to_light);
            if face.shape.x == 0.0 || dist >= face.shape.w {
                continue;
            }
            let L = to_light / dist;
            vis[layer] = local_visibility(slot, flat_ws, select(N, -N, dot(N, L) < 0.0), frag, geo_N, L, dist, true, false);
        }
        let sky_layer = sky_mask_layer();
        if sky_layer < SHADOW_MASK_LAYERS {
            let L = normalize((camera.inv_view * vec4f(-sky_lights[0].direction_vs, 0.0)).xyz);
            if L.y >= 0.0 {
                vis[sky_layer] = contact_shadow(geo_N, flat_ws, L, CONTACT_LENGTH, true);
            }
        }
    }
    return ShadowMaskOutput(vec4f(vis[0], 1.0), vec4f(vis[1], 1.0), vec4f(vis[2], 1.0), vec4f(vis[3], 1.0));
}

// ---------------------------------------------------------------------------------------------
// Forward shading of `Blend` meshes (rendering::pass::transparent). Shares groups 1–4 with the
// deferred path above; group 0 is replaced by the bindings below and group 5 holds the material.

// The composited opaque scene (exposed HDR).
@group(0) @binding(6) var t_scene: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> models: array<Model>;
// `t_scene` with a blurred mip chain, sampled through `s_linear` (clamped) for refraction and
// rough transmission.
@group(0) @binding(8) var t_behind: texture_2d<f32>;
// Source level of the `t_behind` mip chain build.
@group(0) @binding(10) var t_blit: texture_2d<f32>;
// The deferred `lit` and `specular_weight` targets, for `glass_ssr` hits.
@group(0) @binding(20) var t_scene_lit: texture_2d<f32>;
@group(0) @binding(21) var t_scene_specular_weight: texture_2d<f32>;
// The froxel fog volume (rendering::pass::fog_volume), for the fog in front of each surface (glass;
// particles in `cs_particle_light`).
@group(0) @binding(45) var t_fog_volume: texture_3d<f32>;

@group(5) @binding(0) var m_albedo: texture_2d<f32>;
@group(5) @binding(1) var m_normal: texture_2d<f32>;
// glTF layout: G = roughness, B = metallic.
@group(5) @binding(2) var m_metallic_roughness: texture_2d<f32>;
@group(5) @binding(3) var m_emissive: texture_2d<f32>;
@group(5) @binding(4) var m_sampler: sampler;

// Copies the opaque scene into the transparent pass's target before blending onto it.
@fragment
fn fs_background(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureLoad(t_scene, vec2<i32>(in.pos.xy), 0);
}

@fragment
fn fs_scene_copy(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureLoad(t_blit, vec2<i32>(in.pos.xy), 0);
}

// Four bilinear taps one source texel off the destination center: a 4×4 tent over the source,
// smoother than a 2×2 box when the coarse levels are magnified.
@fragment
fn fs_scene_downsample(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2f(textureDimensions(t_blit));
    let a = textureSampleLevel(t_blit, s_linear, in.uv + vec2f(-texel.x, -texel.y), 0.0);
    let b = textureSampleLevel(t_blit, s_linear, in.uv + vec2f( texel.x, -texel.y), 0.0);
    let c = textureSampleLevel(t_blit, s_linear, in.uv + vec2f(-texel.x,  texel.y), 0.0);
    let d = textureSampleLevel(t_blit, s_linear, in.uv + vec2f( texel.x,  texel.y), 0.0);
    return (a + b + c + d) * 0.25;
}

// Where the scene behind a transmissive surface is seen, as a `t_behind` UV. Thin-walled surfaces
// (thickness 0) see straight through; volumes follow the refracted view ray `thickness` deep and
// look up the opaque scene where it leaves. Falls back to the straight-through UV near the screen
// edge and where the refracted point lands on something in front of the surface.
fn refracted_uv(m: Model, frag: vec4<f32>, pos_ws: vec3<f32>, N: vec3<f32>, view_dir: vec3<f32>, thickness: f32) -> vec2<f32> {
    let screen = vec2f(textureDimensions(t_behind));
    let straight = frag.xy / screen;
    if thickness <= 0.0 {
        return straight;
    }
    let ray = refract(-view_dir, N, 1.0 / m.transmission.y);
    if dot(ray, ray) == 0.0 {
        return straight;
    }
    let exit = camera.view_proj * vec4f(pos_ws + normalize(ray) * thickness, 1.0);
    if exit.w <= 0.0 {
        return straight;
    }
    let bent = (exit.xy / exit.w) * vec2f(0.5, -0.5) + 0.5;
    let edge = min(min(bent.x, bent.y), min(1.0 - bent.x, 1.0 - bent.y));
    let uv = mix(straight, bent, smoothstep(0.0, 0.05, edge));

    let pixel = clamp(vec2<i32>(uv * screen), vec2<i32>(0), vec2<i32>(screen) - 1);
    // Reversed-Z: a larger depth is nearer the camera.
    if textureLoad(t_depth, pixel, 0) > frag.z {
        return straight;
    }
    return uv;
}

// Screen-space reflections for blended surfaces, ported from ssr.wgsl with fewer steps: blended
// surfaces aren't in the G-buffer, so the opaque `ssr` pass can't cover them.
const GLASS_SSR_MAX_DISTANCE:   f32 = 50.0;
const GLASS_SSR_MAX_STEPS:      u32 = 32u;
const GLASS_SSR_STEP_PIXELS:    f32 = 3.0;
const GLASS_SSR_REFINE_STEPS:   u32 = 5u;
const GLASS_SSR_THICKNESS:      f32 = 0.03;

fn linear_depth(d: f32) -> f32 {
    let n = camera.depth_params.x;
    let f = camera.depth_params.y;
    return n * f / (d * (f - n) + n);
}

// Marches the reflection ray `R` from `pos_ws` against the G-buffer depth. Returns the opaque
// scene where it lands (exposed) and the confidence in a.
fn glass_ssr(pos_ws: vec3<f32>, R: vec3<f32>, frag: vec2<f32>, roughness: f32, max_steps: u32) -> vec4<f32> {
    let dims = vec2f(textureDimensions(t_depth));
    let cam_pos = camera.inv_view[3].xyz;
    let to_view = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let R_vs = R * to_view;
    let pos_vs = (pos_ws - cam_pos) * to_view;

    var dist = GLASS_SSR_MAX_DISTANCE;
    if R_vs.z > 0.0 {
        dist = min(dist, (-1.01 * camera.depth_params.x - pos_vs.z) / R_vs.z);
    }
    if dist <= 0.0 {
        return vec4f(0.0);
    }

    let h0 = camera.view_proj * vec4f(pos_ws, 1.0);
    let h1 = camera.view_proj * vec4f(pos_ws + R * dist, 1.0);
    let k0 = 1.0 / h0.w;
    let k1 = 1.0 / h1.w;
    let p0 = clip_to_pixel(h0, dims);
    let delta = clip_to_pixel(h1, dims) - p0;
    let steps = u32(clamp(length(delta) / GLASS_SSR_STEP_PIXELS, 1.0, f32(max_steps)));
    let jitter = fract(52.9829189 * fract(dot(frag, vec2f(0.06711056, 0.00583715))));

    var lo = 0.0;
    var hi = -1.0;
    for (var i = 1u; i <= steps; i++) {
        let s = (f32(i) - jitter) / f32(steps);
        let p = p0 + delta * s;
        if any(p < vec2f(0.0)) || any(p >= dims) {
            break;
        }
        let scene_d = textureLoad(t_depth, vec2<i32>(p), 0);
        if scene_d > 0.0 && 1.0 / mix(k0, k1, s) > linear_depth(scene_d) {
            hi = s;
            break;
        }
        lo = s;
    }
    if hi < 0.0 {
        return vec4f(0.0);
    }

    // Unlike ssr.wgsl, the thickness test runs after refining the first crossing: with few steps a
    // step can jump past a surface's whole thickness window. A crossing that is still far behind
    // after refining went behind a depth discontinuity, not into a surface.
    for (var i = 0u; i < GLASS_SSR_REFINE_STEPS; i++) {
        let mid = 0.5 * (lo + hi);
        let scene_d = textureLoad(t_depth, vec2<i32>(p0 + delta * mid), 0);
        if scene_d > 0.0 && 1.0 / mix(k0, k1, mid) > linear_depth(scene_d) {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let hit_px = p0 + delta * hi;
    let hit_w = linear_depth(textureLoad(t_depth, vec2<i32>(hit_px), 0));
    if 1.0 / mix(k0, k1, hi) - hit_w > GLASS_SSR_THICKNESS * hit_w {
        return vec4f(0.0);
    }
    let hit_N = normalize(textureLoad(t_normal, vec2<i32>(hit_px), 0).rgb * 2.0 - 1.0);
    if dot(hit_N, R) > 0.0 {
        return vec4f(0.0);
    }
    let hit_uv = hit_px / dims;
    // The mip whose texel matches composite.wgsl's opaque SSR blur radius (roughness × 32 px).
    let lod = log2(max(roughness * 32.0, 1.0));
    // `t_behind` has the hit surface's reflections as the camera sees them, not as the ray does
    // (see ssr.wgsl's `hit_color`): glossy hits take `lit`, which has none but isn't blurred.
    let hit_roughness = textureLoad(t_scene_specular_weight, vec2<i32>(hit_px), 0).a;
    let color = mix(textureSampleLevel(t_scene_lit, s_linear, hit_uv, 0.0).rgb,
        textureSampleLevel(t_behind, s_linear, hit_uv, lod).rgb,
        smoothstep(SSR_BOUNCE_MIN_ROUGHNESS, SSR_BOUNCE_FULL_ROUGHNESS, hit_roughness));

    let edge = min(hit_uv, 1.0 - hit_uv);
    let confidence = smoothstep(0.0, 0.08, min(edge.x, edge.y))
        * (1.0 - smoothstep(SSR_FADE_ROUGHNESS, SSR_MAX_ROUGHNESS, roughness))
        * (1.0 - smoothstep(0.1, 0.5, R_vs.z))
        * (1.0 - smoothstep(0.7, 1.0, hi));
    return vec4f(color, confidence);
}

// Invariant so the reflection probe's depth prepass and shading pass produce identical depths.
struct ForwardVertex {
    @builtin(position) @invariant pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) world_tangent: vec4<f32>,
    @location(5) @interpolate(flat) instance: u32,
}

@vertex
fn vs_forward(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) tangent: vec4<f32>,
    @builtin(instance_index) instance: u32,
) -> ForwardVertex {
    let m = models[instance];
    let world = m.model * vec4f(position, 1.0);
    var out: ForwardVertex;
    out.pos = camera.view_proj * world;
    out.world_pos = world.xyz / world.w;
    out.world_normal = normalize((m.normal * vec4f(normal, 0.0)).xyz);
    out.color = color;
    out.uv = uv;
    out.world_tangent = vec4f(normalize((m.model * vec4f(tangent.xyz, 0.0)).xyz), tangent_sign(tangent.w));
    out.instance = instance;
    return out;
}

// Premultiplied output, blended as `src + dst × (1 − src.a)`. Base color alpha is coverage and
// scales the diffuse and emitted light; specular is kept at full strength so nearly clear glass
// still catches highlights and reflections. Of the covered part, `transmission` passes the scene
// behind through, tinted by the base color and minus what Fresnel reflects. The scene behind is
// offset by refraction through the volume thickness (see `refracted_uv`), blurred by roughness and
// absorbed along the thickness by the volume attenuation (Beer–Lambert).
@fragment
fn fs_forward(in: ForwardVertex, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let m = models[in.instance];
    let base = textureSample(m_albedo, m_sampler, in.uv) * m.base_color * vec4f(in.color, 1.0);
    let normal_sample = textureSample(m_normal, m_sampler, in.uv).rgb;
    let mr = textureSample(m_metallic_roughness, m_sampler, in.uv);
    let emissive = textureSample(m_emissive, m_sampler, in.uv).rgb * m.emissive.rgb;

    var Ng = normalize(in.world_normal);
    if !front_facing {
        Ng = -Ng;
    }
    let T = normalize(in.world_tangent.xyz);
    let B = cross(Ng, T) * in.world_tangent.w;
    let tangent_normal = normalize(normal_sample * 2.0 - 1.0);
    let N = normalize(T * tangent_normal.x + B * tangent_normal.y + Ng * tangent_normal.z);

    let albedo = select(base.rgb, vec3f(1.0), debug.disable_albedo != 0u);
    let coverage = base.a;
    let roughness = max(mr.g * m.material.w, MIN_ROUGHNESS);
    let metallic = mr.b * m.material.z;
    let transmission = m.transmission.x * (1.0 - metallic);
    let ior = m.transmission.y;
    let f0_dielectric = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let f0 = mix(vec3f(f0_dielectric), albedo, metallic);
    let alpha = roughness * roughness;

    // inv_view is rigid, so v * R maps world directions to view space.
    let cam_pos = camera.inv_view[3].xyz;
    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let pos_ws = in.world_pos;
    let pos_vs = (pos_ws - cam_pos) * rot;
    let N_vs = normalize(N * rot);
    let view_dir = normalize(cam_pos - pos_ws);

    let diffuse_color = albedo * (1.0 - metallic) * (1.0 - transmission) * (1.0 - m.diffuse_transmission.a) * coverage;
    let back_lit = diffuse_transmission(m.diffuse_transmission, metallic) * (1.0 - transmission) * coverage;
    let surf_vs = standard_surface(N_vs, normalize(-pos_vs), diffuse_color, f0, alpha, back_lit);
    let surf_ws = standard_surface(N, view_dir, diffuse_color, f0, alpha, back_lit);

    let n_dot_v = max(dot(N, view_dir), 1e-4);
    let reflectance = select(env_brdf_approx(f0, roughness, n_dot_v), vec3f(0.0), debug.disable_specular != 0u);

    var color = emissive * coverage;
    if debug.disable_direct == 0u {
        shadow_noise_offset = select(0.0, 5.588238 * (camera.depth_params.z % 64.0), any(camera.jitter.xy != vec2f(0.0)));
        color += direct_lighting(surf_vs, surf_ws, pos_vs, pos_ws, in.pos.xy, -pos_vs.z, false, Ng, false, false, 0.0, LOBES_MODEL);
    }
    // Exposed, unlike `color`: screen-space hits are exposed.
    var reflected = vec3f(0.0);
    if debug.disable_indirect == 0u {
        color += diffuse_color * sample_probe_irradiance(pos_ws, N, N, view_dir);
        if any(back_lit > vec3f(0.0)) {
            color += back_lit * sample_probe_irradiance(pos_ws, -N, -N, view_dir);
        }
        if debug.disable_reflections == 0u && any(reflectance > vec3f(0.0)) {
            reflected = reflected_radiance(pos_ws, N, view_dir, roughness) * cp.exposure;
            let R = reflect(-view_dir, N);
            var hit = vec4f(0.0);
            if debug.disable_ssr == 0u && roughness < SSR_MAX_ROUGHNESS {
                hit = glass_ssr(pos_ws, R, in.pos.xy, roughness, GLASS_SSR_MAX_STEPS);
            }
            // Where SSR misses, the BVH is traced at any roughness: glass is often far from the
            // camera-centred probe, whose parallax correction then lands on whatever it saw that
            // way (the lamp-lit corridor in a pane high up in the atrium). The traced hit tells
            // whether the probe saw the reflected surface at all.
            if hit.a < TRACE_SKIP_CONFIDENCE {
                let traced = trace_mirror(pos_ws, traced_direction(view_dir, N, roughness), Ng, -pos_vs.z, roughness);
                reflected = select(reflected, traced.rgb, traced.a > 0.0);
            }
            reflected = mix(reflected, hit.rgb, hit.a);
        }
    }

    // Volume properties are mesh-local: scale them by the model's mean axis scale.
    let scale = (length(m.model[0].xyz) + length(m.model[1].xyz) + length(m.model[2].xyz)) / 3.0;
    let thickness = m.transmission.z * scale;
    var behind = vec3f(0.0);
    // Beer–Lambert through the volume. Kept out of `behind`, which holds the fog in front too.
    var absorbed = vec3f(1.0);
    if transmission > 0.0 {
        let uv = refracted_uv(m, in.pos, pos_ws, N, view_dir, thickness);
        // Rough transmission blurs the scene behind; roughness matters less as the IOR nears 1
        // (glTF sample viewer convention).
        let screen = vec2f(textureDimensions(t_behind));
        let lod = log2(max(screen.x, screen.y)) * mr.g * m.material.w * clamp(ior * 2.0 - 2.0, 0.0, 1.0);
        behind = textureSampleLevel(t_behind, s_linear, uv, lod).rgb;
        if m.transmission.w > 0.0 && thickness > 0.0 {
            absorbed = pow(m.attenuation.rgb, vec3f(thickness / m.transmission.w));
        }
    }
    let passed = albedo * absorbed * (1.0 - reflectance) * (transmission * coverage);
    var surface = color * cp.exposure + reflectance * reflected;
    // The scene behind (`behind` and the blend target) already holds the fog in front of this
    // surface; the light the surface itself sends, and the fog it hides, get it here.
    if camera.fog.x > 0.0 {
        let to_surface = pos_ws - camera.inv_view[3].xyz;
        let uv = in.pos.xy / vec2f(textureDimensions(t_behind));
        let fog = height_fog(t_fog_volume, s_linear, camera.fog, camera.fog_color.rgb, camera.inv_view[3].y, uv, normalize(to_surface), length(to_surface));
        surface = surface * fog.a + fog.rgb * cp.exposure * max(coverage - passed, vec3f(0.0));
    }
    return vec4f(surface + behind * passed, coverage);
}

// ---------------------------------------------------------------------------------------------
// Reflection probe capture (rendering::pass::reflection_probe). Opaque meshes are shaded from the
// probe center into one cube face; group 0 holds the instance buffer (binding 7, shared with the
// forward path) and the face below, groups 1–4 are the usual lighting bindings, group 5 the material.

// Mirrors rendering::pass::reflection_probe::CaptureView.
struct ProbeCapture {
    view_proj: mat4x4<f32>,
    center:    vec4<f32>,
    // The face's basis: the direction through NDC (x, y) is forward + x·right + y·up.
    forward:   vec4<f32>,
    right:     vec4<f32>,
    up:        vec4<f32>,
}

@group(0) @binding(11) var<uniform> probe_capture: ProbeCapture;
// The instance slot of each instance of the current draw (`InstanceList`).
@group(0) @binding(9) var<storage, read> probe_instance_ids: array<u32>;

// Distance stored for the sky, beyond any geometry.
const PROBE_SKY_DISTANCE: f32 = 1.0e4;
// The capture is unexposed Rgba16Float: anything brighter than this (a daylight sun) would become
// inf, and filtering an inf texel produces NaN.
const PROBE_MAX_RADIANCE: f32 = 6.0e4;

@vertex
fn vs_probe(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) tangent: vec4<f32>,
    @builtin(instance_index) instance: u32,
) -> ForwardVertex {
    let slot = probe_instance_ids[instance];
    let m = models[slot];
    let world = m.model * vec4f(position, 1.0);
    var out: ForwardVertex;
    out.pos = probe_capture.view_proj * world;
    out.world_pos = world.xyz / world.w;
    out.world_normal = normalize((m.normal * vec4f(normal, 0.0)).xyz);
    out.color = color;
    out.uv = uv;
    // Left unnormalized: meshes without tangents have zero ones, which fs_probe must detect.
    out.world_tangent = vec4f((m.model * vec4f(tangent.xyz, 0.0)).xyz, tangent_sign(tangent.w));
    out.instance = slot;
    return out;
}

// Depth prepass for alpha-tested meshes: the capture is then shaded with an `Equal` depth test, so
// every texel runs `fs_probe` once, however much geometry overlaps.
@fragment
fn fs_probe_depth(in: ForwardVertex) {
    let m = models[in.instance];
    if textureSample(m_albedo, m_sampler, in.uv).a * m.base_color.a < m.material.x {
        discard;
    }
}

@fragment
fn fs_probe(in: ForwardVertex, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let m = models[in.instance];
    let base = textureSample(m_albedo, m_sampler, in.uv) * m.base_color * vec4f(in.color, 1.0);
    return shade_probe(in, front_facing, m, base);
}

// rgb: unexposed radiance toward the probe center; a: distance to the center. Same material and
// lights as the deferred path; reflections inside the capture use DDGI irradiance, not the probe.
fn shade_probe(in: ForwardVertex, front_facing: bool, m: Model, base: vec4<f32>) -> vec4<f32> {
    let normal_sample = textureSample(m_normal, m_sampler, in.uv).rgb;
    let mr = textureSample(m_metallic_roughness, m_sampler, in.uv);
    let emissive = textureSample(m_emissive, m_sampler, in.uv).rgb * m.emissive.rgb;

    var Ng = normalize(in.world_normal);
    if !front_facing {
        Ng = -Ng;
    }
    // The capture target is float, so a NaN normal from a mesh without tangents would survive
    // (the G-buffer's unorm targets flush it); such meshes keep the geometric normal.
    var N = Ng;
    let tangent_len = length(in.world_tangent.xyz);
    if tangent_len > 1e-6 {
        let T = in.world_tangent.xyz / tangent_len;
        let B = cross(Ng, T) * in.world_tangent.w;
        let tangent_normal = normalize(normal_sample * 2.0 - 1.0);
        N = normalize(T * tangent_normal.x + B * tangent_normal.y + Ng * tangent_normal.z);
    }

    let albedo = select(base.rgb, vec3f(1.0), debug.disable_albedo != 0u);
    let roughness = max(mr.g * m.material.w, MIN_ROUGHNESS);
    let metallic = mr.b * m.material.z;
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let alpha = roughness * roughness;
    let diffuse_color = albedo * (1.0 - metallic) * (1.0 - m.diffuse_transmission.a);
    let transmission = diffuse_transmission(m.diffuse_transmission, metallic);

    // Lights are in the camera's view space; the viewer is the probe center.
    let cam_pos = camera.inv_view[3].xyz;
    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let pos_ws = in.world_pos;
    let pos_vs = (pos_ws - cam_pos) * rot;
    let center = probe_capture.center.xyz;
    let view_dir = normalize(center - pos_ws);
    let surf_vs = standard_surface(normalize(N * rot), normalize(view_dir * rot), diffuse_color, f0, alpha, transmission);
    let surf_ws = standard_surface(N, view_dir, diffuse_color, f0, alpha, transmission);

    probe_shading = true;
    var color = emissive;
    if debug.disable_direct == 0u {
        color += direct_lighting(surf_vs, surf_ws, pos_vs, pos_ws, in.pos.xy, -pos_vs.z, true, vec3f(0.0), false, false, 0.0, LOBES_MODEL);
    }
    if debug.disable_indirect == 0u {
        color += diffuse_color * sample_probe_irradiance(pos_ws, N, N, view_dir);
        if any(transmission > vec3f(0.0)) {
            color += transmission * sample_probe_irradiance(pos_ws, -N, -N, view_dir);
        }
        let n_dot_v = max(dot(N, view_dir), 1e-4);
        let R = normalize(mix(reflect(-view_dir, N), N, alpha));
        color += env_brdf_approx(f0, roughness, n_dot_v) * sample_probe_irradiance(pos_ws, N, R, view_dir);
    }
    return vec4f(min(color, vec3f(PROBE_MAX_RADIANCE)), length(pos_ws - center));
}

struct ProbeSkyVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

// A fullscreen triangle at the far plane (standard depth), so it only fills where no mesh was drawn.
@vertex
fn vs_probe_sky(@builtin(vertex_index) vi: u32) -> ProbeSkyVertex {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    let ndc = uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    return ProbeSkyVertex(vec4f(ndc, 1.0, 1.0), ndc);
}

@fragment
fn fs_probe_sky(in: ProbeSkyVertex) -> @location(0) vec4<f32> {
    probe_shading = true;
    let dir = normalize(probe_capture.forward.xyz + in.ndc.x * probe_capture.right.xyz + in.ndc.y * probe_capture.up.xyz);
    return vec4f(min(sky_color(dir), vec3f(PROBE_MAX_RADIANCE)), PROBE_SKY_DISTANCE);
}

// ---------------------------------------------------------------------------------------------
// Particles (rendering::pass::particles), simulated by `particle_sim.wgsl`: camera-facing discs,
// streaks or splashes drawn additively over the finished HDR image. Group 0 holds the G-buffer depth (binding 3, for
// soft fades), the particle slots (12), the emitters (13) and the draw list (14); groups 1–4 are the usual lighting
// bindings. Particles scatter light with a Henyey–Greenstein phase function.

const PARTICLE_FLAG_LIGHT_ONLY: u32 = 2u;
const PARTICLE_FLAG_UNLIT: u32 = 4u;
// Mirrors rendering::pass::particle_sim::RENDER_*.
const RENDER_DISC: u32 = 0u;
const RENDER_STREAK: u32 = 1u;
const RENDER_SPLASH: u32 = 2u;
// Particles smaller than this (radius, pixels) are drawn at this size with their energy scaled
// down to match, so sub-pixel dust doesn't flicker as it crosses pixel centers.
const MIN_PARTICLE_RADIUS_PX: f32 = 1.0;
// Distance (m) over which a particle fades out as it nears the surface behind it.
const PARTICLE_SOFT_DISTANCE: f32 = 0.05;
// Forward scattering of dust: brighter looking toward the light.
const PARTICLE_PHASE_G: f32 = 0.4;
// A settled particle stays visible until the surface in front of it is this much (m) nearer.
const PARTICLE_REST_TOLERANCE: f32 = 0.02;

@group(0) @binding(12) var<storage, read> particle_slots: array<Particle>;
@group(0) @binding(13) var<uniform> particle_params: ParticleParams;
// Slots of the live particles, one per instance (particle_sim.wgsl's draw list).
@group(0) @binding(14) var<storage, read> particle_draw_list: array<u32>;
// particle_sim.wgsl's ParticleState as words: [1] is the live particle count.
@group(0) @binding(30) var<storage, read> particle_state: array<u32>;
// Unexposed radiance of each draw-list entry, written by `cs_particle_light` and read by
// `vs_particle` (through a read-only binding).
@group(0) @binding(31) var<storage, read_write> particle_light_out: array<vec4<f32>>;
@group(0) @binding(32) var<storage, read> particle_light: array<vec4<f32>>;

struct ParticleVertex {
    @builtin(position) pos: vec4<f32>,
    // Position on the unit disc.
    @location(0) corner: vec2<f32>,
    @location(1) @interpolate(flat) radiance: vec3<f32>,
    // Opacity × lifetime fade × the energy kept by the minimum size.
    @location(2) @interpolate(flat) weight: f32,
    // View-space distance along −Z.
    @location(4) @interpolate(flat) depth: f32,
    // Settled on a surface: no soft fade, which would hide it.
    @location(5) @interpolate(flat) resting: u32,
    // RENDER_*, and for a streak the half length of its core in drawn radii (`corner.x` spans
    // ± that + 1), for a splash its age / life.
    @location(6) @interpolate(flat) kind: u32,
    @location(7) @interpolate(flat) shape: f32,
}

fn particle_emitter(slot: u32) -> u32 {
    // Emitters' ranges are laid out in order: the last one starting at or before it.
    var ei = 0u;
    var end = particle_params.counts.x;
    while ei + 1u < end {
        let mid = (ei + end) / 2u;
        if particle_params.emitters[mid].slots.x <= slot { ei = mid; } else { end = mid; }
    }
    return ei;
}

// Drawn radius in pixels, at least MIN_PARTICLE_RADIUS_PX.
fn particle_radius_px(p: Particle, clip_w: f32) -> vec2<f32> {
    let screen = particle_params.screen;
    let radius_px = 0.5 * p.size * screen.z * 0.5 * screen.y / clip_w;
    return vec2f(radius_px, max(radius_px, MIN_PARTICLE_RADIUS_PX));
}

// Henyey–Greenstein, normalized so an isotropic scatterer gives 1.
fn particle_phase(cos_theta: f32) -> f32 {
    let g = PARTICLE_PHASE_G;
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    return (1.0 - g * g) / (denom * sqrt(denom));
}

// Visibility of sky light `L` (world, toward the light) at a point, from the camera's cascades.
fn particle_sky_shadow(pos_vs: vec3<f32>, depth_vs: f32) -> vec3<f32> {
    if debug.disable_shadows != 0u { return vec3f(1.0); }
    let cascade = select_cascade(pos_vs, depth_vs);
    let clip = sp.view_to_shadow[cascade] * vec4f(pos_vs, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = ndc.xy * vec2f(0.5, -0.5) + 0.5;
    let ref_depth = ndc.z - cascade_texel(sp.view_to_shadow[cascade], sp.inv_shadow_map_size).y;
    if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || ref_depth < 0.0 || ref_depth > 1.0 {
        return vec3f(1.0);
    }
    return sky_shadow_pcf(uv, cascade, ref_depth) * glass_tint(t_glass_tint, uv, cascade, ref_depth);
}

// The cheapest `light_shadow`: one bilinear comparison (plus glass tint) at the mip a screen pixel
// spans there, offset toward the light (`L`, world), or four with `filtered`. One for particles,
// too small and blurred for penumbrae (the full filter at every light cost Osaka's rain ~20 ms),
// and the reflection probe capture; four for the deferred pass's lights outside the shadow mask.
fn light_shadow_tap(slot: u32, pos: vec3<f32>, L: vec3<f32>, filtered: bool) -> vec3<f32> {
    if debug.disable_shadows != 0u || slot == SHADOW_SLOT_NONE { return vec3f(1.0); }
    let shape = local_shadow.faces[slot * 6u].shape;
    let d = pos - local_shadow.faces[slot * 6u].light.xyz;
    var face = 0u;
    if shape.x > 1.5 {
        let a = abs(d);
        if a.x >= a.y && a.x >= a.z {
            face = select(1u, 0u, d.x > 0.0);
        } else if a.y >= a.z {
            face = select(3u, 2u, d.y > 0.0);
        } else {
            face = select(5u, 4u, d.z > 0.0);
        }
    }
    let face_index = slot * 6u + face;
    let f = local_shadow.faces[face_index];
    if shape.x == 0.0 || f.info.x == 0u { return vec3f(1.0); }
    let eye = camera.inv_view[3].xyz;
    let footprint = max(dot(pos - eye, -camera.inv_view[2].xyz), 0.0) * local_shadow.lod.x;
    let texel0 = 2.0 * length(d) * shape.y / VSM_SIZE;
    let mip = u32(clamp(floor(log2(max(footprint / texel0, 1.0))), 0.0, f32(VSM_MIPS - 1u)));
    let clip = f.view_proj * vec4f(pos + L * (1.5 * texel0 * f32(1u << mip)), 1.0);
    let ndc = clip.xyz / clip.w;
    let at = vsm_lookup(face_index, ndc.xy * vec2f(0.5, -0.5) + 0.5, mip);
    if at.w == 0.0 || (shape.x < 1.5 && (clip.w <= 0.0 || any(abs(ndc.xy) > vec2f(1.0)))) {
        return vec3f(1.0);
    }
    var opaque = 0.0;
    if filtered {
        // Four comparisons half a texel around the lookup, kept inside its physical page: a
        // 3×3-texel tent. Looking up each tap's page instead (or a 12-tap PCF) cost several times
        // as much across the whole pass, through the shader's register count.
        let atlas = f32(textureDimensions(t_local_shadow).x);
        let px = at.xy * atlas;
        let lo = floor(px / VSM_PAGE) * VSM_PAGE + 0.5;
        let hi = lo + VSM_PAGE - 1.0;
        opaque = 0.25 * (
            textureSampleCompareLevel(t_local_shadow, s_shadow, clamp(px + vec2f(-0.5, -0.5), lo, hi) / atlas, ndc.z)
            + textureSampleCompareLevel(t_local_shadow, s_shadow, clamp(px + vec2f(0.5, -0.5), lo, hi) / atlas, ndc.z)
            + textureSampleCompareLevel(t_local_shadow, s_shadow, clamp(px + vec2f(-0.5, 0.5), lo, hi) / atlas, ndc.z)
            + textureSampleCompareLevel(t_local_shadow, s_shadow, clamp(px + vec2f(0.5, 0.5), lo, hi) / atlas, ndc.z));
    } else {
        opaque = textureSampleCompareLevel(t_local_shadow, s_shadow, at.xy, ndc.z);
    }
    if opaque <= 0.0 { return vec3f(0.0); }
    return opaque * local_glass_tint(at.xy, clip.w - texel0 * f32(1u << u32(at.z)));
}

// The share of light that crosses the height fog over `dist` m from `pos_ws` along `L` (world,
// unit): the fog's shadow on itself and on what floats in it.
fn fog_shadow(pos_ws: vec3<f32>, L: vec3<f32>, dist: f32) -> f32 {
    if camera.fog.x <= 0.0 { return 1.0; }
    return exp(-height_fog_depth(camera.fog, pos_ws.y, L, dist));
}

// cos 10°. Mirrored by `rendering::pass::far_beams`.
const BEAM_COS: f32 = 0.98481;

// Whether `fs_far_beams` draws a spot's whole shaft: the froxels near its lamp are wider than a
// narrow cone, and showed it as a row of blobs.
fn is_beam(outer_cos: f32) -> bool {
    return outer_cos > BEAM_COS && debug.far_fog_steps > 0u;
}

// Illuminance from every light at a particle, each weighted by the phase function toward the
// camera (`view_dir`, world). Same lights and falloffs as `direct_lighting`; shadows from
// `light_shadow_tap` and the fog on the way (`fog_shadow`). `skip_beams` leaves out the spots
// `fs_far_beams` draws whole.
fn particle_direct(pos_vs: vec3<f32>, pos_ws: vec3<f32>, view_dir: vec3<f32>, pixel: vec2<f32>, skip_beams: bool) -> vec3<f32> {
    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let V_vs = normalize(view_dir * rot);
    let depth_vs = -pos_vs.z;
    var color = vec3f(0.0);

    let cluster_idx = cluster_index(pixel, depth_vs);
    let first_index = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
    let point_count = light_grid[cluster_idx * 4u];
    let spot_count = light_grid[cluster_idx * 4u + 1u];
    for (var i = 0u; i < point_count; i++) {
        let light = point_lights[light_indices[first_index + i]];
        let to_light = light.position_vs - pos_vs;
        let dist = length(to_light);
        if dist >= light.radius { continue; }
        let L = to_light / dist;
        let vis = light_shadow_tap(light.shadow_slot, pos_ws, rot * L, false) * fog_shadow(pos_ws, rot * L, dist);
        let falloff = range_attenuation(max(dist, light.source_radius), light.radius);
        color += light.color * vis * (light.intensity * falloff * particle_phase(dot(-L, V_vs)));
    }

    for (var i = 0u; i < spot_count; i++) {
        let light = spot_lights[light_indices[first_index + point_count + i]];
        if skip_beams && is_beam(light.outer_cos) { continue; }
        let to_light = light.position_vs - pos_vs;
        let dist = length(to_light);
        if dist >= light.radius { continue; }
        let L = to_light / dist;
        let cd = dot(-L, normalize(light.direction_vs));
        let t = clamp((cd - light.outer_cos) / max(light.inner_cos - light.outer_cos, 1e-4), 0.0, 1.0);
        if t <= 0.0 { continue; }
        let vis = light_shadow_tap(light.shadow_slot, pos_ws, rot * L, false) * fog_shadow(pos_ws, rot * L, dist);
        let falloff = range_attenuation(max(dist, light.source_radius), light.radius);
        color += light.color * vis * (light.intensity * t * t * falloff * particle_phase(dot(-L, V_vs)));
    }

    for (var i = 0u; i < light_grid[cluster_idx * 4u + 2u]; i++) {
        let light = area_lights[light_indices[first_index + point_count + spot_count + i]];
        let half_r = length(light.right_vs);
        let half_u = length(light.up_vs);
        if half_r <= 0.0 || half_u <= 0.0 { continue; }
        let r_dir = light.right_vs / half_r;
        let u_dir = light.up_vs / half_u;
        let rel = pos_vs - light.position_vs;
        let closest = light.position_vs
            + r_dir * clamp(dot(rel, r_dir), -half_r, half_r)
            + u_dir * clamp(dot(rel, u_dir), -half_u, half_u);
        let to_light = closest - pos_vs;
        let dist2 = max(dot(to_light, to_light), 1e-4);
        if dist2 >= light.range * light.range { continue; }
        let L = to_light * inverseSqrt(dist2);
        let area = 4.0 * half_r * half_u;
        let facing = area_facing(light, -L, normalize(cross(r_dir, u_dir)));
        if facing <= 0.0 { continue; }
        let vis = light_shadow_tap(light.shadow_slot, pos_ws, rot * L, false) * fog_shadow(pos_ws, rot * L, sqrt(dist2));
        color += light.color * vis * (light.intensity * facing * area / (dist2 + area)
            * area_range_fade(dist2, light.range) * particle_phase(dot(-L, V_vs)));
    }

    for (var i = 0u; i < cp.num_sky_lights; i++) {
        let sky = sky_lights[i];
        let L = normalize((camera.inv_view * vec4f(-sky.direction_vs, 0.0)).xyz);
        if L.y < 0.0 { continue; }
        // The whole layer above: 10 km stands in for infinity.
        let vis = particle_sky_shadow(pos_vs, depth_vs) * fog_shadow(pos_ws, L, 1e4) * select(1.0, cloud_transmittance(pos_ws), i == 0u);
        color += sky.color * vis * (sky.intensity * particle_phase(dot(-L, view_dir)));
    }

    return color;
}

// Lights each live particle once, at its centre, for `vs_particle` (one thread per draw-list entry).
// Particles off screen get nothing: they draw nothing either.
@compute @workgroup_size(64)
fn cs_particle_light(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= particle_state[1] { return; }
    let p = particle_slots[particle_draw_list[i]];
    let e = particle_params.emitters[particle_emitter(particle_draw_list[i])];

    let clip = camera.view_proj * vec4f(p.pos, 1.0);
    let screen = particle_params.screen.xy;
    let reach = 1.0 + 2.0 * particle_radius_px(p, clip.w).y / screen;
    if clip.w <= camera.depth_params.x || any(abs(clip.xy) > reach * clip.w) {
        particle_light_out[i] = vec4f(0.0);
        return;
    }
    let uv = saturate(clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5);
    let pixel = min(uv * screen, screen - 1.0);

    let cam_pos = camera.inv_view[3].xyz;
    // Additive over a scene already fogged: the particle's own light only loses what the fog in
    // front of it absorbs.
    var through = 1.0;
    if camera.fog.x > 0.0 {
        let to_particle = p.pos - cam_pos;
        through = height_fog(t_fog_volume, probe_sampler, camera.fog, camera.fog_color.rgb, cam_pos.y, uv, normalize(to_particle), length(to_particle)).a;
    }
    if (e.info.y & PARTICLE_FLAG_UNLIT) != 0u {
        particle_light_out[i] = vec4f(e.color.rgb * through, 0.0);
        return;
    }

    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let pos_vs = (p.pos - cam_pos) * rot;
    let view_dir = normalize(cam_pos - p.pos);
    var light = vec3f(0.0);
    if debug.disable_direct == 0u {
        light += particle_direct(pos_vs, p.pos, view_dir, pixel, false) / PI;
    }
    if debug.disable_indirect == 0u && (e.info.y & PARTICLE_FLAG_LIGHT_ONLY) == 0u {
        // DDGI is irradiance per hemisphere: a mote sees both, toward and away from the camera.
        light += 0.5 * (sample_probe_irradiance(p.pos, view_dir, view_dir, view_dir)
            + sample_probe_irradiance(p.pos, -view_dir, -view_dir, view_dir));
    }
    particle_light_out[i] = vec4f(e.color.rgb * light * through, 0.0);
}

// ---------------------------------------------------------------------------------------------
// Volumetric fog (rendering::pass::fog_volume): a froxel volume of the height fog, lit like
// particles. Group 0 holds the bindings below; `cs_fog_inject` also takes groups 1–4.

// Mirrors rendering::pass::fog_volume::FogParams.
struct FogParams {
    jitter: f32,
    history: f32,
    _pad: vec2<f32>,
}

// Last frame's froxels (rgb in-scattered radiance per metre, a extinction per metre) and this
// frame's, which `cs_fog_integrate` then reads (binding 43).
@group(0) @binding(40) var fog_history: texture_3d<f32>;
@group(0) @binding(41) var fog_scatter_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(42) var<uniform> fog_params: FogParams;
@group(0) @binding(43) var fog_scatter: texture_3d<f32>;
// Per slice: rgb the light scattered toward the camera up to its far end, a the transmittance.
@group(0) @binding(44) var fog_integrated_out: texture_storage_3d<rgba16float, write>;

// The camera ray (world, unit) through `uv` on screen.
fn fog_ray(uv: vec2<f32>) -> vec3<f32> {
    let far = camera.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1e-7, 1.0);
    return normalize(far.xyz / far.w - camera.inv_view[3].xyz);
}

@compute @workgroup_size(4, 4, 4)
fn cs_fog_inject(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(fog_scatter_out);
    if any(id >= size) { return; }
    let slices = f32(size.z);
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size.xy);
    let cam = camera.inv_view[3].xyz;
    let dir = fog_ray(uv);
    let jitter = fract(fog_params.jitter + interleaved_gradient_noise(vec2f(id.xy) + vec2f(f32(id.z) * 5.588238)));
    let f = (f32(id.z) + jitter) / slices;
    let pos_ws = cam + dir * (FOG_VOLUME_DISTANCE * f * f);
    let fog = camera.fog;
    let density = fog.x * exp(-fog.y * (pos_ws.y - fog.z));

    var light = camera.fog_color.rgb;
    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let screen = vec2f(cp.screen_w, cp.screen_h);
    if debug.disable_direct == 0u {
        // `particle_phase` leaves out Henyey–Greenstein's 1 / 4π.
        light += particle_direct((pos_ws - cam) * rot, pos_ws, -dir, min(uv * screen, screen - 1.0), true) / (4.0 * PI);
    }
    if debug.disable_indirect == 0u {
        // The mean radiance around the point, from the probes' irradiance toward and away from the camera.
        light += (sample_probe_irradiance(pos_ws, -dir, -dir, -dir) + sample_probe_irradiance(pos_ws, dir, dir, -dir)) / (2.0 * PI);
    }
    var value = vec4f(density * light, density);

    // Last frame's froxel at this one's centre: its distance from the old camera taken from the old
    // view depth, with this projection's ratio of distance to depth there.
    let f_centre = (f32(id.z) + 0.5) / slices;
    let prev = camera.prev_view_proj * vec4f(cam + dir * (FOG_VOLUME_DISTANCE * f_centre * f_centre), 1.0);
    // Lightning outruns the history.
    if fog_params.history > 0.0 && prev.w > 0.0 && camera.origin.w == 0.0 {
        let prev_uv = prev.xy / prev.w * vec2f(0.5, -0.5) + 0.5;
        let prev_dist = prev.w / dot(fog_ray(prev_uv), -camera.inv_view[2].xyz);
        let prev_z = sqrt(prev_dist / FOG_VOLUME_DISTANCE);
        if all(prev_uv >= vec2f(0.0)) && all(prev_uv <= vec2f(1.0)) && prev_z <= 1.0 {
            let history = textureSampleLevel(fog_history, probe_sampler, vec3f(prev_uv, prev_z), 0.0);
            value = mix(value, history, fog_params.history);
        }
    }
    textureStore(fog_scatter_out, id, value);
}

// Where the ray `d` (unit) from the origin is inside the cone of half-angle cosine `c` about `axis`
// (unit) from `apex`, up to `range` from it: (enter, leave), leave <= enter for never.
fn cone_span(d: vec3<f32>, apex: vec3<f32>, axis: vec3<f32>, c: f32, range: f32) -> vec2<f32> {
    let closest = dot(apex, d);
    let half2 = range * range - (dot(apex, apex) - closest * closest);
    if half2 <= 0.0 { return vec2f(0.0); }
    var span = closest + vec2f(-1.0, 1.0) * sqrt(half2);
    // (axis · (p − apex))² = c² |p − apex|² along the ray: A t² + 2 B t + C.
    let along = dot(d, axis);
    let start = -dot(apex, axis);
    let A = along * along - c * c;
    let B = along * start + c * c * closest;
    let C = start * start - c * c * dot(apex, apex);
    let disc = B * B - A * C;
    if abs(A) < 1e-7 || disc <= 0.0 { return select(vec2f(0.0), span, A > 0.0 && start + along * closest > 0.0); }
    let root = sqrt(disc) / abs(A);
    let near = -B / A - root;
    let far = -B / A + root;
    if A < 0.0 {
        // Across the cone, or across the one mirrored behind the light.
        if start - along * B / A <= 0.0 { return vec2f(0.0); }
        span = vec2f(max(span.x, near), min(span.y, far));
    } else if along > 0.0 {
        span.x = max(span.x, far);
    } else {
        span.y = min(span.y, near);
    }
    return span;
}

// The light every spot scatters toward the camera (radiance) in the height fog past the froxel
// volume, or all along its cone for a narrow one (`is_beam`): `particle_direct`'s terms integrated over the stretch of the view ray inside its cone.
// Samples are spaced by equal angles at the light (Kulla & Fajardo 2012), which cancels its 1 / d².
// shortcut: spots only; far lamps have `distant_lights`' discs but no halo in the fog.
@fragment
fn fs_far_beams(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.pos.xy / vec2f(cp.screen_w, cp.screen_h);
    let cam = camera.inv_view[3].xyz;
    let dir = fog_ray(uv);
    let depth = textureLoad(t_depth, vec2<i32>(in.pos.xy), 0);
    var surface = 1e6;
    if depth > 0.0 {
        let p = camera.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
        surface = length(p.xyz / p.w - cam);
    }
    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let dir_vs = dir * rot;
    let steps = f32(debug.far_fog_steps);
    let noise = fract(interleaved_gradient_noise(in.pos.xy) + camera.depth_params.z * 0.618034);
    var color = vec3f(0.0);
    for (var i = 0u; i < light_counts.num_spot; i++) {
        let light = spot_lights[i];
        let start = select(FOG_VOLUME_DISTANCE, 0.0, is_beam(light.outer_cos));
        if surface <= start { continue; }
        let axis = normalize(light.direction_vs);
        var span = cone_span(dir_vs, light.position_vs, axis, light.outer_cos, light.radius);
        span = vec2f(max(span.x, start), min(span.y, surface));
        if span.y <= span.x { continue; }
        let closest = dot(light.position_vs, dir_vs);
        let away = max(length(light.position_vs - dir_vs * closest), max(light.source_radius, 0.05));
        let angles = atan((span - closest) / away);
        for (var s = 0.0; s < steps; s += 1.0) {
            let t = closest + away * tan(mix(angles.x, angles.y, (s + noise) / steps));
            let to_light = light.position_vs - dir_vs * t;
            let dist = length(to_light);
            let L = to_light / dist;
            let cone = saturate((dot(-L, axis) - light.outer_cos) / max(light.inner_cos - light.outer_cos, 1e-4));
            if cone <= 0.0 || dist >= light.radius { continue; }
            let pos = cam + dir * t;
            let density = camera.fog.x * exp(-camera.fog.y * (pos.y - camera.fog.z));
            let vis = light_shadow_tap(light.shadow_slot, pos, rot * L, false)
                * (fog_shadow(pos, rot * L, dist) * exp(-height_fog_depth(camera.fog, cam.y, dir, t)));
            // Metres of ray this sample stands for.
            let length = (away * away + (t - closest) * (t - closest)) / away * (angles.y - angles.x) / steps;
            color += light.color * vis * (light.intensity * cone * cone * range_attenuation(max(dist, light.source_radius), light.radius)
                * particle_phase(dot(L, dir_vs)) * density * length / (4.0 * PI));
        }
    }
    return vec4f(color, 1.0);
}

// Accumulates each screen cell's froxels front to back (slice i spans the squared spacing of
// `volume_coord`), integrating each slice's in-scattering against its extinction.
@compute @workgroup_size(8, 8, 1)
fn cs_fog_integrate(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(fog_integrated_out);
    if any(id.xy >= size.xy) { return; }
    var radiance = vec3f(0.0);
    var transmittance = 1.0;
    var start = 0.0;
    for (var s = 0u; s < size.z; s++) {
        let f = (f32(s) + 1.0) / f32(size.z);
        let end = FOG_VOLUME_DISTANCE * f * f;
        let froxel = textureLoad(fog_scatter, vec3u(id.xy, s), 0);
        let span = end - start;
        let kept = exp(-froxel.a * span);
        radiance += transmittance * froxel.rgb * select(span, (1.0 - kept) / froxel.a, froxel.a > 1e-6);
        transmittance *= kept;
        start = end;
        textureStore(fog_integrated_out, vec3u(id.xy, s), vec4f(radiance, transmittance));
    }
}

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) instance: u32) -> ParticleVertex {
    var out: ParticleVertex;
    // Outside the clip volume: particles behind the camera draw nothing.
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    let slot = particle_draw_list[instance];
    let p = particle_slots[slot];
    let e = particle_params.emitters[particle_emitter(slot)];

    let clip = camera.view_proj * vec4f(p.pos, 1.0);
    if clip.w <= camera.depth_params.x { return out; }

    let screen = particle_params.screen;
    let radii = particle_radius_px(p, clip.w);
    let radius_px = radii.x;
    let drawn_px = radii.y;
    let t = p.age / p.life;
    let fade = smoothstep(0.0, 0.1, t) * (1.0 - smoothstep(0.85, 1.0, t));

    var corners = array<vec2<f32>, 6>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
        vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
    );
    let corner = corners[vi];
    out.pos = clip + vec4f(corner * (2.0 * drawn_px / screen.xy) * clip.w, 0.0, 0.0);
    out.corner = corner;
    out.radiance = particle_light[instance].rgb;
    out.weight = e.color.a * fade * (radius_px / drawn_px) * (radius_px / drawn_px);
    out.depth = clip.w;
    out.resting = p.flags & PARTICLE_RESTING;
    out.kind = select(e.info.w, RENDER_SPLASH, (p.flags & PARTICLE_SPLASH) != 0u);
    out.shape = t;

    // A streak: the disc swept back along the motion (turbulence left out) over `stretch` seconds,
    // as a capsule in screen space at the head's depth, its energy spread over the longer shape.
    if out.kind == RENDER_STREAK {
        out.shape = 0.0;
        let motion = e.velocity.xyz * (0.6 + 0.8 * p.rand) * e.step.z;
        let tail = camera.view_proj * vec4f(p.pos - motion, 1.0);
        if out.resting != 0u || tail.w <= camera.depth_params.x { return out; }
        let half_screen = 0.5 * screen.xy;
        let head_px = clip.xy / clip.w * half_screen;
        let tail_px = tail.xy / tail.w * half_screen;
        let length_px = distance(head_px, tail_px);
        if length_px < 0.5 { return out; }
        let axis = (head_px - tail_px) / length_px;
        let half_core = 0.5 * length_px / drawn_px;
        let px = 0.5 * (head_px + tail_px) + (axis * corner.x * (half_core + 1.0) + vec2f(-axis.y, axis.x) * corner.y) * drawn_px;
        out.pos = vec4f(px / half_screen * clip.w, clip.z, clip.w);
        out.corner = vec2f(corner.x * (half_core + 1.0), corner.y);
        out.shape = half_core;
        // The capsule's integral of the disc profile: π for the caps, 6.4 per unit of core length.
        out.weight *= PI / (PI + 6.4 * half_core);
    }
    return out;
}

// A streak or splash is gone from a pixel by the next frame, so `taa` averaging it into its history
// would all but erase it: `taa` takes this many times its coverage of the pixel from this frame.
const PARTICLE_REACTIVE: f32 = 8.0;

// Additive: rgb is added to the scene; alpha lowers the scene's from 1 by the share `taa` should
// take from this frame.
@fragment
fn fs_particle(in: ParticleVertex) -> @location(0) vec4<f32> {
    var shape: f32;
    if in.kind == RENDER_SPLASH {
        // A crown: a ring of radius 0.3 → 1 over the life, squashed to an ellipse twice as wide as
        // tall, cut off below the surface, normalized to integrate to π like the disc.
        let rho = 0.3 + 0.7 * in.shape;
        let ring = (length(vec2f(in.corner.x, in.corner.y * 1.6)) - rho) / 0.12;
        shape = exp(-ring * ring) * smoothstep(-0.2, 0.0, in.corner.y) * 6.84 / rho;
    } else {
        // A soft disc (or, for a streak, a capsule around its core) whose profile integrates to the
        // disc's area: 3 (1 − r²)² over the unit disc gives π.
        let q = vec2f(max(abs(in.corner.x) - in.shape * f32(in.kind == RENDER_STREAK), 0.0), in.corner.y);
        let r2 = dot(q, q);
        if r2 >= 1.0 { discard; }
        shape = 3.0 * (1.0 - r2) * (1.0 - r2);
    }

    let d = textureLoad(t_depth, vec2<i32>(in.pos.xy), 0);
    let n = camera.depth_params.x;
    let f = camera.depth_params.y;
    let scene = select(n * f / (d * (f - n) + n), 1e30, d <= 0.0);
    var soft = saturate((scene - in.depth) / PARTICLE_SOFT_DISTANCE);
    if in.resting != 0u {
        soft = select(0.0, 1.0, scene - in.depth > -PARTICLE_REST_TOLERANCE);
    }
    if soft <= 0.0 { discard; }
    let coverage = in.weight * shape * soft;
    let reactive = select(saturate(coverage * PARTICLE_REACTIVE), 0.0, in.kind == RENDER_DISC);
    return vec4f(in.radiance * (cp.exposure * coverage), reactive);
}

// ---------------------------------------------------------------------------------------------
// Ray-traced reflections (rendering::pass::reflection_trace), between `ssr` and `ssr_temporal`.
// `fs_reflection_trace` traces the reflection ray of one glossy pixel per 2×2 block that SSR
// didn't hit, `fs_reflection_trace_rough` one rough pixel per 4×4, through the GI's BVH (software
// traversal, as `probe_trace.wgsl`), so a reflection doesn't depend on what is on screen or on
// what the camera-centred probe saw. The hit is shaded from the best source that saw it: this
// frame's `lit` if it is on screen there, else the reflection probe if the probe's capture
// reached it, else the BVH triangle's averaged material (`trace_shade_triangle`). Group 0:
// G-buffer normal (1), depth (3), `lit` (20), `specular_weight` (21), the BVH (22–24) and `ssr`'s
// colour (25). `fs_reflection_resolve` upsamples the traces to full resolution and fills in what
// SSR missed, writing SSR's own outputs (premultiplied colour + confidence, ray length) for
// `ssr_temporal` to accumulate and `composite` to blur like any SSR hit; its group 0 is the normal
// (1), depth (3), `specular_weight` (21), `ssr`'s colour (25), the glossy and rough traces (27,
// 29) and `ssr`'s ray length (28).

@group(0) @binding(22) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(23) var<storage, read> bvh_tris:  array<BvhTriangle>;
@group(0) @binding(24) var<uniform>       bvh_info:  BvhInfo;
@group(0) @binding(25) var t_ssr:            texture_2d<f32>;
@group(0) @binding(26) var<storage, read> bvh_instances: array<BvhInstance>;
@group(0) @binding(27) var t_traced:         texture_2d<f32>;
@group(0) @binding(28) var t_ssr_ray_length: texture_2d<f32>;
@group(0) @binding(29) var t_traced_rough:   texture_2d<f32>;

const TRACE_MAX_DISTANCE: f32 = 100.0;
// SSR already resolved pixels above this confidence.
const TRACE_SKIP_CONFIDENCE: f32 = 0.99;
// A probe texel stands for the hit when its captured distance is within this much of the hit's
// (plus a fraction of the distance), i.e. the probe saw the same surface.
const TRACE_PROBE_TOLERANCE: f32 = 0.05;
const TRACE_PROBE_TOLERANCE_FRACTION: f32 = 0.1;
// A screen pixel stands for the hit when its depth is within this fraction of the hit's.
const TRACE_SCREEN_TOLERANCE: f32 = 0.02;

struct BvhHit {
    dist:     f32,
    tri:      u32,
    instance: u32,
}

// Entry distance of the ray into `node`'s box, or a negative value if it misses it within t_max.
fn trace_box(node: BvhNode, ro: vec3<f32>, inv_rd: vec3<f32>, t_max: f32) -> f32 {
    let t1 = (node.aabb_min - ro) * inv_rd;
    let t2 = (node.aabb_max - ro) * inv_rd;
    let t_near = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
    let t_far = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
    return select(-1.0, max(t_near, 0.0), t_near <= t_far && t_far >= 0.0 && t_near <= t_max);
}

// Closest hit along `rd_ws` from `ro_ws` within `max_dist` (dist < 0: none). Children are visited
// near first, and boxes entered past the closest hit so far are skipped. The TLAS is walked in
// world space; at a leaf the ray moves into that instance's space for its BLAS (a ray parameter is
// the same distance in both) and back once the stack drops to where the BLAS began. Cut-out
// triangles count as solid when at least half their area is: a random pass-through would be noise
// without the probes' temporal blend.
fn trace_bvh(ro_ws: vec3<f32>, rd_ws: vec3<f32>, max_dist: f32) -> BvhHit {
    var best = BvhHit(-1.0, 0u, 0u);
    var t_max = max_dist;
    var ro = ro_ws;
    var rd = rd_ws;
    var inv_rd = 1.0 / rd;
    // Node index and the entry distance it was pushed with. At most one per level above the
    // current node in each tree: rendering::bvh::MAX_TLAS_DEPTH (16) + MAX_BVH_DEPTH (32) − 2.
    var stack: array<vec2<u32>, 48>;
    var sp = 0;
    // Stack entries from here up are BLAS nodes; -1 while in the TLAS.
    var blas_base = -1;
    var instance = 0u;
    var node_index = 0u;
    if trace_box(bvh_nodes[0], ro, inv_rd, t_max) < 0.0 {
        return best;
    }
    loop {
        let node = bvh_nodes[node_index];
        if (node.right_or_prim_count & 0x80000000u) == 0u {
            let left = node.left_or_first_prim;
            let right = node.right_or_prim_count;
            let t_left = trace_box(bvh_nodes[left], ro, inv_rd, t_max);
            let t_right = trace_box(bvh_nodes[right], ro, inv_rd, t_max);
            if t_left >= 0.0 && t_right >= 0.0 {
                let left_first = t_left <= t_right;
                node_index = select(right, left, left_first);
                if sp < 48 {
                    stack[sp] = vec2<u32>(select(left, right, left_first), bitcast<u32>(max(t_left, t_right)));
                    sp += 1;
                }
                continue;
            }
            if t_left >= 0.0 || t_right >= 0.0 {
                node_index = select(right, left, t_left >= 0.0);
                continue;
            }
        } else if blas_base < 0 {
            // TLAS leaf: one instance, whose box (its BLAS root's) the ray already entered.
            instance = node.left_or_first_prim;
            let inst = bvh_instances[instance];
            ro = instance_point(inst, ro_ws);
            rd = instance_dir(inst, rd_ws);
            inv_rd = 1.0 / rd;
            blas_base = sp;
            node_index = inst.blas_root;
            continue;
        } else {
            let first = node.left_or_first_prim;
            let count = node.right_or_prim_count & 0x7FFFFFFFu;
            for (var i = 0u; i < count; i++) {
                let tri = bvh_tris[first + i];
                if unpack4x8unorm(tri.roughness_coverage).y < 0.5 {
                    continue;
                }
                // Möller–Trumbore.
                let e1 = tri.v1 - tri.v0;
                let e2 = tri.v2 - tri.v0;
                let h = cross(rd, e2);
                let a = dot(e1, h);
                if abs(a) < 1e-7 {
                    continue;
                }
                let f = 1.0 / a;
                let s = ro - tri.v0;
                let u = f * dot(s, h);
                let q = cross(s, e1);
                let v = f * dot(rd, q);
                let t = f * dot(e2, q);
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 1e-4 && t < t_max {
                    t_max = t;
                    best = BvhHit(t, first + i, instance);
                }
            }
        }
        // Next pushed node the ray still reaches before the closest hit.
        var found = false;
        while sp > 0 {
            if sp == blas_base {
                ro = ro_ws;
                rd = rd_ws;
                inv_rd = 1.0 / rd;
                blas_base = -1;
            }
            sp -= 1;
            if bitcast<f32>(stack[sp].y) <= t_max {
                node_index = stack[sp].x;
                found = true;
                break;
            }
        }
        if !found {
            break;
        }
    }
    return best;
}

// rendering::bvh::pack_emissive (the area-light flag doesn't matter here: reflections show the emitter).
fn unpack_bvh_emissive(e: u32) -> vec3<f32> {
    return vec3f(f32(e & 0xffu), f32((e >> 8u) & 0xffu), f32((e >> 16u) & 0xffu)) / 255.0
        * exp2(f32((e >> 24u) & 0x7fu) - 64.0);
}

// Unexposed radiance this frame's `lit` shows at `pos_ws`, or a negative value if it isn't on
// screen there (off screen, hidden, or a surface facing away from the ray).
fn trace_screen_radiance(pos_ws: vec3<f32>, R: vec3<f32>) -> vec3<f32> {
    let clip = camera.view_proj * vec4f(pos_ws, 1.0);
    if clip.w <= 0.0 {
        return vec3f(-1.0);
    }
    let dims = vec2f(cp.screen_w, cp.screen_h);
    let px = vec2<i32>(clip_to_pixel(clip, dims));
    if any(px < vec2<i32>(0)) || any(px >= vec2<i32>(dims)) {
        return vec3f(-1.0);
    }
    let d = textureLoad(t_depth, px, 0);
    if d == 0.0 || abs(linear_depth(d) - clip.w) > TRACE_SCREEN_TOLERANCE * clip.w {
        return vec3f(-1.0);
    }
    let n = textureLoad(t_normal, px, 0).rgb * 2.0 - 1.0;
    if dot(n, R) > 0.0 {
        return vec3f(-1.0);
    }
    return textureLoad(t_scene_lit, px, 0).rgb / cp.exposure;
}

// The probe's radiance toward its center from `pos_ws` (rgb, prefiltered at `lod`), with a = 1
// if its capture reached that point rather than something in front of or behind it.
fn trace_probe_radiance(cube: texture_cube<f32>, center: vec3<f32>, pos_ws: vec3<f32>, lod: f32) -> vec4<f32> {
    let v = pos_ws - center;
    let d = length(v);
    let dir = v / max(d, 1e-4);
    let reached = abs(textureSampleLevel(cube, s_reflection, dir, 0.0).a - d)
        < TRACE_PROBE_TOLERANCE + TRACE_PROBE_TOLERANCE_FRACTION * d;
    return vec4f(textureSampleLevel(cube, s_reflection, dir, lod).rgb, f32(reached));
}

// Unexposed radiance leaving the triangle `hit` landed on at `pos_ws` along -R, from its averaged
// material: emission plus DDGI irradiance. No direct light: shadowed light lookups at every such
// hit cost several times the trace, and these are surfaces neither the camera nor the probe sees.
fn trace_shade_triangle(hit: BvhHit, pos_ws: vec3<f32>, R: vec3<f32>) -> vec3<f32> {
    let tri = bvh_tris[hit.tri];
    var N = normalize(instance_normal(bvh_instances[hit.instance], cross(tri.v1 - tri.v0, tri.v2 - tri.v0)));
    N = select(N, -N, dot(N, R) > 0.0);
    let material = unpack4x8unorm(tri.albedo_metallic);
    let albedo = select(material.rgb, vec3f(1.0), debug.disable_albedo != 0u);
    let metallic = material.a;
    let roughness = max(unpack4x8unorm(tri.roughness_coverage).x, MIN_ROUGHNESS);
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let diffuse_color = albedo * (1.0 - metallic);
    let view_dir = -R;
    var color = unpack_bvh_emissive(tri.emissive);
    if debug.disable_indirect == 0u {
        let n_dot_v = max(dot(N, view_dir), 1e-4);
        color += diffuse_color * sample_probe_irradiance(pos_ws, N, N, view_dir)
            + env_brdf_approx(f0, roughness, n_dot_v) * sample_probe_irradiance(pos_ws, N, reflect(R, N), view_dir);
    }
    return color;
}

// Unexposed radiance arriving along R from the BVH hit `hit` at `pos_ws`, for a reflecting
// surface of `roughness`: the screen only within SSR's roughness range (a single sharp pixel
// would be noise on a rougher one), the probe prefiltered for it.
fn trace_hit_radiance(hit: BvhHit, pos_ws: vec3<f32>, R: vec3<f32>, roughness: f32) -> vec3<f32> {
    if roughness < SSR_MAX_ROUGHNESS {
        let screen = trace_screen_radiance(pos_ws, R);
        if screen.x >= 0.0 {
            return screen;
        }
    }
    let lod = roughness * reflection.max_lod * smoothstep(SSR_FADE_ROUGHNESS, SSR_MAX_ROUGHNESS, roughness);
    // Each cube's share, from the probe where its capture reached the hit, else shaded here.
    var radiance = vec3f(0.0);
    var shaded_share = 1.0;
    if reflection.centers[0].w + reflection.centers[1].w >= 0.5 {
        shaded_share = 0.0;
        if reflection.blend < 1.0 {
            let probe = trace_probe_radiance(t_reflection, reflection.centers[0].xyz, pos_ws, lod);
            radiance += probe.rgb * (probe.a * (1.0 - reflection.blend));
            shaded_share += (1.0 - probe.a) * (1.0 - reflection.blend);
        }
        if reflection.blend > 0.0 {
            let probe = trace_probe_radiance(t_reflection_b, reflection.centers[1].xyz, pos_ws, lod);
            radiance += probe.rgb * (probe.a * reflection.blend);
            shaded_share += (1.0 - probe.a) * reflection.blend;
        }
    }
    if shaded_share > 0.0 {
        radiance += trace_shade_triangle(hit, pos_ws, R) * shaded_share;
    }
    return radiance;
}

// The lobe's dominant direction for a surface of `roughness`: the mirror ray over SSR's roughness
// range, leaning toward N past it (Filament's, as `reflected_radiance`). Traced as is for glass,
// which has no temporal pass to average `sampled_direction`'s draws.
fn traced_direction(view_dir: vec3<f32>, N: vec3<f32>, roughness: f32) -> vec3<f32> {
    let lean = roughness * roughness * smoothstep(SSR_FADE_ROUGHNESS, SSR_MAX_ROUGHNESS, roughness);
    return normalize(mix(reflect(-view_dir, N), N, lean));
}

// Share of the GGX lobe's grazing tail cut off when sampling it: the rare rays out there are
// most of the noise and barely change the average.
const TRACE_LOBE_TRIM: f32 = 0.2;

// A reflection direction drawn from the GGX lobe of `roughness` around N for this pixel and
// frame (visible normals, Dupuy & Benyoub's spherical caps). A fixed ray per texel caught small
// bright lights on normal-mapped surfaces in some texels and not their neighbours, which stayed
// as a dotted pattern; drawn anew every frame, `ssr_temporal` averages them into the lobe.
// Falls back to `traced_direction` for a draw below the surface.
fn sampled_direction(px: vec2<i32>, view_dir: vec3<f32>, N: vec3<f32>, roughness: f32) -> vec3<f32> {
    let frame = camera.depth_params.z;
    let xi = vec2f(
        interleaved_gradient_noise(vec2f(px) + 5.588238 * frame),
        interleaved_gradient_noise(vec2f(px.yx) + vec2f(47.0, 17.0) + 7.123987 * frame),
    );
    let alpha = roughness * roughness;
    // Orthonormal basis around N (Duff et al. 2017).
    let s = select(-1.0, 1.0, N.z >= 0.0);
    let a = -1.0 / (s + N.z);
    let b = N.x * N.y * a;
    let T = vec3f(1.0 + s * N.x * N.x * a, s * b, -s * N.x);
    let B = vec3f(b, s + N.y * N.y * a, -N.y);
    let v = vec3f(dot(view_dir, T), dot(view_dir, B), dot(view_dir, N));
    // Normal maps tilt N away from the viewer at grazing angles. Visible-normal sampling has no
    // lobe there, and at roughness 0 its half vector came out zero and the ray NaN, which the
    // temporal pass and SSR's last-frame lookups spread over the whole screen as black.
    if v.z <= 1e-3 {
        return traced_direction(view_dir, N, roughness);
    }
    let vh = normalize(vec3f(alpha * v.x, alpha * v.y, v.z));
    let phi = 2.0 * PI * xi.x;
    let z = (1.0 - xi.y * (1.0 - TRACE_LOBE_TRIM)) * (1.0 + vh.z) - vh.z;
    let sin_theta = sqrt(saturate(1.0 - z * z));
    let hh = vec3f(sin_theta * cos(phi), sin_theta * sin(phi), z) + vh;
    let h = normalize(vec3f(alpha * hh.x, alpha * hh.y, max(hh.z, 0.0)));
    let R = reflect(-view_dir, normalize(T * h.x + B * h.y + N * h.z));
    if dot(R, N) <= 0.0 {
        return traced_direction(view_dir, N, roughness);
    }
    return R;
}

// Surfaces rougher than SSR reaches are traced at a quarter of the resolution (`fs_reflection_trace_rough`,
// texel r = pixel 4r): their reflections are blurry, and tracing them at half resolution cost
// 2.5× as much. Tracing a rotating quarter of the half-resolution tiles instead kept stale traces
// in the others, which swam and hitched as the camera turned.

// The pixel half-resolution traced texel `q` stands for. Always the same one: cycling through the 2×2 block let
// `ssr_temporal`'s neighbourhood clip move with the cycle, and reflections of small bright
// lights flickered with the camera still.
fn traced_pixel(q: vec2<i32>) -> vec2<i32> {
    let size = vec2<i32>(i32(cp.screen_w), i32(cp.screen_h));
    return min(q * 2, size - 1);
}

// rgb: radiance arriving along the traced ray of `traced_pixel`, exposed; a: the ray's length
// (TRACE_MAX_DISTANCE for the sky), 0 where nothing was traced. Glossy pixels only.
@fragment
fn fs_reflection_trace(in: VertexOutput) -> @location(0) vec4<f32> {
    return trace_pixel(traced_pixel(vec2<i32>(in.pos.xy)), false);
}

// As `fs_reflection_trace`, for pixel 4r of rough surfaces.
@fragment
fn fs_reflection_trace_rough(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<i32>(i32(cp.screen_w), i32(cp.screen_h));
    return trace_pixel(min(vec2<i32>(in.pos.xy) * 4, size - 1), true);
}

fn trace_pixel(px: vec2<i32>, rough: bool) -> vec4<f32> {
    let weight = textureLoad(t_scene_specular_weight, px, 0);
    if all(weight.rgb == vec3f(0.0)) || (weight.a >= SSR_MAX_ROUGHNESS) != rough
        || textureLoad(t_ssr, px, 0).a > TRACE_SKIP_CONFIDENCE {
        return vec4f(0.0);
    }
    let at = gbuffer_pos_ws(px);
    let pos_ws = at.xyz;
    let view_dir = normalize(camera.inv_view[3].xyz - pos_ws);
    let N = normalize(textureLoad(t_normal, px, 0).rgb * 2.0 - 1.0);
    let geo_N = geometric_normal(px, pos_ws, view_dir);
    var R = sampled_direction(px, view_dir, N, weight.a);
    if dot(R, geo_N) <= 0.0 {
        R = traced_direction(view_dir, N, weight.a);
    }
    read_relief(px, view_dir);
    return trace_mirror(pos_ws + relief_lift, R, geo_N, linear_depth(at.w), weight.a);
}

// Exposed radiance arriving at `pos_ws` along `R` through the BVH (rgb) and the ray's length (a;
// TRACE_MAX_DISTANCE for the sky, 0 if not traced), for a surface of `roughness` (see
// `trace_hit_radiance`). The ray starts off the geometric surface `geo_N` (not the normal-mapped
// one; rays into it aren't traced), by an offset growing with the view depth `depth_vs`.
fn trace_mirror(pos_ws: vec3<f32>, R: vec3<f32>, geo_N: vec3<f32>, depth_vs: f32, roughness: f32) -> vec4<f32> {
    if debug.disable_traced_reflections != 0u || bvh_info.enabled == 0u || dot(R, geo_N) <= 0.0 {
        return vec4f(0.0);
    }
    let offset = 0.005 + 0.002 * depth_vs;
    let origin = pos_ws + geo_N * offset;
    let hit = trace_bvh(origin, R, TRACE_MAX_DISTANCE);
    if hit.dist < 0.0 {
        return vec4f(min(sky_color(R), vec3f(PROBE_MAX_RADIANCE)) * cp.exposure, TRACE_MAX_DISTANCE);
    }
    let radiance = trace_hit_radiance(hit, origin + R * hit.dist, R, roughness);
    return vec4f(min(radiance, vec3f(PROBE_MAX_RADIANCE)) * cp.exposure, hit.dist + offset);
}

struct ReflectionResolveOutput {
    // Premultiplied colour, a: confidence (as ssr.wgsl's).
    @location(0) color: vec4<f32>,
    @location(1) ray_length: f32,
}

// SSR's outputs with the traces filling in what it missed (all of it past SSR's roughness range,
// replacing the camera-centred probe, whose parallax correction lands on the wrong surface for
// rays it didn't see: door frames near the emergency lamp turned orange as the camera walked up).
// The traces are upsampled like the shadow mask (`upsample_shadow_mask`): the traced texels
// around the pixel, weighted by distance and by how close each one's surface is to this pixel's
// tangent plane and normal.
@fragment
fn fs_reflection_resolve(in: VertexOutput) -> ReflectionResolveOutput {
    let px = vec2<i32>(in.pos.xy);
    let ssr = textureLoad(t_ssr, px, 0);
    let ssr_ray = textureLoad(t_ssr_ray_length, px, 0).r;
    var out = ReflectionResolveOutput(ssr, ssr_ray);
    let weight = textureLoad(t_scene_specular_weight, px, 0);
    let share = 1.0 - ssr.a;
    if debug.disable_traced_reflections != 0u || share <= 0.0 || all(weight.rgb == vec3f(0.0)) {
        return out;
    }
    let at = gbuffer_pos_ws(px);
    let N = normalize(textureLoad(t_normal, px, 0).rgb * 2.0 - 1.0);
    let depth_vs = linear_depth(at.w);
    let rough = weight.a >= SSR_MAX_ROUGHNESS;
    let scale = select(2, 4, rough);
    let radius = select(2.5, 5.0, rough);
    let size = select(vec2<i32>(textureDimensions(t_traced)), vec2<i32>(textureDimensions(t_traced_rough)), rough);
    let full = vec2<i32>(i32(cp.screen_w), i32(cp.screen_h));
    let center = vec2<i32>(in.pos.xy) / scale;
    var traced = vec4f(0.0);
    var total = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(center + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            var sample: vec4<f32>;
            if rough {
                sample = textureLoad(t_traced_rough, q, 0);
            } else {
                sample = textureLoad(t_traced, q, 0);
            }
            if sample.a == 0.0 {
                continue;
            }
            let p = min(q * scale, full - 1);
            let d = vec2f(p - px);
            let spatial = saturate(1.0 - length(d) / radius);
            if spatial == 0.0 {
                continue;
            }
            let other = gbuffer_pos_ws(p);
            let plane_dist = abs(dot(other.xyz - at.xyz, N));
            let n = normalize(textureLoad(t_normal, p, 0).rgb * 2.0 - 1.0);
            // × 1 / (1 + luminance) (Karis): each texel is one fixed ray, so on normal-mapped
            // surfaces a few rays catch a small bright light on screen (the emergency lamp) while
            // their neighbours miss, and their exposed radiance spread into lasting fireflies.
            let luminance = dot(sample.rgb, vec3f(0.2126, 0.7152, 0.0722));
            let w = spatial * saturate(1.0 - plane_dist / (MASK_PLANE_TOLERANCE * depth_vs))
                * pow(saturate(dot(n, N)), 4.0) / (1.0 + luminance);
            traced += w * sample;
            total += w;
        }
    }
    if total < 1e-3 {
        return out;
    }
    traced /= total;
    out.color = vec4f(ssr.rgb + traced.rgb * share, ssr.a + share);
    out.ray_length = (select(0.0, ssr_ray * ssr.a, ssr_ray > 0.0) + traced.a * share)
        / (select(0.0, ssr.a, ssr_ray > 0.0) + share);
    return out;
}

// ---------------------------------------------------------------------------------------------
// The sea (rendering::pass::water): grid tiles moved by the wave textures of rendering::pass::
// ocean_sim, drawn over the opaque scene before `composite`, which adds the air in front.

@group(0) @binding(46) var<uniform> ocean: OceanParams;
// xy: the tile's corner (origin-relative x, z), z: metres between its vertices.
@group(0) @binding(47) var<storage, read> ocean_tiles: array<vec4<f32>>;
@group(0) @binding(48) var t_ocean_displacement: texture_2d_array<f32>;
@group(0) @binding(49) var t_ocean_displacement_before: texture_2d_array<f32>;
@group(0) @binding(50) var t_ocean_slope: texture_2d_array<f32>;
@group(0) @binding(51) var s_ocean: sampler;
// `fs_water_reflections`' output, one texel while that pass is off.
@group(0) @binding(52) var t_water_reflections: texture_2d<f32>;
@group(0) @binding(53) var t_ocean_foam: texture_2d_array<f32>;
@group(0) @binding(54) var t_foam_pattern: texture_2d_array<f32>;
@group(0) @binding(55) var rain_cover: texture_depth_2d;
@group(0) @binding(56) var<uniform> rain_view_proj: mat4x4<f32>;
@group(0) @binding(57) var t_ocean_shore: texture_2d<f32>;
@group(0) @binding(58) var t_ocean_surf: texture_2d<f32>;
@group(0) @binding(59) var t_ocean_objects: texture_2d<f32>;

// What deep water sends back of the light that enters it: little, and hardly any red.
const WATER_ALBEDO: vec3<f32> = vec3f(0.004, 0.018, 0.024);
const WATER_F0: f32 = 0.02;
const WATER_IOR: f32 = 1.333;
// The share of the terrain's size over which its seabed sinks out of sight toward its edge, past
// which there is none.
const WATER_EDGE: f32 = 0.09;
// The share of the sun's light a thin crest passes on toward the eye.
const WATER_CREST: vec3<f32> = vec3f(0.01, 0.11, 0.09);
// The reflectance over which reflections of the scene, not only the sky, fade in: looking down into
// the water they are too faint to pay for.
const WATER_REFLECT_FROM: vec2<f32> = vec2f(0.025, 0.045);
// Metres from the camera within which they are traced through the BVH.
const WATER_TRACE_DISTANCE: f32 = 250.0;
const WATER_SSR_STEPS: u32 = 14u;
// The smoothest water gets: calm water still trembles.
const WATER_MIN_ALPHA: f32 = 0.006;
// The rings raindrops make at full rain: how many per m² per second, their speed, radius and strength.
const WATER_RINGS: vec4<f32> = vec4f(60.0, 0.45, 0.2, 0.65);
// Metres a pixel covers between which the rings fade into the roughness they add up to, the mean
// square of their slopes.
const WATER_RING_PIXEL: vec2<f32> = vec2f(0.015, 0.06);
const WATER_RING_SPREAD: f32 = 0.012;
// Water past the far plane stays in front of the sky (depth 0) at this depth.
const WATER_MIN_DEPTH: f32 = 1e-7;

struct WaterVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    // The point's place (origin-relative x, z) in still water, where the waves are looked up.
    @location(1) still: vec2<f32>,
    @location(2) previous_clip: vec4<f32>,
    // The surf alone: its surface's normal, how thick its foam lies, and metres down to the
    // terrain, WATER_BOTTOMLESS where that isn't known.
    @location(3) surf_N: vec3<f32>,
    @location(4) surf: vec2<f32>,
}

// What stands in the water around `still`: x: the share of the waves it holds back, y: how near it is.
fn water_objects(still: vec2<f32>) -> vec2<f32> {
    let uv = still * ocean.objects.x + ocean.objects.yz;
    if ocean.objects.x == 0.0 || any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) { return vec2f(0.0); }
    return textureSampleLevel(t_ocean_objects, s_ocean, uv, 0.0).xy * ocean_inland(uv, 0.05);
}

// `ocean_shelter`, and behind what stands in the water, which the longer waves miss the most.
fn water_shelter(still: vec2<f32>, held: f32) -> vec4<f32> {
    return ocean_shelter(ocean, t_ocean_shore, s_ocean, still) * (1.0 - vec4f(0.9, 0.85, 0.6, 0.4) * held);
}

fn ocean_displacement(t: texture_2d_array<f32>, still: vec2<f32>, shelter: vec4<f32>, log_cell: f32) -> vec3<f32> {
    var sum = vec3f(0.0);
    for (var c = 0u; c < ocean.cascades; c++) {
        // The mip whose texels are as wide as the vertices are apart: finer waves would alias.
        let lod = max(log_cell - log2(ocean.lengths[c] / f32(ocean.size)), 0.0);
        var moved = textureSampleLevel(t, s_ocean, still / ocean.lengths[c] + ocean.origin_uv[c].xy, c, lod).xyz;
        if c < OCEAN_TURNED {
            let turned = textureSampleLevel(t, s_ocean, ocean_turned(still) / ocean.lengths[c] + ocean.origin_uv[c].zw, c, lod).xyz;
            let back = ocean_turned_back(turned.xz);
            moved = moved * OCEAN_TURN_SHARE.x + vec3f(back.x, turned.y, back.y) * OCEAN_TURN_SHARE.y;
        }
        sum += moved * shelter[c];
    }
    return sum;
}

fn surf_offset(place: SurfPlace, shape: SurfShape) -> vec3<f32> {
    return vec3f(place.toward.x * shape.ahead, shape.up, place.toward.y * shape.ahead);
}

@vertex
fn vs_water(@builtin(vertex_index) vi: u32, @builtin(instance_index) instance: u32) -> WaterVertex {
    let tile = ocean_tiles[instance];
    let side = OCEAN_TILE_QUADS + 1u;
    let grid = vec2f(f32(vi % side), f32(vi / side));
    var still = tile.xy + grid * tile.z;
    // Every other vertex slides onto its neighbour as the next coarser level nears, so the two
    // levels' edges meet without cracks.
    let away = distance(camera.inv_view[3].xyz, vec3f(still.x, ocean.sea_level, still.y));
    let morph = saturate((away / (tile.z * f32(OCEAN_TILE_QUADS) * OCEAN_TILE_RANGE) - OCEAN_MORPH_START) / OCEAN_MORPH_LENGTH);
    still -= fract(grid * 0.5) * 2.0 * tile.z * morph;

    let log_cell = log2(tile.z) + morph;
    let from_eye = still - camera.inv_view[3].xz;
    let rest = vec3f(still.x, ocean.sea_level - dot(from_eye, from_eye) / (2.0 * OCEAN_EARTH_RADIUS), still.y);
    var surf = surf_place(ocean, t_ocean_surf, still);
    let objects = water_objects(still);
    let shelter = water_shelter(still, objects.x);
    surf.share *= 1.0 - 0.9 * objects.x;
    let cell = exp2(log_cell);
    var out: WaterVertex;
    out.surf_N = vec3f(0.0, 1.0, 0.0);
    out.surf = vec2f(0.0, WATER_BOTTOMLESS);
    var world = rest + ocean_displacement(t_ocean_displacement, still, shelter, log_cell);
    var before = rest + ocean_displacement(t_ocean_displacement_before, still, shelter, log_cell);
    if surf.share > 0.0 {
        // Here rather than per pixel, which cost 9 ms at 1080p.
        let x = still + camera.origin.xz;
        let here = surf_shape(ocean, surf, x, ocean.time, cell);
        world += surf_offset(surf, here);
        before += surf_offset(surf, surf_shape(ocean, surf, x, ocean.before.x, cell));
        // Its slope along its way, from the surface a little further on.
        let further = max(0.12, 0.5 * cell);
        let there = surf_shape(ocean, surf, x + surf.toward * further, ocean.time - further / surf.speed, cell);
        let rise = (there.up - here.up) / further;
        out.surf_N = normalize(vec3f(-surf.toward.x * rise, 1.0 + (there.ahead - here.ahead) / further, -surf.toward.y * rise));
        out.surf = vec2f(here.foam, max(surf.depth + here.up, 0.0));
    }
    // Waves thrown back by what they hit stand higher in front of it.
    let piled = 1.0 + 0.5 * objects.y * (1.0 - objects.x);
    world.y = rest.y + (world.y - rest.y) * piled;
    before.y = rest.y + (before.y - rest.y) * piled;
    out.pos = camera.view_proj * vec4f(world, 1.0);
    out.pos.z = max(out.pos.z, WATER_MIN_DEPTH * out.pos.w);
    out.world_pos = world;
    out.still = still;
    out.previous_clip = camera.prev_view_proj * vec4f(before, 1.0);
    return out;
}

struct Underwater {
    // Where the refracted view ray lands on the screen.
    uv: vec2<f32>,
    // Metres of water to what is there, and how far below the surface it lies.
    path: f32,
    depth: f32,
    // From the surface to it (world).
    to: vec3<f32>,
}

// Metres of water in front of the sky, where nothing is behind the surface.
const WATER_BOTTOMLESS: f32 = 1.0e4;
// Metres the bent ray is followed: past this little is seen through the water.
const WATER_REFRACTION_REACH: f32 = 20.0;

// From the surface at `pos_ws` to what the screen shows at `uv`.
fn water_to(pos_ws: vec3<f32>, uv: vec2<f32>, d: f32) -> vec3<f32> {
    let h = camera.inv_view_proj * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), d, 1.0);
    return h.xyz / h.w - pos_ws;
}

// What is seen through the surface at `frag` along `ray`, the view ray bent there. Straight on near
// the screen's edge and where the bent ray lands on something on this side of the water.
fn see_through(frag: vec4<f32>, pos_ws: vec3<f32>, ray: vec3<f32>) -> Underwater {
    let screen = vec2f(textureDimensions(t_depth));
    let straight = frag.xy / screen;
    let d = textureLoad(t_depth, vec2<i32>(frag.xy), 0);
    var seen = Underwater(straight, WATER_BOTTOMLESS, WATER_BOTTOMLESS, vec3f(0.0));
    var reach = WATER_REFRACTION_REACH;
    if d > 0.0 {
        let to = water_to(pos_ws, straight, d);
        // As deep as straight on: the bent ray goes down more steeply.
        let bent_path = abs(to.y) / max(abs(ray.y), 0.05);
        seen = Underwater(straight, bent_path, max(-to.y, 0.0), to);
        reach = min(reach, bent_path);
    }
    let exit = camera.view_proj * vec4f(pos_ws + ray * reach, 1.0);
    if exit.w <= 0.0 { return seen; }
    let bent = exit.xy / exit.w * vec2f(0.5, -0.5) + 0.5;
    let edge = min(min(bent.x, bent.y), min(1.0 - bent.x, 1.0 - bent.y));
    let uv = mix(straight, bent, smoothstep(0.0, 0.02, edge));
    let bent_d = textureLoad(t_depth, clamp(vec2<i32>(uv * screen), vec2<i32>(0), vec2<i32>(screen) - 1), 0);
    if bent_d <= 0.0 { return Underwater(uv, WATER_BOTTOMLESS, WATER_BOTTOMLESS, vec3f(0.0)); }
    let there = water_to(pos_ws, uv, bent_d);
    if there.y * ray.y < 0.0 { return seen; }
    return Underwater(uv, length(there), max(-there.y, 0.0), there);
}

// Brightest the waves focus the sun, against its light on still water.
const CAUSTICS_MAX: f32 = 6.0;
// Metres it blurs over for each metre of depth in open water.
const CAUSTICS_SPREAD: f32 = 0.06;

// What the waves make of the light on the seabed at `bed` (world), `depth` under water, of which
// `pixel` metres are a pixel: the sun's part of it brightens where they bend its rays together. The
// rays that arrive are followed back up to the surface, whose curvature there tells how far a bundle
// of them has narrowed (one sheet of light: where several cross only the nearest counts).
fn caustics(bed: vec3<f32>, depth: f32, pixel: f32) -> f32 {
    if cp.num_sky_lights == 0u || depth <= 0.0 { return 1.0; }
    let sun = sky_lights[0];
    let L = sun_direction();
    let bent = refract(-L, vec3f(0.0, 1.0, 0.0), 1.0 / WATER_IOR);
    let contrast = exp(-ocean.extinction.w * depth) * smoothstep(0.05, 0.2, L.y);
    if contrast < 0.05 { return 1.0; }

    let above = bed.xz - bent.xz / bent.y * depth;
    let shelter = ocean_shelter(ocean, t_ocean_shore, s_ocean, above);
    // How far a slope of 1 moves a ray sideways on its way down.
    let shift = (1.0 - 1.0 / WATER_IOR) * depth;
    // The ripples that focus nearer the surface have scattered their light again down here, the less
    // the calmer they are; the sun's own width is left.
    let blur = max(pixel, max(CAUSTICS_SPREAD * shelter[ocean.cascades - 1u], 2.0 * SUN_RADIUS) * depth);
    var at = above;
    var slope_x = vec2f(0.0);
    var slope_z = vec2f(0.0);
    for (var pass_index = 0u; pass_index < 2u; pass_index++) {
        var slope = vec2f(0.0);
        // Not the first cascade: waves that long hardly focus in water this clear.
        for (var c = 1u; c < ocean.cascades; c++) {
            let texel = ocean.lengths[c] / f32(ocean.size);
            let lod = max(log2(blur / texel), 0.0);
            // Its waves are blurred away, and so are the shorter ones'.
            if blur * 6.0 > ocean.lengths[c] { break; }
            let uv = at / ocean.lengths[c] + ocean.origin_uv[c].xy;
            let here = textureSampleLevel(t_ocean_slope, s_ocean, uv, c, lod).xy;
            slope += here * shelter[c];
            if pass_index == 1u {
                let step = exp2(lod) / f32(ocean.size);
                let along = shelter[c] / (step * ocean.lengths[c]);
                slope_x += (textureSampleLevel(t_ocean_slope, s_ocean, uv + vec2f(step, 0.0), c, lod).xy - here) * along;
                slope_z += (textureSampleLevel(t_ocean_slope, s_ocean, uv + vec2f(0.0, step), c, lod).xy - here) * along;
            }
        }
        at = above - shift * slope;
    }
    let area = (1.0 + shift * slope_x.x) * (1.0 + shift * slope_z.y) - shift * shift * slope_x.y * slope_z.x;
    let focus = min(1.0 / max(abs(area), 1e-3), CAUSTICS_MAX);

    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let bed_vs = (bed - camera.inv_view[3].xyz) * rot;
    let cascade = select_cascade(bed_vs, -bed_vs.z);
    let clip = sp.view_to_shadow[cascade] * vec4f(bed_vs, 1.0);
    let shadow_uv = clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5;
    let ref_depth = clip.z / clip.w - cascade_texel(sp.view_to_shadow[cascade], sp.inv_shadow_map_size).y;
    let lit = select(textureSampleCompareLevel(t_shadow, s_shadow, shadow_uv, i32(cascade), ref_depth), 1.0, debug.disable_shadows != 0u);
    let direct = dot(sun.color, vec3f(1.0 / 3.0)) * lit * sun.intensity * L.y * cloud_transmittance(bed) / PI;
    let sky = dot(sky_color(vec3f(0.0, 1.0, 0.0)), vec3f(1.0 / 3.0)) * probe_params.indirect_intensity;
    return 1.0 + (focus - 1.0) * contrast * direct / max(direct + sky, 1e-6);
}

struct WaterOutput {
    @location(0) lit: vec4<f32>,
    @location(1) velocity: vec2<f32>,
}

struct WaterSurface {
    N: vec3<f32>,
    alpha: f32,
    below: bool,
}

fn water_surface(pos_ws: vec3<f32>, still: vec2<f32>, surf_N: vec3<f32>, held: f32, view_dir: vec3<f32>) -> WaterSurface {
    // The slopes, and the spread of those a pixel averages over, which roughens it instead.
    let dx = dpdx(still);
    let dy = dpdy(still);
    let shelter = water_shelter(still, held);
    var slope = vec2f(0.0);
    let finest = shelter[ocean.cascades - 1u];
    var spread = ocean.unresolved * finest * finest;
    for (var c = 0u; c < ocean.cascades; c++) {
        let scale = 1.0 / ocean.lengths[c];
        let s = textureSampleGrad(t_ocean_slope, s_ocean, still * scale + ocean.origin_uv[c].xy, c, dx * scale, dy * scale);
        var here = s.xy;
        var variance = max(s.zw - s.xy * s.xy, vec2f(0.0));
        if c < OCEAN_TURNED {
            let t = textureSampleGrad(t_ocean_slope, s_ocean, ocean_turned(still) * scale + ocean.origin_uv[c].zw, c, ocean_turned(dx) * scale, ocean_turned(dy) * scale);
            let shares = OCEAN_TURN_SHARE * OCEAN_TURN_SHARE;
            here = here * OCEAN_TURN_SHARE.x + ocean_turned_back(t.xy) * OCEAN_TURN_SHARE.y;
            variance = variance * shares.x + max(t.zw - t.xy * t.xy, vec2f(0.0)) * shares.y;
        }
        slope += here * shelter[c];
        spread += (variance.x + variance.y) * shelter[c] * shelter[c];
    }
    let rain = camera.fog_color.w;
    if rain > 0.0 {
        let open = rain_exposure(rain_cover, s_shadow, rain_view_proj, pos_ws, vec3f(0.0, 1.0, 0.0));
        let blurred = smoothstep(WATER_RING_PIXEL.x, WATER_RING_PIXEL.y, max(length(dx), length(dy)));
        if blurred < 1.0 {
            let rings = vec4f(WATER_RINGS.xyz, WATER_RINGS.w * sqrt(rain) * open * (1.0 - blurred));
            slope -= ripple_tilt(still + camera.origin.xz, rings, camera.time.x);
        }
        spread += WATER_RING_SPREAD * rain * open * blurred;
    }
    var N = normalize(surf_N);
    // Not where a wave stands higher than the eye, nor under a breaker's lip.
    let below = view_dir.y < 0.0 && (N.y > 0.9 || camera.inv_view[3].y < ocean.sea_level) && camera.inv_view[3].y < pos_ws.y && dot(N, view_dir) < 0.0;
    N = normalize(N + vec3f(-slope.x, 0.0, -slope.y));
    N = select(N, -N, below);
    // A slope that faces away is hidden behind the one in front of it, which looks along the view.
    N = normalize(N + view_dir * max(0.02 - dot(N, view_dir), 0.0));
    return WaterSurface(N, clamp(sqrt(spread), WATER_MIN_ALPHA, 1.0), below);
}

// Diffuse reflectance of the seabed where the screen doesn't show it.
const WATER_BED_ALBEDO: vec3<f32> = vec3f(0.36, 0.32, 0.25);
// Diffuse reflectance of a sheet of bubbles.
const FOAM_ALBEDO: f32 = 0.7;
// Squeezed by this much more than where it starts to foam, the surface is covered.
const FOAM_RANGE: f32 = 0.4;
// Each cascade's say in it: small waves shape the foam of large ones rather than make their own.
const FOAM_SHARES: vec3<f32> = vec3f(1.0, 0.7, 0.35);

// The share of the water at `still` that foam covers: a sheet where the surface just folded, lace
// as that wears off, and past what a pixel resolves the average of it all.
fn water_foam(still: vec2<f32>, held: f32, surf: f32) -> f32 {
    let dx = dpdx(still);
    let dy = dpdy(still);
    let shelter = water_shelter(still, held);
    var fold = 0.0;
    var variance = 0.0;
    for (var c = 0u; c < min(ocean.cascades, 3u); c++) {
        let scale = 1.0 / ocean.lengths[c];
        let s = textureSampleGrad(t_ocean_foam, s_ocean, still * scale + ocean.origin_uv[c].xy, c, dx * scale, dy * scale).xy;
        let share = FOAM_SHARES[c] * shelter[c];
        fold += s.x * share;
        variance += max(s.y - s.x * s.x, 0.0) * share * share;
    }
    // The mean of a ramp from `foam.w` over what the pixel averages, taken as normally distributed.
    let spread = max(0.55 * sqrt(variance), 0.02);
    let over = (fold - ocean.foam.w) / spread;
    let wind = ocean.wind.xy;
    let to_cells = mat2x2<f32>(vec2f(wind.x, -wind.y) / OCEAN_FOAM_CELL, wind.yx / OCEAN_FOAM_CELL);
    let p = to_cells * still + ocean.foam.xy;
    let tile = 1.0 / f32(OCEAN_FOAM_PERIOD);
    var thickness = spread * log(1.0 + exp(min(over, 60.0))) / FOAM_RANGE;
    if surf > 0.0 {
        // A breaker's foam is whole at its front and tears as it thins, in patches large enough to
        // show from far above too.
        let large = textureSampleGrad(t_foam_pattern, s_ocean, p * tile / 9.0, 0, to_cells * dx * tile / 9.0, to_cells * dy * tile / 9.0).x;
        let small = textureSampleGrad(t_foam_pattern, s_ocean, p * tile / 2.6 + 0.37, 0, to_cells * dx * tile / 2.6, to_cells * dy * tile / 2.6).x;
        thickness += surf * smoothstep(-0.08, 0.25, surf - 0.9 * large - 0.8 * small);
    }
    thickness = min(thickness, 1.0) - 0.01;
    if thickness <= 0.0 { return 0.0; }

    let pixel = max(length(dx), length(dy)) / OCEAN_FOAM_CELL.y;
    let blurred = smoothstep(0.25, 1.0, pixel);
    if blurred >= 1.0 { return thickness; }
    let walls = textureSampleGrad(t_foam_pattern, s_ocean, p * tile, 0, to_cells * dx * tile, to_cells * dy * tile).x;
    let edge = 0.06 + pixel;
    // Thin toward the holes, where the bubbles are one layer.
    let lace = smoothstep(-edge, edge, thickness - walls) * mix(0.45, 1.0, smoothstep(0.0, 0.6, thickness - walls));
    return mix(lace * smoothstep(0.0, 0.1, thickness), thickness, blurred);
}

fn water_mirror(N: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let R = reflect(-view_dir, N);
    return normalize(vec3f(R.x, max(R.y, 0.0), R.z));
}

// What the water mirrors along `R` besides the sky: exposed, premultiplied by its share in a.
fn water_hit(pos_ws: vec3<f32>, R: vec3<f32>, frag: vec2<f32>, depth_vs: f32, roughness: f32, reflectance: f32) -> vec4<f32> {
    let worth = smoothstep(WATER_REFLECT_FROM.x, WATER_REFLECT_FROM.y, reflectance);
    if worth <= 0.0 { return vec4f(0.0); }
    // Either costs about 3 ms at 1080p, so one of them: the traced ray finds what is off
    // screen too, and takes the screen's colour for what is on it.
    if debug.disable_traced_reflections == 0u && bvh_info.enabled != 0u && depth_vs < WATER_TRACE_DISTANCE {
        let traced = trace_mirror(pos_ws, R, vec3f(0.0, 1.0, 0.0), depth_vs, roughness);
        return vec4f(traced.rgb, 1.0) * select(0.0, worth, traced.a > 0.0);
    }
    if debug.disable_ssr == 0u && roughness < SSR_MAX_ROUGHNESS {
        let hit = glass_ssr(pos_ws, R, frag, roughness, WATER_SSR_STEPS);
        return vec4f(hit.rgb, 1.0) * (hit.a * worth);
    }
    return vec4f(0.0);
}

// `water_hit` at half resolution, ahead of `fs_water`; a = -1 where the scene hides the water.
@fragment
fn fs_water_reflections(in: WaterVertex) -> @location(0) vec4<f32> {
    let to_eye = camera.inv_view[3].xyz - in.world_pos;
    let view_dir = normalize(to_eye);
    let surface = water_surface(in.world_pos, in.still, in.surf_N, water_objects(in.still).x, view_dir);
    let size = vec2<i32>(textureDimensions(t_depth));
    let corner = vec2<i32>(in.pos.xy) * 2;
    var farthest = 1.0;
    for (var i = 0; i < 4; i++) {
        farthest = min(farthest, textureLoad(t_depth, min(corner + vec2<i32>(i & 1, i >> 1u), size - 1), 0));
    }
    // Not `discard`, which would trace the crests hidden behind others too.
    if farthest > in.pos.z { return vec4f(0.0, 0.0, 0.0, -1.0); }
    if surface.below || debug.disable_reflections != 0u { return vec4f(0.0); }
    let roughness = sqrt(surface.alpha);
    let reflectance = env_brdf_approx(vec3f(WATER_F0), roughness, max(dot(surface.N, view_dir), 1e-4)).g;
    return water_hit(in.world_pos, water_mirror(surface.N, view_dir), in.pos.xy, dot(to_eye, camera.inv_view[2].xyz), roughness, reflectance);
}

// `fs_water_reflections` at a full-resolution pixel: bilinear over the texels that saw the water.
fn upsample_water_hit(pixel: vec2<f32>) -> vec4<f32> {
    let p = pixel * 0.5 - 0.5;
    let base = vec2<i32>(floor(p));
    let f = fract(p);
    let last = vec2<i32>(textureDimensions(t_water_reflections)) - 1;
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1u);
        let s = textureLoad(t_water_reflections, clamp(base + o, vec2<i32>(0), last), 0);
        let w = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y)) * f32(s.a >= 0.0);
        sum += s * w;
        total += w;
    }
    return sum / max(total, 1e-4);
}

@fragment
fn fs_water(in: WaterVertex) -> WaterOutput {
    let cam_pos = camera.inv_view[3].xyz;
    let pos_ws = in.world_pos;
    let view_dir = normalize(cam_pos - pos_ws);
    let objects = water_objects(in.still);
    let wave = water_surface(pos_ws, in.still, in.surf_N, objects.x, view_dir);
    let N = wave.N;
    let below = wave.below;
    var surf_foam = in.surf.x;
    if objects.y > 0.0 {
        // Waves break against what stands in the water, the most as their crests arrive.
        let height = ocean.before.y * ocean_calm(ocean, in.still);
        let crest = smoothstep(-0.1, 0.5, (pos_ws.y - ocean.sea_level) / max(height, 0.01));
        surf_foam += objects.y * (1.0 - 0.8 * objects.x) * saturate(height * 1.5) * mix(0.85, 1.7, crest);
    }
    let foam = select(water_foam(in.still, objects.x, surf_foam), 0.0, below);
    let pixel = max(length(dpdx(in.still)), length(dpdy(in.still)));
    let alpha = mix(wave.alpha, 1.0, foam);
    let roughness = sqrt(alpha);

    let rot = mat3x3<f32>(camera.inv_view[0].xyz, camera.inv_view[1].xyz, camera.inv_view[2].xyz);
    let pos_vs = (pos_ws - cam_pos) * rot;
    let f0 = vec3f(WATER_F0);
    let n_dot_v = max(dot(N, view_dir), 1e-4);

    var behind: Underwater;
    // What the water between the surface and the seabed lets through, and its share of the look of
    // water too deep to see through.
    var passed = vec3f(0.0);
    var body = vec3f(1.0);
    var unseen = false;
    var reflectance = env_brdf_approx(f0, roughness, n_dot_v);
    let ray = refract(-view_dir, N, select(1.0 / WATER_IOR, WATER_IOR, below));
    if below {
        // From below, all of the light past the critical angle is the water's own.
        let inside = any(ray != vec3f(0.0));
        behind = see_through(in.pos, pos_ws, select(-view_dir, ray, inside));
        reflectance = vec3f(1.0);
        if inside {
            reflectance = vec3f(WATER_F0 + (1.0 - WATER_F0) * pow(saturate(1.0 + dot(ray, N)), 5.0));
            passed = 1.0 - reflectance;
        }
    } else {
        behind = see_through(in.pos, pos_ws, ray);
        // Through a wave's face the screen shows what lies far behind it, not the bed the ray meets.
        let reach = in.surf.y / max(-ray.y, 0.25);
        let past = smoothstep(1.2, 1.6, behind.path / (reach + 0.3));
        unseen = past > 0.0 && behind.path >= WATER_BOTTOMLESS;
        behind = Underwater(behind.uv, mix(behind.path, reach, past), mix(behind.depth, in.surf.y, past), mix(behind.to, ray * reach, past));
        let edge = (pos_ws.xz + behind.to.xz) * ocean.shore.xy + ocean.shore.zw;
        let on_terrain = any(ocean.shore.xy != vec2f(0.0)) && all(edge >= vec2f(0.0)) && all(edge <= vec2f(1.0));
        let clear = exp(-(ocean.extinction.xyz + ocean.extinction.w) * behind.path) * select(1.0, ocean_inland(edge, WATER_EDGE), on_terrain || in.surf.y < WATER_BOTTOMLESS);
        body = 1.0 - clear;
        // The seabed was lit as if in air: its light came down through the water as well.
        passed = clear * exp(-ocean.extinction.xyz * behind.depth) * (1.0 - reflectance);
    }
    if debug.disable_specular != 0u { reflectance = vec3f(0.0); }
    body *= 1.0 - foam;
    passed *= 1.0 - foam;
    reflectance *= 1.0 - foam;
    // Before the lights and the reflections, so that they needn't keep what it takes in registers.
    var seen = vec3f(0.0);
    if any(passed > vec3f(0.002)) {
        seen = textureSampleLevel(t_scene_lit, s_linear, behind.uv, 0.0).rgb;
        if unseen {
            let up = vec3f(0.0, 1.0, 0.0);
            var light = open_sky(up) * probe_params.indirect_intensity;
            if cp.num_sky_lights > 0u {
                let sun = sky_lights[0];
                light += sun.color * (sun.intensity * saturate(sun_direction().y) * cloud_transmittance(pos_ws) / PI);
            }
            seen = WATER_BED_ALBEDO * light * cp.exposure;
        }
        seen *= passed;
        if !below && behind.path < WATER_BOTTOMLESS && any(passed > vec3f(0.02)) {
            seen *= caustics(pos_ws + behind.to, behind.depth, pixel);
        }
    }

    let albedo = WATER_ALBEDO * body + FOAM_ALBEDO * foam;
    // Light goes around in white water and comes out of its far side too, so it is lit from above.
    let up_lit = mix(N, vec3f(0.0, 1.0, 0.0), 0.55 * foam * min(surf_foam, 1.0));
    let lit_N = normalize(vec3f(up_lit.x, max(up_lit.y, 0.5 * foam), up_lit.z));
    let surf_vs = standard_surface(normalize(lit_N * rot), normalize(-pos_vs), albedo, f0, alpha, vec3f(0.0));
    let surf_ws = standard_surface(lit_N, view_dir, albedo, f0, alpha, vec3f(0.0));

    var color = vec3f(0.0);
    if debug.disable_direct == 0u {
        shadow_noise_offset = select(0.0, 5.588238 * (camera.depth_params.z % 64.0), any(camera.jitter.xy != vec2f(0.0)));
        // No contact shadows (no geometric normal): waves would shade themselves.
        color += direct_lighting(surf_vs, surf_ws, pos_vs, pos_ws, in.pos.xy, -pos_vs.z, false, vec3f(0.0), false, false, 0.0, LOBES_MODEL);
        // A low sun behind a wave glows through its crest.
        if cp.num_sky_lights > 0u && !below {
            let sun = sky_lights[0];
            let L = normalize((camera.inv_view * vec4f(-sun.direction_vs, 0.0)).xyz);
            let against = 0.5 - 0.5 * dot(L, N);
            let crest = saturate((pos_ws.y - ocean.sea_level) * 0.5) * pow(saturate(-dot(L, view_dir)), 4.0) * against * against;
            if L.y > 0.0 && crest > 1e-4 {
                color += WATER_CREST * body * sun.color * (sun.intensity * crest * cloud_transmittance(pos_ws)) * particle_sky_shadow(pos_vs, -pos_vs.z);
            }
        }
    }
    // Exposed, unlike `color`: screen-space hits are exposed.
    var reflected = vec3f(0.0);
    if debug.disable_indirect == 0u {
        // Overhead sky alone: probes around it cost 2 ms at 1080p and hardly show in water this dark.
        let deep = WATER_ALBEDO * sky_color(vec3f(0.0, 1.0, 0.0)) * probe_params.indirect_intensity;
        color += deep * body;
        if foam > 0.0 {
            color += FOAM_ALBEDO * foam * open_sky(lit_N) * probe_params.indirect_intensity;
        }
        if below {
            reflected = deep * cp.exposure;
        } else if debug.disable_reflections == 0u {
            let R = water_mirror(N, view_dir);
            var hit: vec4<f32>;
            if textureDimensions(t_water_reflections).x > 1u {
                hit = upsample_water_hit(in.pos.xy);
            } else {
                hit = water_hit(pos_ws, R, in.pos.xy, -pos_vs.z, roughness, reflectance.g);
            }
            reflected = sky_color(R) * cp.exposure * (1.0 - hit.a) + hit.rgb;
        }
    }

    var surface = color * cp.exposure + reflectance * reflected + seen;
    // The last centimetres run out over the shore instead of ending in a line.
    let shore = select(smoothstep(0.0, 0.1, behind.path), 1.0, below);
    if shore < 1.0 {
        surface = mix(textureLoad(t_scene_lit, vec2<i32>(in.pos.xy), 0).rgb, surface, shore);
    }

    var out: WaterOutput;
    out.lit = vec4f(surface, 1.0);
    // As gbuffer.wgsl's.
    let current_clip = camera.view_proj * vec4f(pos_ws, 1.0);
    let current = current_clip.xy / current_clip.w;
    let previous = in.previous_clip.xy / in.previous_clip.w - camera.jitter.zw + camera.jitter.xy;
    out.velocity = select(vec2f(2.0), (previous - current) * vec2f(0.5, -0.5), in.previous_clip.w > 0.0);
    return out;
}
