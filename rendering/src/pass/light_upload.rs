use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::sync::{Arc, RwLock};

use engine_core::{entity::EntityKey, world::World};
use ultraviolet::Vec4;

use crate::{
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    light::{
        emissive::{self, EmissiveRect, SharedEmissiveLights},
        AREA_EMISSIVE, AREA_TWO_SIDED, AreaLight, GpuAreaLight, GpuPointLight, GpuSkyLight, GpuSpotLight, LightCounts,
        MAX_AREA_LIGHTS, MAX_POINT_LIGHTS, MAX_SKY_LIGHTS, MAX_SPOT_LIGHTS, PointLight,
        SpotLight, SHADOW_KIND_AREA, SHADOW_KIND_POINT, SHADOW_KIND_SPOT, SHADOW_SLOT_NONE, ShadowedLights,
        SharedShadowCasters, SpotShadow,
        shadow_slots::{ShadowCandidate, ShadowSlots},
    },
    mesh::Mesh,
    pass::{PassContext, Pass, PassDesc, exposure::{SharedExposure, camera_exposure}},
    resource::{ResourceDescriptor, ResourceId},
};

/// Point and spot lights whose range ends farther than this (m) from the camera aren't uploaded.
pub const LOD_LIGHT_DISTANCE: f32 = 1000.0;

/// A light's identity across frames, from its entity.
fn light_id(key: EntityKey) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

/// The `max` lights nearest `eye` whose range comes within `LOD_LIGHT_DISTANCE`, nearest first.
fn nearest<'w, L: engine_core::entity::Entity>(lights: Vec<engine_core::world::EntityHandle<'w, L>>, eye: ultraviolet::Vec3, max: usize, reach: impl Fn(&L) -> (ultraviolet::Vec3, f32)) -> Vec<(u64, &'w L)> {
    let mut near: Vec<(f32, u64, &L)> = lights
        .into_iter()
        .filter_map(|h| {
            let (position, range) = reach(h.entity);
            let distance = (position - eye).mag();
            (distance - range < LOD_LIGHT_DISTANCE).then(|| (distance, light_id(h.id), h.entity))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.into_iter().take(max).map(|(_, id, l)| (id, l)).collect()
}

/// Emissive meshes dimmer than this (in lumens, emitting from one side) don't become lights.
const MIN_EMISSIVE_FLUX: f32 = 0.01;
/// Seconds an emissive light takes to fade in or out as it enters or leaves the ranked set.
const EMISSIVE_FADE_TIME: f32 = 0.3;
/// An area light's shadow range ends where its illuminance drops below this (lux), up to the max.
const MIN_SHADOW_ILLUMINANCE: f32 = 1e-3;
const MAX_AREA_SHADOW_RANGE: f32 = 50.0;

/// Where an area light's illuminance (≈ L·A / d²) falls below `MIN_SHADOW_ILLUMINANCE`, for its
/// shadow map and its shading alike.
fn area_range(l: &AreaLight) -> f32 {
    let area = 4.0 * l.right.mag() * l.up.mag();
    (l.intensity * area / MIN_SHADOW_ILLUMINANCE).sqrt().clamp(1.0, MAX_AREA_SHADOW_RANGE)
}
/// Exposed radiance of the faintest light tail kept: one 8-bit sRGB step above black after
/// `present`'s ACES, whose slope there is ≈ 0.21.
const MIN_VISIBLE_RADIANCE: f32 = 1.4e-3;
/// The albedo `MIN_VISIBLE_RADIANCE` is reached on.
const CULL_ALBEDO: f32 = 0.8;

/// Where a point or spot light's diffuse illuminance on an albedo `CULL_ALBEDO` surface drops below
/// `MIN_VISIBLE_RADIANCE` at this exposure, within its authored range. Only `probe_trace` uses it:
/// its hits are diffuse. Direct lighting keeps the authored range, since a wet street's grazing
/// highlights of lamps far down it stay visible well past that, and cutting them was where the
/// clusters' gain came from (Osaka's middle distance lost its sheen).
fn cull_range(intensity: f32, radius: f32, exposure: f32) -> f32 {
    let min_illuminance = MIN_VISIBLE_RADIANCE * std::f32::consts::PI / (CULL_ALBEDO * exposure.max(1e-12));
    (intensity / min_illuminance).sqrt().min(radius)
}
/// How far in front of a one-sided area light its shadow map is centred.
const AREA_SHADOW_OFFSET: f32 = 0.02;
/// Spot lights up to this outer angle get one atlas tile instead of a cube.
const MAX_SPOT_SHADOW_ANGLE: f32 = std::f32::consts::FRAC_PI_3;
/// Extra field of view around a spot's outer cone, so PCF and the normal offset near the cone's
/// edge still land on the map.
const SPOT_SHADOW_MARGIN: f32 = 0.1;

pub struct LightBuffers {
    pub point_buffer_id: ResourceId,
    pub spot_buffer_id: ResourceId,
    pub area_buffer_id: ResourceId,
    pub sky_buffer_id: ResourceId,
    pub counts_buffer_id: ResourceId,
    /// Uniform `ShadowedLights`.
    pub shadowed_buffer_id: ResourceId,
    /// The sky's radiance by direction and the air's in-scattering and transmittance before each
    /// pixel (`rendering::pass::sky`), written by `SkyPass`.
    pub sky_view_id: ResourceId,
    pub aerial_perspective_id: ResourceId,
    /// The sky with its clouds by world direction (`wgsl/sky.wgsl`'s `panorama_uv`), written by
    /// `CloudsPass`: what reflections, probe captures and probe rays see of the sky.
    pub sky_panorama_id: ResourceId,
    /// The sun's transmittance through the clouds and where it applies (`wgsl/sky.wgsl`'s
    /// `CloudShadow`), written by `CloudsPass`.
    pub cloud_shadow_id: ResourceId,
    pub cloud_shadow_params_id: ResourceId,
}

pub struct LightUploadPass {
    node_id: Option<NodeId>,
    pub buffers: LightBuffers,
    /// `emissive::fit` per mesh entity (vertices never change in place), pruned to live meshes.
    emissive_rects: HashMap<EntityKey, Option<EmissiveRect>>,
    /// Emissive texture means per `TextureAsset::id`.
    emissive_means: HashMap<u64, [f32; 3]>,
    emissive_lights: SharedEmissiveLights,
    /// How far each emissive light shown has faded in (0..=1).
    emissive_fades: HashMap<EntityKey, f32>,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    /// The slots picked this frame, for `ShadowPass` to render.
    shadow_casters: SharedShadowCasters,
    shadow_slots: ShadowSlots,
    exposure: SharedExposure,
}

impl LightUploadPass {
    pub fn new(
        graph: &mut RenderGraph,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
        shadow_casters: SharedShadowCasters,
        emissive_lights: SharedEmissiveLights,
        exposure: SharedExposure,
    ) -> (Self, LightBuffers) {
        let point_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (MAX_POINT_LIGHTS * size_of::<GpuPointLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let spot_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (MAX_SPOT_LIGHTS * size_of::<GpuSpotLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let area_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (MAX_AREA_LIGHTS * size_of::<GpuAreaLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let sky_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (MAX_SKY_LIGHTS * size_of::<GpuSkyLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let counts_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: size_of::<LightCounts>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadowed_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: size_of::<ShadowedLights>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (sky_view_id, aerial_perspective_id, sky_panorama_id) = crate::pass::sky::alloc_luts(graph);
        let (cloud_shadow_id, cloud_shadow_params_id) = crate::pass::clouds::alloc_shadow(graph);
        let buffers = LightBuffers {
            point_buffer_id,
            spot_buffer_id,
            area_buffer_id,
            sky_buffer_id,
            counts_buffer_id,
            shadowed_buffer_id,
            sky_view_id,
            aerial_perspective_id,
            sky_panorama_id,
            cloud_shadow_id,
            cloud_shadow_params_id,
        };

        let pass = Self {
            node_id: None,
            emissive_rects: HashMap::new(),
            emissive_means: HashMap::new(),
            emissive_lights,
            emissive_fades: HashMap::new(),
            debug_flags,
            shadow_casters,
            shadow_slots: ShadowSlots::default(),
            exposure,
            buffers: LightBuffers {
                point_buffer_id,
                spot_buffer_id,
                area_buffer_id,
                sky_buffer_id,
                counts_buffer_id,
                shadowed_buffer_id,
                sky_view_id,
                aerial_perspective_id,
                sky_panorama_id,
                cloud_shadow_id,
                cloud_shadow_params_id,
            },
        };

        (pass, buffers)
    }
}

impl PassDesc for LightUploadPass {
    fn name(&self) -> &'static str {
        "light_upload"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![
            self.buffers.point_buffer_id,
            self.buffers.spot_buffer_id,
            self.buffers.area_buffer_id,
            self.buffers.sky_buffer_id,
            self.buffers.counts_buffer_id,
            self.buffers.shadowed_buffer_id,
        ]
    }
}

impl LightUploadPass {
    /// One one-sided area light per flat emissive mesh, most important first: flux over squared
    /// distance from `eye` plus 1, as for shadow slots (by flux alone, Osaka's brightest 32 of 187
    /// were far billboards rather than the signs lighting the street). Luminance is the mesh's
    /// emissive factor × strength × its emissive texture's mean, the same nits `gbuffer` writes.
    fn emissive_lights(&mut self, world: &World, eye: ultraviolet::Vec3) -> Vec<(EntityKey, AreaLight)> {
        let meshes = world.get_entity_handles::<Mesh>();
        let live: HashSet<EntityKey> = meshes.iter().map(|h| h.id).collect();
        self.emissive_rects.retain(|key, _| live.contains(key));

        let mut lights: Vec<(f32, EntityKey, AreaLight)> = Vec::new();
        for handle in &meshes {
            let mesh = handle.entity;
            let factors = &mesh.material;
            if factors.emissive_strength <= 0.0 || factors.emissive.iter().all(|&c| c <= 0.0) {
                continue;
            }
            let Some(rect) = *self.emissive_rects.entry(handle.id).or_insert_with(|| emissive::fit(mesh)) else {
                continue;
            };
            let mean = mesh.emissive_texture.as_ref().map_or([1.0; 3], |t| {
                *self.emissive_means.entry(t.id()).or_insert_with(|| {
                    let [r, g, b, _] = t.mean(true);
                    [r, g, b]
                })
            });
            let radiance: [f32; 3] = std::array::from_fn(|c| factors.emissive[c] * factors.emissive_strength * mean[c]);
            let intensity = radiance.iter().copied().fold(0.0, f32::max);
            let rect = rect.transformed(crate::origin::mat4(mesh.transform));
            let flux = std::f32::consts::PI * intensity * rect.area();
            if flux < MIN_EMISSIVE_FLUX {
                continue;
            }
            let distance_sq = (rect.center - eye).mag_sq();
            lights.push((
                flux / (distance_sq + 1.0),
                handle.id,
                AreaLight {
                    position: rect.center,
                    right: rect.right,
                    up: rect.up,
                    color: radiance.map(|c| c / intensity).into(),
                    intensity,
                    two_sided: false,
                },
            ));
        }
        lights.sort_by(|a, b| b.0.total_cmp(&a.0));
        lights.into_iter().map(|(_, key, light)| (key, light)).collect()
    }
}

/// Moves each shown emissive light's fade toward 1 while it ranks in the top `slots` of `ranked`
/// (most important first) and toward 0 otherwise, by `step`; one leaving keeps its slot until it
/// has faded out, and a newcomer takes a free slot. Lights no longer in `ranked` go at once, and so
/// does the faintest beyond `slots`; with none shown before (the first frame, or after a toggle) the
/// top ones start fully in, so a still frame isn't dim.
fn fade_emissive<K: Copy + Eq + std::hash::Hash>(fades: &mut HashMap<K, f32>, ranked: &[K], slots: usize, step: f32) {
    let top = &ranked[..slots.min(ranked.len())];
    let first = fades.is_empty();
    let present: HashSet<K> = ranked.iter().copied().collect();
    fades.retain(|key, fade| {
        *fade = if top.contains(key) { (*fade + step).min(1.0) } else { *fade - step };
        *fade > 0.0 && present.contains(key)
    });
    while fades.len() > slots {
        let faintest = *fades.iter().min_by(|a, b| a.1.total_cmp(b.1)).expect("more fades than slots").0;
        fades.remove(&faintest);
    }
    for key in top {
        if fades.len() >= slots {
            break;
        }
        fades.entry(*key).or_insert(if first { 1.0 } else { step.min(1.0) });
    }
}

impl Pass for LightUploadPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let camera = crate::camera::active(world);
        let Some(camera) = camera else {
            return;
        };
        let view = camera.view_matrix_at(ctx.origin.offset);
        let exposure = camera_exposure(world, camera, &self.exposure);

        let to_vs = |p: ultraviolet::Vec3| -> [f32; 3] {
            let p = ctx.origin.point(crate::origin::dvec3(p));
            let v = view * Vec4::new(p.x, p.y, p.z, 1.0);
            [v.x, v.y, v.z]
        };

        let dir_to_vs = |d: ultraviolet::Vec3| -> [f32; 3] {
            let v = view * Vec4::new(d.x, d.y, d.z, 0.0);
            [v.x, v.y, v.z]
        };

        let eye = crate::origin::vec3(camera.eye);
        let points = nearest(world.get_entity_handles::<PointLight>(), eye, MAX_POINT_LIGHTS, |l| (l.position, l.radius));
        let spots = nearest(world.get_entity_handles::<SpotLight>(), eye, MAX_SPOT_LIGHTS, |l| (l.position, l.radius));
        let (mut area_ids, mut areas): (Vec<u64>, Vec<AreaLight>) = world
            .get_entity_handles::<AreaLight>()
            .into_iter()
            .take(MAX_AREA_LIGHTS)
            .map(|h| (light_id(h.id), AreaLight { ..*h.entity }))
            .unzip();
        let (emissive_lights, shadows, mask_lights, max_shadowed, max_emissive) = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            (flags.emissive_lights, flags.shadows, flags.shadow_mask_lights, flags.max_shadowed_lights, flags.max_emissive_lights)
        };
        let scene_areas = areas.len();
        let free = if emissive_lights { (MAX_AREA_LIGHTS - areas.len()).min(max_emissive) } else { 0 };
        let ranked = if free > 0 { self.emissive_lights(world, crate::origin::vec3(camera.eye)) } else { Vec::new() };
        let keys: Vec<EntityKey> = ranked.iter().map(|(key, _)| *key).collect();
        fade_emissive(&mut self.emissive_fades, &keys, free, camera.frame_time / EMISSIVE_FADE_TIME);
        for (key, mut light) in ranked {
            if let Some(&fade) = self.emissive_fades.get(&key) {
                light.intensity *= fade * fade * (3.0 - 2.0 * fade);
                areas.push(light);
                area_ids.push(light_id(key));
            }
        }
        *self.emissive_lights.write().expect("emissive lights poisoned") = self.emissive_fades.keys().copied().collect();

        let mut point_lights: Vec<GpuPointLight> = points
            .iter()
            .map(|&(_, l)| GpuPointLight {
                position_vs: to_vs(l.position),
                radius: l.radius,
                color: l.color.into(),
                intensity: l.intensity,
                source_radius: l.source_radius,
                shadow_slot: SHADOW_SLOT_NONE,
                cull_range: cull_range(l.intensity, l.radius, exposure),
                _pad: 0.0,
            })
            .collect();

        let mut spot_lights: Vec<GpuSpotLight> = spots
            .iter()
            .map(|&(_, l)| GpuSpotLight {
                position_vs: to_vs(l.position),
                radius: l.radius,
                direction_vs: dir_to_vs(l.direction),
                inner_cos: l.inner_angle.cos(),
                color: l.color.into(),
                outer_cos: l.outer_angle.cos(),
                intensity: l.intensity,
                source_radius: l.source_radius,
                shadow_slot: SHADOW_SLOT_NONE,
                cull_range: cull_range(l.intensity, l.radius, exposure),
            })
            .collect();

        let to_gpu = |(i, l): (usize, &AreaLight)| {
            let emissive = i >= scene_areas;
            GpuAreaLight {
                position_vs: to_vs(l.position),
                intensity: l.intensity,
                right_vs: dir_to_vs(l.right),
                flags: if l.two_sided { AREA_TWO_SIDED } else { 0 } | if emissive { AREA_EMISSIVE } else { 0 },
                up_vs: dir_to_vs(l.up),
                shadow_slot: SHADOW_SLOT_NONE,
                color: l.color.into(),
                range: if emissive { area_range(l) } else { f32::MAX },
            }
        };
        let mut area_lights: Vec<GpuAreaLight> = areas.iter().enumerate().map(to_gpu).collect();

        // The lights most likely to matter on screen: flux over squared distance to the camera.
        let candidate = |kind: u32, i: usize, id: u64, position: ultraviolet::Vec3, origin, range: f32, flux: f32, half_size, spot, front| {
            let distance = (position - eye).mag();
            ShadowCandidate {
                score: flux / (distance * distance + 1.0),
                entry: kind << 16 | i as u32,
                id,
                origin,
                range,
                spot,
                half_size,
                front,
            }
        };
        let four_pi = 4.0 * std::f32::consts::PI;
        let mut candidates: Vec<ShadowCandidate> = points
            .iter()
            .enumerate()
            .map(|(i, &(id, l))| {
                candidate(SHADOW_KIND_POINT, i, id, l.position, l.position, l.radius, four_pi * l.intensity, l.source_radius, None, None)
            })
            .chain(spots.iter().enumerate().map(|(i, &(id, l))| {
                let spot = (l.outer_angle <= MAX_SPOT_SHADOW_ANGLE).then(|| SpotShadow {
                    direction: l.direction.normalized(),
                    tan_half_fov: (l.outer_angle + SPOT_SHADOW_MARGIN).tan(),
                });
                let flux = four_pi * l.intensity;
                candidate(SHADOW_KIND_SPOT, i, id, l.position, l.position, l.radius, flux, l.source_radius, spot, None)
            }))
            .chain(areas.iter().enumerate().map(|(i, l)| {
                let sides = if l.two_sided { 2.0 } else { 1.0 };
                let area = 4.0 * l.right.mag() * l.up.mag();
                let flux = sides * std::f32::consts::PI * l.intensity * area;
                let range = area_range(l);
                // One-sided lights shadow from just in front, so their own emitter mesh isn't a caster.
                let front = (!l.two_sided).then(|| l.right.cross(l.up).normalized());
                let origin = l.position + front.unwrap_or_default() * AREA_SHADOW_OFFSET;
                let half_size = l.right.mag().max(l.up.mag());
                candidate(SHADOW_KIND_AREA, i, area_ids[i], l.position, origin, range, flux, half_size, None, front)
            }))
            .filter(|c| c.score > 0.0)
            .collect();
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        candidates.truncate(if shadows { max_shadowed } else { 0 });

        let slots = self.shadow_slots.update(&candidates);
        let mut count = 0;
        let mut ranked = Vec::new();
        for (slot, caster) in slots.iter().enumerate() {
            let Some(caster) = caster else { continue };
            let index = (caster.entry & 0xffff) as usize;
            let slot_id = slot as u32;
            match caster.entry >> 16 {
                SHADOW_KIND_POINT => point_lights[index].shadow_slot = slot_id,
                SHADOW_KIND_SPOT => spot_lights[index].shadow_slot = slot_id,
                _ => area_lights[index].shadow_slot = slot_id,
            }
            count = slot_id + 1;
            ranked.push((caster.rank, slot_id));
        }
        ranked.sort_unstable();
        let shadowed = ShadowedLights::new(count, ranked.into_iter().map(|(_, slot)| slot), mask_lights);
        *self.shadow_casters.lock().expect("shadow_casters poisoned") = slots;

        let aerosols = crate::environment::aerosols(world);
        let sky_lights: Vec<GpuSkyLight> = crate::environment::sky_lights(world)
            .iter()
            .take(MAX_SKY_LIGHTS)
            .map(|l| GpuSkyLight {
                direction_vs: dir_to_vs(l.direction.normalized()),
                intensity: l.intensity,
                color: crate::atmosphere::ground_color(l.color, l.direction.normalized(), aerosols).into(),
                _pad: 0.0,
            })
            .collect();

        let counts = LightCounts {
            num_point: point_lights.len() as u32,
            num_spot: spot_lights.len() as u32,
            num_area: area_lights.len() as u32,
            num_sky: sky_lights.len() as u32,
        };

        if !point_lights.is_empty() {
            ctx.buffers[&self.buffers.point_buffer_id].write(queue, bytemuck::cast_slice(&point_lights),
            );
        }

        if !spot_lights.is_empty() {
            ctx.buffers[&self.buffers.spot_buffer_id].write(queue, bytemuck::cast_slice(&spot_lights),
            );
        }

        if !area_lights.is_empty() {
            ctx.buffers[&self.buffers.area_buffer_id].write(queue, bytemuck::cast_slice(&area_lights),
            );
        }

        if !sky_lights.is_empty() {
            ctx.buffers[&self.buffers.sky_buffer_id].write(queue, bytemuck::cast_slice(&sky_lights),
            );
        }

        ctx.buffers[&self.buffers.counts_buffer_id].write(queue, bytemuck::bytes_of(&counts),
        );
        ctx.buffers[&self.buffers.shadowed_buffer_id].write(queue, bytemuck::bytes_of(&shadowed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_lights_within_reach_are_uploaded() {
        let mut world = World::default();
        let light = |x: f32, radius: f32| PointLight { position: ultraviolet::Vec3::new(x, 0.0, 0.0), color: ultraviolet::Vec3::one(), intensity: 1.0, radius, source_radius: 0.0 };
        for (x, radius) in [(900.0, 10.0), (5.0, 10.0), (1200.0, 300.0), (1500.0, 10.0), (50.0, 10.0)] {
            world.add_entity(light(x, radius));
        }
        let picked = |max| nearest(world.get_entity_handles::<PointLight>(), ultraviolet::Vec3::zero(), max, |l: &PointLight| (l.position, l.radius));
        let xs: Vec<f32> = picked(8).iter().map(|(_, l)| l.position.x).collect();
        assert_eq!(xs, [5.0, 50.0, 900.0, 1200.0], "nearest first; one whose range reaches back within 1 km stays");
        assert_eq!(picked(2).len(), 2);
    }

    #[test]
    fn emissive_lights_swap_through_a_fade() {
        let mut fades = HashMap::new();
        fade_emissive(&mut fades, &[1, 2, 3], 2, 0.5);
        assert_eq!(fades, HashMap::from([(1, 1.0), (2, 1.0)]));
        // 3 overtakes 2: 2 fades out over two steps, holding its slot, then 3 fades in.
        fade_emissive(&mut fades, &[1, 3, 2], 2, 0.5);
        assert_eq!(fades, HashMap::from([(1, 1.0), (2, 0.5)]));
        fade_emissive(&mut fades, &[1, 3, 2], 2, 0.5);
        assert_eq!(fades, HashMap::from([(1, 1.0), (3, 0.5)]));
        fade_emissive(&mut fades, &[1, 3, 2], 2, 0.5);
        assert_eq!(fades, HashMap::from([(1, 1.0), (3, 1.0)]));
        // Fewer slots drop the faintest at once; a vanished light goes at once.
        fade_emissive(&mut fades, &[3], 1, 0.5);
        assert_eq!(fades, HashMap::from([(3, 1.0)]));
    }
}
