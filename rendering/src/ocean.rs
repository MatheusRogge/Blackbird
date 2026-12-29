//! The scene's sea: an `Ocean` entity whose waves come from the wind (`pass::ocean_sim`) and are
//! drawn by `pass::water`. Here: the wave spectrum's shape, and which grid tiles draw the surface.

use engine_core::{entity::Entity, world::World};
use ultraviolet::{DVec3, Vec3};

use crate::{bounds::Aabb, bounds::Frustum, origin::RenderOrigin, terrain::Terrain};

/// Most `Ocean::calm` areas that apply. Mirrors `MAX_CALM_AREAS` in `wgsl/ocean.wgsl`.
pub const MAX_CALM_AREAS: usize = 8;
/// Metres each cascade's patch of waves spans before it repeats, unrelated so the repeats don't line up.
pub(crate) const CASCADE_LENGTHS: [f32; 4] = [512.0, 61.0, 9.0, 1.9];
/// Each cascade hands over to the next at the wave that fits this many times in the next's patch.
const HANDOVER_WAVES: f32 = 6.0;
/// Quads along each side of a tile. Mirrors `OCEAN_TILE_QUADS` in `wgsl/ocean.wgsl`.
pub(crate) const TILE_QUADS: u32 = 32;
/// A tile is drawn, not its parent, up to this many of its sides from the camera. Mirrors
/// `OCEAN_TILE_RANGE` in the WGSL.
const TILE_RANGE: f32 = 4.0;
/// Metres to which the surface is drawn, at least: past the horizon from anywhere near the sea.
const VIEW_DISTANCE: f32 = 128_000.0;
/// Metres: `OCEAN_EARTH_RADIUS` in the WGSL, which lowers the sea by the distance² over twice this.
const EARTH_RADIUS: f64 = 6.36e6;
/// Most tiles drawn; the rest of a frame's (there are at most a few hundred) would be left out.
pub(crate) const MAX_TILES: usize = 2048;

/// Metres of a cell of the foam's pattern along and across the wind, and the cells after which it
/// repeats. Mirrored in the WGSL.
const FOAM_CELL: [f64; 2] = [1.0, 0.5];
const FOAM_PERIOD: f64 = 32.0;
/// Share of the foam that goes every second.
const FOAM_DECAY: f32 = 0.4;

/// Metres of water past which the shore map tells no difference. Mirrored in the WGSL.
const SHORE_DEPTH: f64 = 25.0;
/// Most texels along each side of the shore map.
const SHORE_SIZE: u32 = 512;
/// How high (significant height) a sea a metre of water carries: waves break at about 0.78 of the
/// depth, and the highest are nearly twice the significant height.
const CARRIED_HEIGHT: f32 = 0.45;

const GRAVITY: f32 = 9.81;

/// A level sea to the horizon. The first one in the world applies.
#[derive(Clone, Debug, PartialEq)]
pub struct Ocean {
    /// World height (m) of the still water.
    pub sea_level: f32,
    /// m/s, and degrees from world +X toward +Z it blows toward; `None` takes the weather's
    /// (steady, without its gusts), so the sea rises with a storm.
    pub wind_speed: Option<f32>,
    pub wind_direction: Option<f32>,
    /// Metres of open water the wind has blown over: more makes higher, longer waves.
    pub fetch: f32,
    /// 0..1: how far the long waves line up into parallel crests, as swell from afar does.
    pub swell: f32,
    /// Metres (significant height) of the swell that arrives from storms far off, whatever the wind
    /// here; with the wind's own waves it makes the surf where a terrain meets the sea.
    pub swell_height: f32,
    /// Degrees from world +X toward +Z it runs toward; `None`: in from the terrain's open side.
    pub swell_direction: Option<f32>,
    /// How much crests sharpen: 0 = round, 1 = natural; much more folds the surface through itself.
    pub choppiness: f32,
    /// Metres one sees through the water: about 5 in a murky harbour, 20 off a temperate coast, 60
    /// in the tropics.
    pub visibility: f32,
    /// Sheltered water. Where areas overlap the calmest wins; the first `MAX_CALM_AREAS` apply.
    pub calm: Vec<CalmArea>,
}

/// A circle of water whose waves are lower than the open sea's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalmArea {
    /// World x and z.
    pub center: [f64; 2],
    /// Metres; the waves grow back to full over its outer third.
    pub radius: f32,
    /// Share of the open sea's wave height left inside: 0 is a mirror.
    pub waves: f32,
}

impl Default for Ocean {
    fn default() -> Self {
        Self { sea_level: 0.0, wind_speed: None, wind_direction: None, fetch: 100_000.0, swell: 0.2, swell_height: 1.2, swell_direction: None, choppiness: 1.0, visibility: 40.0, calm: Vec::new() }
    }
}

impl Entity for Ocean {
    fn tick(&mut self, _delta: f32) {}
}

pub(crate) fn active(world: &World) -> Option<&Ocean> {
    world.get_entities::<Ocean>().first().copied()
}

/// Per metre: what water seen through for `CLEAR_SIGHT` metres takes out of the light (red first), and
/// in w what it scatters away.
const EXTINCTION: [f32; 4] = [0.35, 0.07, 0.03, 0.12];
const CLEAR_SIGHT: f32 = 20.0;

/// `EXTINCTION` of water one sees `visibility` metres through.
pub(crate) fn extinction(visibility: f32) -> [f32; 4] {
    EXTINCTION.map(|e| e * CLEAR_SIGHT / visibility.max(0.1))
}

/// Wind (m/s) without a `Weather` or a value of the ocean's own.
const DEFAULT_WIND: f32 = 8.0;

/// Seconds in which the sea comes most (63 %) of the way to a stronger wind, and to a weaker one: it
/// builds up sooner than it calms. Far quicker than the hours it takes outdoors, as the weather is.
const RISE: f32 = 20.0;
const SETTLE: f32 = 60.0;

/// The weather's wind as far as the sea has followed it: waves outlast the wind that raised them.
#[derive(Default)]
pub(crate) struct SeaWind {
    /// m/s along world x and z, or `None` before the first frame, which starts at the wind's.
    velocity: Option<[f32; 2]>,
}

impl SeaWind {
    /// Moves on by `elapsed` seconds toward the weather's `wind` (`environment::mean_wind`) and
    /// returns what the waves feel in the same form.
    pub fn follow(&mut self, wind: Option<(f32, f32)>, elapsed: f32) -> Option<(f32, f32)> {
        let Some((speed, degrees)) = wind else {
            self.velocity = None;
            return None;
        };
        let (sin, cos) = degrees.to_radians().sin_cos();
        let target = [speed * cos, speed * sin];
        let now = self.velocity.unwrap_or(target);
        let time = if speed > now[0].hypot(now[1]) { RISE } else { SETTLE };
        let t = 1.0 - (-elapsed.max(0.0) / time).exp();
        let mut next = [now[0] + (target[0] - now[0]) * t, now[1] + (target[1] - now[1]) * t];
        // Arrived, so the spectrum isn't rebuilt forever.
        if (target[0] - next[0]).hypot(target[1] - next[1]) < 0.01 {
            next = target;
        }
        self.velocity = Some(next);
        if next == target { wind } else { Some((next[0].hypot(next[1]), next[1].atan2(next[0]).to_degrees())) }
    }
}

/// What of an ocean's waves the GPU's spectrum depends on: a change rebuilds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spectrum {
    /// Toward which the wind blows, world x and z.
    pub direction: [f32; 2],
    /// JONSWAP's peak angular frequency (rad/s) and Phillips constant.
    pub peak: f32,
    pub alpha: f32,
    pub swell: f32,
    /// The swell from afar: toward which it runs, its height (m) and angular frequency.
    pub far: [f32; 4],
    /// Texels along each side of a cascade, and how many cascades.
    pub size: u32,
    pub cascades: u32,
}

impl Spectrum {
    /// `weather`: the wind of `SeaWind::follow`, which the ocean's own replaces. `coast`: toward which
    /// the swell runs in to the shore, if there is one.
    pub fn new(ocean: &Ocean, weather: Option<(f32, f32)>, coast: Option<[f32; 2]>, detail: WaterDetail) -> Self {
        let speed = ocean.wind_speed.or(weather.map(|w| w.0)).unwrap_or(DEFAULT_WIND).max(0.1);
        let direction = ocean.wind_direction.or(weather.map(|w| w.1)).unwrap_or(0.0).to_radians();
        let fetch = ocean.fetch.max(1.0);
        // Hasselmann 1973, no longer than the waves of a sea the wind has nothing left to give
        // (Pierson-Moskowitz), which light winds reach in any fetch.
        let peak = (22.0 * (GRAVITY * GRAVITY / (speed * fetch)).cbrt()).max(0.855 * GRAVITY / speed);
        let alpha = (0.076 * (speed * speed / (fetch * GRAVITY)).powf(0.22)).max(0.0081);
        let wind = [direction.cos(), direction.sin()];
        let own = ocean.swell_direction.map(|d| [d.to_radians().cos(), d.to_radians().sin()]);
        let toward = own.or(coast).unwrap_or(wind);
        let far = [toward[0], toward[1], ocean.swell_height.max(0.0), std::f32::consts::TAU / crate::surf::period(ocean.swell_height)];
        Self { direction: wind, far, peak, alpha, swell: ocean.swell.clamp(0.0, 1.0), size: detail.size, cascades: detail.cascades }
    }

    /// The wavenumbers (rad/m) cascade `c` holds.
    pub fn band(&self, c: usize) -> [f32; 2] {
        let handover = |c: usize| HANDOVER_WAVES * std::f32::consts::TAU / CASCADE_LENGTHS[c];
        let low = if c == 0 { 0.0 } else { handover(c) };
        // Short of the grid's own limit, where waves have barely two texels each.
        let limit = 0.8 * std::f32::consts::PI * self.size as f32 / CASCADE_LENGTHS[c];
        [low, if c + 1 < self.cascades as usize { handover(c + 1).min(limit) } else { limit }]
    }

    /// Mean height (m) of the highest third of the waves: 4 × the spectrum's standard deviation.
    pub fn significant_height(&self) -> f32 {
        self.wind_height().hypot(self.far[2])
    }

    fn wind_height(&self) -> f32 {
        // ∫ α g² ω⁻⁵ exp(−1.25 (ωp/ω)⁴) = α g² / (5 ωp⁴), and JONSWAP's peak adds about half.
        4.0 * (1.5 * self.alpha * GRAVITY * GRAVITY / (5.0 * self.peak.powi(4))).sqrt()
    }

    /// Per cascade, the share of its waves each metre of water carries: small ones reach the shore.
    pub fn carried(&self) -> [f32; 4] {
        let height = self.significant_height().max(0.01);
        std::array::from_fn(|c| {
            // Waves this long, the cascade's longest, are hardly ever higher than a tenth of it.
            let highest = if c == 0 { height } else { height.min(0.1 * CASCADE_LENGTHS[c] / HANDOVER_WAVES) };
            CARRIED_HEIGHT / highest
        })
    }

    /// Mean squared slope of the ripples finer than the finest cascade, down to those the water's
    /// own surface tension smooths out.
    pub fn unresolved_slope(&self) -> f32 {
        let finest = self.band(self.cascades as usize - 1)[1];
        self.alpha * 0.5 * (370.0 / finest).ln().max(0.0)
    }

    /// How far squeezed (0..1) the surface starts to foam: less in the longer waves of a strong wind,
    /// whose whitecaps spread far faster (~ speed^3.4, Monahan 1980) than its waves steepen.
    pub fn foam_from(&self) -> f32 {
        (0.3 * (self.peak / 1.09).powf(1.2)).max(0.12)
    }
}

/// `RenderDebugFlags::water_detail` as what it stands for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WaterDetail {
    pub size: u32,
    pub cascades: u32,
    /// Metres between the finest tiles' vertices.
    pub cell: f32,
}

impl WaterDetail {
    pub fn new(level: u32) -> Self {
        let (size, cascades, cell) = match level {
            0 => (128, 2, 1.0),
            1 => (128, 3, 0.5),
            2 => (256, 3, 0.25),
            _ => (256, 4, 0.25),
        };
        Self { size, cascades, cell }
    }
}

/// The tiles that draw a sea at `sea_level` seen from `eye`: x and z of each one's corner relative
/// to the render origin, metres between its vertices, 0. A quadtree on a world grid, finer toward
/// the camera; `reach` is how far (m) waves move the surface, and `frustum` takes origin-relative
/// positions.
pub(crate) fn tiles(eye: DVec3, origin: &RenderOrigin, sea_level: f32, cell: f32, reach: f32, frustum: &Frustum) -> Vec<[f32; 4]> {
    let mut side = f64::from(cell * TILE_QUADS as f32);
    while side * f64::from(TILE_RANGE) < f64::from(VIEW_DISTANCE) {
        side *= 2.0;
    }
    let mut out = Vec::new();
    let reach_tiles = TILE_RANGE.ceil() as i64;
    let (cx, cz) = ((eye.x / side).floor() as i64, (eye.z / side).floor() as i64);
    let view = View { eye, origin, sea_level, finest: f64::from(cell * TILE_QUADS as f32), reach, frustum };
    for z in cz - reach_tiles..=cz + reach_tiles {
        for x in cx - reach_tiles..=cx + reach_tiles {
            view.add([x as f64 * side, z as f64 * side], side, &mut out);
        }
    }
    out.truncate(MAX_TILES);
    out
}

struct View<'a> {
    eye: DVec3,
    origin: &'a RenderOrigin,
    sea_level: f32,
    finest: f64,
    reach: f32,
    frustum: &'a Frustum,
}

impl View<'_> {
    fn add(&self, corner: [f64; 2], side: f64, out: &mut Vec<[f32; 4]>) {
        let min = self.origin.point(DVec3::new(corner[0], f64::from(self.sea_level), corner[1]));
        let farthest = self.distance(corner, side) + side * std::f64::consts::SQRT_2;
        let sunk = Vec3::new(0.0, (farthest * farthest / (2.0 * EARTH_RADIUS)) as f32, 0.0);
        let bounds = Aabb { min: min - Vec3::broadcast(self.reach) - sunk, max: min + Vec3::new(side as f32, 0.0, side as f32) + Vec3::broadcast(self.reach) };
        if self.frustum.excludes(&bounds) {
            return;
        }
        // The next finer level reaches this far; past it, its vertices already lie on this one's.
        if side > self.finest && self.distance(corner, side) < 0.5 * side * f64::from(TILE_RANGE) {
            let half = 0.5 * side;
            for (x, z) in [(0.0, 0.0), (half, 0.0), (0.0, half), (half, half)] {
                self.add([corner[0] + x, corner[1] + z], half, out);
            }
        } else {
            out.push([min.x, min.z, (side / f64::from(TILE_QUADS)) as f32, 0.0]);
        }
    }

    /// From the camera to the nearest point of the still tile.
    fn distance(&self, corner: [f64; 2], side: f64) -> f64 {
        let away = |eye: f64, low: f64| (low - eye).max(eye - (low + side)).max(0.0);
        let (x, y, z) = (away(self.eye.x, corner[0]), self.eye.y - f64::from(self.sea_level), away(self.eye.z, corner[1]));
        (x * x + y * y + z * z).sqrt()
    }
}

/// How deep the water over `terrain` is: the map's width and height, and its texels, the square root of
/// the share of `SHORE_DEPTH` (0 on land), the first and last ones on the terrain's edges.
pub(crate) fn shore_map(terrain: &Terrain, sea_level: f32) -> ([u32; 2], Vec<u8>) {
    let field = &terrain.heightfield;
    let size = [field.columns, field.rows].map(|n| n.clamp(2, SHORE_SIZE));
    let along = |i: u32, size: u32, samples: u32| f64::from(i) / f64::from(size - 1) * f64::from(samples - 1);
    let texels = (0..size[1])
        .flat_map(|z| (0..size[0]).map(move |x| (x, z)))
        .map(|(x, z)| {
            let ground = terrain.origin.y + field.sample(along(x, size[0], field.columns), along(z, size[1], field.rows));
            ((f64::from(sea_level) - ground).clamp(0.0, SHORE_DEPTH) / SHORE_DEPTH).sqrt() * 255.0
        })
        .map(|root| root.round() as u8)
        .collect();
    (size, texels)
}

/// `OceanParams::shore` for a map of `size` texels over `terrain`.
pub(crate) fn shore_uv(terrain: &Terrain, size: [u32; 2], origin: &RenderOrigin) -> [f32; 4] {
    let axis = |size: u32, start: f64, length: f64| {
        let scale = f64::from(size - 1) / f64::from(size) / length;
        [scale as f32, (-start * scale + 0.5 / f64::from(size)) as f32]
    };
    let x = axis(size[0], terrain.origin.x - origin.offset.x, terrain.size[0]);
    let z = axis(size[1], terrain.origin.z - origin.offset.z, terrain.size[1]);
    [x[0], z[0], x[1], z[1]]
}

/// Mirrors `OCEAN_TURN`: the angle (cosine, sine) of the long waves' second patch to the first.
const TURN: [f64; 2] = [0.968912, 0.247404];

/// `origin_uv` for the second patch.
pub(crate) fn turned_origin_uv(origin: &RenderOrigin, length: f32) -> [f32; 2] {
    let (x, z) = (origin.offset.x, origin.offset.z);
    [x * TURN[0] - z * TURN[1], x * TURN[1] + z * TURN[0]].map(|v| (v / f64::from(length)).rem_euclid(1.0) as f32)
}

/// Where a cascade's patch starts under the render origin, in patches: added to an origin-relative
/// position over the patch's length, it leaves the waves in place when the origin moves.
pub(crate) fn origin_uv(origin: &RenderOrigin, length: f32) -> [f32; 2] {
    let uv = |v: f64| (v / f64::from(length)).rem_euclid(1.0) as f32;
    [uv(origin.offset.x), uv(origin.offset.z)]
}

/// `(x, z)` in cells of the foam's pattern along and across the wind.
fn foam_cells(x: f64, z: f64, wind: [f32; 2]) -> [f64; 2] {
    let wind = wind.map(f64::from);
    [(x * wind[0] + z * wind[1]) / FOAM_CELL[0], (z * wind[0] - x * wind[1]) / FOAM_CELL[1]]
}

/// Where the foam's pattern lies. It turns with the wind about the camera: about the world's origin
/// a slow turn would drag it across the water.
#[derive(Default)]
pub(crate) struct FoamPattern {
    wind: Option<[f32; 2]>,
    shift: [f64; 2],
}

impl FoamPattern {
    /// `origin_uv` for the pattern, in its cells along and across the wind.
    pub fn origin(&mut self, origin: &RenderOrigin, eye: DVec3, wind: [f32; 2]) -> [f32; 2] {
        if let Some(before) = self.wind.replace(wind)
            && before != wind
        {
            let (old, new) = (foam_cells(eye.x, eye.z, before), foam_cells(eye.x, eye.z, wind));
            for (shift, (old, new)) in self.shift.iter_mut().zip(old.into_iter().zip(new)) {
                *shift = (*shift + old - new).rem_euclid(FOAM_PERIOD);
            }
        }
        let cells = foam_cells(origin.offset.x, origin.offset.z, wind);
        [cells[0] + self.shift[0], cells[1] + self.shift[1]].map(|c| c.rem_euclid(FOAM_PERIOD) as f32)
    }
}

/// The share of the foam left after `elapsed` seconds.
pub(crate) fn foam_left(elapsed: f32) -> f32 {
    (-FOAM_DECAY * elapsed.max(0.0)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A view that sees everything.
    fn everywhere() -> Frustum {
        let zero = ultraviolet::Vec4::zero();
        Frustum::new(ultraviolet::Mat4::new(zero, zero, zero, ultraviolet::Vec4::new(0.0, 0.0, 0.5, 1.0)))
    }

    #[test]
    fn tiles_cover_the_sea_once_and_neighbours_differ_by_one_level() {
        let origin = RenderOrigin { offset: DVec3::new(1024.0, 0.0, -512.0), generation: 1 };
        let eye = DVec3::new(1200.3, 6.0, -700.9);
        let tiles = tiles(eye, &origin, 0.0, 0.25, 2.0, &everywhere());
        assert!(tiles.len() < MAX_TILES, "{} tiles", tiles.len());
        let at = |x: f32, z: f32| {
            let mut found = tiles.iter().filter(|t| {
                let side = t[2] * TILE_QUADS as f32;
                x >= t[0] && x < t[0] + side && z >= t[1] && z < t[1] + side
            });
            let tile = found.next().unwrap_or_else(|| panic!("no tile at {x}, {z}"));
            assert!(found.next().is_none(), "two tiles at {x}, {z}");
            tile[2]
        };
        let eye = origin.point(eye);
        assert_eq!(at(eye.x, eye.z), 0.25);
        for t in &tiles {
            let side = t[2] * TILE_QUADS as f32;
            for (x, z) in [(t[0] - 0.01, t[1] + 0.5 * side), (t[0] + side + 0.01, t[1] + 0.5 * side)] {
                if (x - eye.x).hypot(z - eye.z) < 20_000.0 {
                    let ratio = at(x, z) / t[2];
                    assert!((0.5..=2.0).contains(&ratio), "{} beside {}", at(x, z), t[2]);
                }
            }
        }
    }

    /// `vs_water`'s morph: how far a tile's vertices at `(x, z)` have moved to the next level's.
    fn morph(eye: Vec3, x: f32, z: f32, cell: f32) -> f32 {
        const START: f32 = 0.86;
        const LENGTH: f32 = 0.13;
        let away = (Vec3::new(x, 0.0, z) - eye).mag();
        ((away / (cell * TILE_QUADS as f32 * TILE_RANGE) - START) / LENGTH).clamp(0.0, 1.0)
    }

    #[test]
    fn tiles_of_two_levels_meet_without_cracks() {
        let origin = RenderOrigin::default();
        for eye in [Vec3::new(3.0, 5.0, 11.0), Vec3::new(-77.7, 40.0, 140.2), Vec3::new(0.0, 300.0, 0.0)] {
            let tiles = tiles(crate::origin::dvec3(eye), &origin, 0.0, 0.25, 2.0, &everywhere());
            let mut met = 0;
            for fine in &tiles {
                let side = fine[2] * TILE_QUADS as f32;
                for coarse in tiles.iter().filter(|t| t[2] == 2.0 * fine[2]) {
                    for i in 0..=TILE_QUADS {
                        let along = i as f32 * fine[2];
                        for (x, z) in [(0.0, along), (side, along), (along, 0.0), (along, side)].map(|(x, z)| (fine[0] + x, fine[1] + z)) {
                            if (coarse[0]..=coarse[0] + 2.0 * side).contains(&x) && (coarse[1]..=coarse[1] + 2.0 * side).contains(&z) {
                                assert_eq!((morph(eye, x, z, fine[2]), morph(eye, x, z, coarse[2])), (1.0, 0.0), "at {x}, {z} from {eye:?}");
                                met += 1;
                            }
                        }
                    }
                }
            }
            assert!(met > 100, "{met} shared points");
        }
    }

    #[test]
    fn waves_stay_put_when_the_origin_moves() {
        for length in CASCADE_LENGTHS {
            let at = |offset: f64| {
                let origin = RenderOrigin { offset: DVec3::new(offset, 0.0, 0.0), generation: 0 };
                let x = origin.point(DVec3::new(98_765.4, 0.0, 0.0)).x;
                (x / length + origin_uv(&origin, length)[0]).rem_euclid(1.0)
            };
            let moved = (at(98_304.0) - at(98_816.0)).abs();
            assert!(moved.min(1.0 - moved) < 1e-3, "patch of {length} m moved by {moved}");
            let turned = |offset: f64| {
                let origin = RenderOrigin { offset: DVec3::new(offset, 0.0, 0.0), generation: 0 };
                let x = origin.point(DVec3::new(98_765.4, 0.0, 0.0)).x;
                (x * TURN[1] as f32 / length + turned_origin_uv(&origin, length)[1]).rem_euclid(1.0)
            };
            let moved = (turned(98_304.0) - turned(98_816.0)).abs();
            assert!(moved.min(1.0 - moved) < 1e-3, "turned patch of {length} m moved by {moved}");
        }
    }

    #[test]
    fn the_sea_follows_the_weather_slowly_and_calms_slower_than_it_builds() {
        let after = |from: f32, to: f32, seconds: f32| {
            let mut sea = SeaWind::default();
            assert_eq!(sea.follow(Some((from, 30.0)), 0.016), Some((from, 30.0)), "starts at the wind");
            (0..(seconds * 60.0) as u32).fold(None, |_, _| sea.follow(Some((to, 30.0)), 1.0 / 60.0)).unwrap()
        };
        let (built, direction) = after(5.0, 25.0, 20.0);
        assert!((built - 17.6).abs() < 0.2 && (direction - 30.0).abs() < 0.01, "{built} {direction}");
        let (calmed, _) = after(25.0, 5.0, 20.0);
        assert!((19.0..20.0).contains(&calmed), "{calmed}");
        assert_eq!(after(5.0, 25.0, 300.0), (25.0, 30.0), "arrives");
        // A long frame, or a look away, lands where many short ones do.
        let mut sea = SeaWind::default();
        sea.follow(Some((5.0, 30.0)), 0.0);
        assert!((sea.follow(Some((25.0, 30.0)), 20.0).unwrap().0 - built).abs() < 0.05);
    }

    #[test]
    fn foam_turns_with_the_wind_about_the_camera() {
        let origin = RenderOrigin { offset: DVec3::new(4_096.0, 0.0, -512.0), generation: 0 };
        let eye = DVec3::new(4_300.0, 5.0, -700.0);
        let mut pattern = FoamPattern::default();
        let mut at_eye = |wind: [f32; 2]| {
            let start = pattern.origin(&origin, eye, wind);
            let cells = foam_cells(eye.x - origin.offset.x, eye.z - origin.offset.z, wind);
            [0, 1].map(|i| (cells[i] + f64::from(start[i])).rem_euclid(FOAM_PERIOD))
        };
        let before = at_eye([1.0, 0.0]);
        for wind in [[0.8, 0.6], [0.0, 1.0]] {
            for (a, b) in before.into_iter().zip(at_eye(wind)) {
                let moved = (a - b).abs();
                assert!(moved.min(FOAM_PERIOD - moved) < 1e-3, "moved by {moved}");
            }
        }
    }

    #[test]
    fn foam_stays_put_when_the_origin_moves() {
        let wind = [0.6f32, 0.8];
        let at = |offset: f64| {
            let origin = RenderOrigin { offset: DVec3::new(offset, 0.0, -offset), generation: 0 };
            let p = origin.point(DVec3::new(4_765.4, 0.0, -4_300.0));
            let start = FoamPattern::default().origin(&origin, DVec3::zero(), wind);
            [(p.x * wind[0] + p.z * wind[1]) / FOAM_CELL[0] as f32 + start[0], (p.z * wind[0] - p.x * wind[1]) / FOAM_CELL[1] as f32 + start[1]].map(|c| c.rem_euclid(FOAM_PERIOD as f32))
        };
        for (a, b) in at(4_096.0).into_iter().zip(at(4_608.0)) {
            let moved = (a - b).abs();
            assert!(moved.min(FOAM_PERIOD as f32 - moved) < 1e-2, "moved by {moved}");
        }
    }

    #[test]
    fn the_shore_map_holds_the_depth_where_the_terrain_is() {
        use crate::terrain::Heightfield;
        // A beach from 8 m under the terrain's origin to 4 m over it, along x.
        let heightfield = Heightfield { columns: 4, rows: 2, heights: vec![-8.0, -4.0, 0.0, 4.0, -8.0, -4.0, 0.0, 4.0] };
        let terrain = Terrain { heightfield: std::sync::Arc::new(heightfield), origin: DVec3::new(1000.0, 1.0, -50.0), size: [300.0, 100.0] };
        let (size, texels) = shore_map(&terrain, 2.0);
        assert_eq!(size, [4, 2]);
        let origin = RenderOrigin { offset: DVec3::new(512.0, 0.0, 0.0), generation: 0 };
        let uv = shore_uv(&terrain, size, &origin);
        for (x, depth) in [(1000.0, 9.0), (1100.0, 5.0), (1200.0, 1.0), (1300.0, 0.0)] {
            let p = origin.point(DVec3::new(x, 0.0, 50.0));
            let (column, row) = ((p.x * uv[0] + uv[2]) * 4.0 - 0.5, (p.z * uv[1] + uv[3]) * 2.0 - 0.5);
            assert!((column - column.round()).abs() < 1e-3 && (row - 1.0).abs() < 1e-3, "{column} {row}");
            let root = f64::from(texels[4 + column.round() as usize]) / 255.0;
            assert!((root * root * SHORE_DEPTH - depth).abs() < 0.1, "{} m at {x}", root * root * SHORE_DEPTH);
        }
    }

    #[test]
    fn a_stronger_wind_makes_a_higher_sea() {
        let height = |speed| {
            let ocean = Ocean { wind_speed: Some(speed), swell_height: 0.0, ..Ocean::default() };
            Spectrum::new(&ocean, None, None, WaterDetail::new(3)).significant_height()
        };
        assert!(height(1.0) < 0.05, "{}", height(1.0));
        // About 1.6 m by Hasselmann's fetch law: 0.0016 √(gF/U²) U²/g.
        assert!((1.2..2.2).contains(&height(10.0)), "{}", height(10.0));
        assert!(height(30.0) > 3.0 * height(10.0) * 0.8, "{}", height(30.0));
    }

    #[test]
    fn cascades_share_out_the_waves_without_gaps() {
        for level in 0..4 {
            let detail = WaterDetail::new(level);
            let spectrum = Spectrum::new(&Ocean::default(), None, None, detail);
            for c in 1..detail.cascades as usize {
                assert_eq!(spectrum.band(c - 1)[1], spectrum.band(c)[0], "detail {level}, cascade {c}");
            }
        }
    }
}
