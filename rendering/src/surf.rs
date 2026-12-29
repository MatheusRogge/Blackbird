//! Where and when the swell gets to on its way to the shore: the time it takes from the open sea to
//! every point of the terrain, which the water's shader (`wgsl/surf.wgsl`) runs its wave trains by.
//! They slow down as the water gets shallower, so their crests bunch up and turn to face the beach.

use std::{cmp::Ordering, collections::BinaryHeap, f64::consts::TAU};

use crate::terrain::Terrain;

const GRAVITY: f64 = 9.81;
/// Metres of water at which the swell slows no further, on land too: it runs up the beach at that.
const SHALLOWEST: f64 = 0.35;

pub(crate) struct SurfMap {
    /// Per texel: seconds since the crest entered, metres of water (negative on land), the waves'
    /// height against the open sea's, and their speed (m/s).
    pub texels: Vec<[f32; 4]>,
    /// Toward which the swell runs where it enters, world x and z.
    pub toward: [f32; 2],
}

/// Seconds between the crests of a swell this high (m), as long swells are the high ones; it goes
/// into `TIME_PERIOD` whole times, so the waves carry on as the clock wraps.
pub(crate) fn period(height: f32) -> f32 {
    3600.0 / (3600.0 / (3.6 + 4.0 * height.max(0.0).sqrt())).round()
}

/// The phase and group speed (m/s) of waves of `period` in water `depth` deep (Eckart 1952).
fn speeds(depth: f64, period: f64) -> [f64; 2] {
    let w = TAU / period;
    let deep = w * w * depth / GRAVITY;
    let kh = deep / deep.tanh().sqrt();
    let phase = w * depth / kh;
    [phase, phase * 0.5 * (1.0 + 2.0 * kh / (2.0 * kh).sinh())]
}

struct Front {
    time: f64,
    cell: usize,
}

impl PartialEq for Front {
    fn eq(&self, other: &Self) -> bool {
        self.time == other.time
    }
}
impl Eq for Front {}
impl PartialOrd for Front {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Front {
    fn cmp(&self, other: &Self) -> Ordering {
        other.time.total_cmp(&self.time)
    }
}

/// The surf over `terrain` on a grid of `size`, first and last cells on its edges, for a swell
/// `period` seconds long that runs toward `direction` (degrees from world +X toward +Z), or from
/// the sides of the terrain that lie open to the sea toward the others. `None` where no sea enters.
pub(crate) fn surf_map(terrain: &Terrain, size: [u32; 2], sea_level: f32, period: f32, direction: Option<f32>) -> Option<SurfMap> {
    let field = &terrain.heightfield;
    let [columns, rows] = size.map(|n| n as usize);
    let step = [terrain.size[0] / (columns - 1) as f64, terrain.size[1] / (rows - 1) as f64];
    let depth: Vec<f64> = (0..columns * rows)
        .map(|i| {
            let along = |v: usize, n: usize, samples: u32| v as f64 / (n - 1) as f64 * f64::from(samples - 1);
            f64::from(sea_level) - terrain.origin.y - field.sample(along(i % columns, columns, field.columns), along(i / columns, rows, field.rows))
        })
        .collect();
    // Edge cells under water, with the way in from there.
    let border: Vec<(usize, [f64; 2])> = (0..columns * rows)
        .filter_map(|i| {
            let (x, z) = (i % columns, i / columns);
            let inward = |v: usize, n: usize| f64::from(u8::from(v == 0)) - f64::from(u8::from(v + 1 == n));
            let way = [inward(x, columns), inward(z, rows)];
            (way != [0.0, 0.0] && depth[i] > SHALLOWEST).then_some((i, way))
        })
        .collect();
    let toward = match direction {
        Some(degrees) => [f64::from(degrees).to_radians().cos(), f64::from(degrees).to_radians().sin()],
        None => {
            let sum = border.iter().fold([0.0, 0.0], |s, (_, way)| [s[0] + way[0] * step[1], s[1] + way[1] * step[0]]);
            let length = f64::hypot(sum[0], sum[1]);
            // An island has sea all round it: one side is as good as another.
            if length > 0.1 * (terrain.size[0] + terrain.size[1]) { sum.map(|v| v / length) } else { [1.0, 0.0] }
        }
    };
    let entering: Vec<usize> = border.iter().filter(|(_, way)| way[0] * toward[0] + way[1] * toward[1] > 0.1).map(|(i, _)| *i).collect();
    if entering.is_empty() {
        return None;
    }
    let period = f64::from(period);
    let speed: Vec<[f64; 2]> = depth.iter().map(|d| speeds(d.max(SHALLOWEST), period)).collect();
    let mean = |k: usize| entering.iter().map(|&i| speed[i][k]).sum::<f64>() / entering.len() as f64;
    let (enters_at, group) = (mean(0), mean(1));

    // Fast marching (Sethian 1996): settles the cells in the order the front reaches them.
    let mut time = vec![f64::INFINITY; depth.len()];
    let mut settled = vec![false; depth.len()];
    let mut front = BinaryHeap::new();
    let ahead = |i: usize| ((i % columns) as f64 * step[0] * toward[0] + (i / columns) as f64 * step[1] * toward[1]) / enters_at;
    let first = entering.iter().map(|&i| ahead(i)).fold(f64::INFINITY, f64::min);
    for &i in &entering {
        time[i] = ahead(i) - first;
        front.push(Front { time: time[i], cell: i });
    }
    while let Some(Front { cell, .. }) = front.pop() {
        if std::mem::replace(&mut settled[cell], true) {
            continue;
        }
        let (x, z) = (cell % columns, cell / columns);
        let beside = [(x > 0).then(|| cell - 1), (x + 1 < columns).then(|| cell + 1), (z > 0).then(|| cell - columns), (z + 1 < rows).then(|| cell + columns)];
        for next in beside.into_iter().flatten().filter(|&n| !settled[n]) {
            let (x, z) = (next % columns, next / columns);
            let known = |ok: bool, at: usize| if ok && settled[at] { time[at] } else { f64::INFINITY };
            let a = known(x > 0, next.wrapping_sub(1)).min(known(x + 1 < columns, next + 1));
            let b = known(z > 0, next.wrapping_sub(columns)).min(known(z + 1 < rows, next + columns));
            let slowness = 1.0 / speed[next][0];
            let alone = (a + step[0] * slowness).min(b + step[1] * slowness);
            let [p, q] = step.map(|s| 1.0 / (s * s));
            let both = if a.is_finite() && b.is_finite() {
                let root = (p + q) * slowness * slowness - p * q * (a - b) * (a - b);
                if root >= 0.0 { (p * a + q * b + root.sqrt()) / (p + q) } else { f64::INFINITY }
            } else {
                f64::INFINITY
            };
            let at = if both >= a.max(b) { both.min(alone) } else { alone };
            if at < time[next] {
                time[next] = at;
                front.push(Front { time: at, cell: next });
            }
        }
    }
    // Where two parts of a front meet, and across the depth's own steps, the crests turn smoothly.
    for _ in 0..3 {
        let before = time.clone();
        for z in 1..rows - 1 {
            for x in 1..columns - 1 {
                let i = z * columns + x;
                time[i] = 0.5 * before[i] + 0.125 * (before[i - 1] + before[i + 1] + before[i - columns] + before[i + columns]);
            }
        }
    }

    let texels = (0..depth.len())
        .map(|i| {
            let (x, z) = (i % columns, i / columns);
            let slope = |low: usize, high: usize, step: f64| (time[high] - time[low]) / step;
            let gx = slope(z * columns + x.saturating_sub(1), z * columns + (x + 1).min(columns - 1), step[0]);
            let gz = slope(z.saturating_sub(1) * columns + x, (z + 1).min(rows - 1) * columns + x, step[1]);
            let straight = (gx * toward[0] + gz * toward[1]) / f64::hypot(gx, gz).max(1e-9);
            // Energy that got round a corner is what little of the crest bent there.
            let bent = 0.3 + 0.7 * ((straight + 0.3) / 1.0).clamp(0.0, 1.0);
            let height = (group / speed[i][1]).sqrt().min(1.6) * bent;
            [time[i], depth[i], height, speed[i][0]].map(|v| v as f32)
        })
        .collect();
    Some(SurfMap { texels, toward: toward.map(|v| v as f32) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::Heightfield;
    use ultraviolet::DVec3;

    /// 400 × 400 m, sea at its +Z side, `height(x, z)`.
    fn terrain(height: impl Fn(f32, f32) -> f32) -> Terrain {
        let heights = (0..101 * 101).map(|i| height((i % 101) as f32 * 4.0, (i / 101) as f32 * 4.0)).collect();
        Terrain { heightfield: std::sync::Arc::new(Heightfield { columns: 101, rows: 101, heights }), origin: DVec3::zero(), size: [400.0, 400.0] }
    }

    fn at(map: &SurfMap, x: usize, z: usize) -> [f32; 4] {
        map.texels[z / 4 * 101 + x / 4]
    }

    #[test]
    fn the_swell_runs_from_the_open_side_and_slows_toward_the_beach() {
        // Land up to z = 40, then ever deeper.
        let beach = terrain(|_, z| (40.0 - z) * 0.03);
        let map = surf_map(&beach, [101, 101], 0.0, 8.0, None).expect("a sea");
        assert!(map.toward[1] < -0.9, "{:?}", map.toward);
        let pace = |z: usize| at(&map, 200, z)[0] - at(&map, 200, z + 20)[0];
        assert!(pace(60) > 1.5 * pace(300) && pace(300) > 0.0, "{} {}", pace(60), pace(300));
        assert!(at(&map, 200, 40)[1].abs() < 0.01 && at(&map, 200, 20)[1] < 0.0);
        assert!(surf_map(&terrain(|_, _| 3.0), [101, 101], 0.0, 8.0, None).is_none(), "no sea");
    }

    #[test]
    fn crests_turn_toward_the_shore() {
        let beach = terrain(|_, z| (40.0 - z) * 0.03);
        // Slantwise, toward −Z and +X.
        let map = surf_map(&beach, [101, 101], 0.0, 8.0, Some(-45.0)).expect("a sea");
        let slant = |z: usize| (at(&map, 304, z)[0] - at(&map, 296, z)[0]) / (at(&map, 300, z - 4)[0] - at(&map, 300, z + 4)[0]);
        assert!(slant(60) < 0.6 * slant(340) && slant(340) > 0.4, "{} {}", slant(60), slant(340));
    }

    #[test]
    fn waves_carry_on_as_the_clock_wraps() {
        for height in [0.2, 1.2, 4.0] {
            let turns = 3600.0 / period(height);
            assert!((turns - turns.round()).abs() < 1e-3);
        }
        assert!((7.5..8.5).contains(&period(1.2)));
    }
}
