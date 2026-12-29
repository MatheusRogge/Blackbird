//! Where the world's meshes stand in the sea: points along the line each cuts through the still
//! surface, from which `pass::ocean_sim` draws the calmer water behind them and the foam at them.

use std::{collections::HashMap, ops::Range, sync::Arc};

use engine_core::{entity::EntityKey, world::World};
use ultraviolet::{DMat4, DVec3};

use crate::{
    bounds::Aabb,
    mesh::{Mesh, Vertex},
    origin,
};

/// Metres between points along a line.
const SPACING: f64 = 1.5;
/// Parts of a mesh this many spacings apart shelter the water together.
const GAP: i32 = 2;
/// A mesh keeps its line while it moves, until some of it has risen or sunk by this much (m).
const RECUT: f64 = 0.4;
/// Metres of calmer water behind a point for each it lies from its obstacle's nearer end, as the
/// waves close in around both, and the most.
const LEE: f64 = 5.0;
const MAX_LEE: f64 = 250.0;
/// Obstacles this long (m) are walls to the swell; it passes smaller ones as if they weren't there.
const WALL: f64 = 12.0;
/// Metres a wall moves before the swell is worked out around it anew.
const WALL_MOVED: f64 = 2.0;

pub(crate) const MAX_POINTS: usize = 16384;

struct Cut {
    vertices: Arc<[Vertex]>,
    bounds: Aabb,
    /// The mesh's transform and the sea's level when it was cut.
    transform: DMat4,
    level: f32,
    /// Mesh-local, those of each obstacle together.
    points: Vec<DVec3>,
    obstacles: Vec<Range<usize>>,
    /// The points in the world where the mesh was last (`placed_at`, for waves running `toward`): x, z
    /// and what else `Waterlines::points` returns.
    placed: Vec<([f64; 2], [f32; 2])>,
    placed_at: DMat4,
    toward: [f32; 2],
    /// The points of those obstacles that are walls (world x, z), from where the mesh was at `walls_at`.
    walls: Arc<[[f64; 2]]>,
    walls_at: DMat4,
}

#[derive(Default)]
pub(crate) struct Waterlines {
    /// In the world's order, so that most frames find each mesh's without looking it up.
    cuts: Vec<(EntityKey, Option<Cut>)>,
}

fn point(v: &Vertex) -> DVec3 {
    let [x, y, z] = v.position.map(f64::from);
    DVec3::new(x, y, z)
}

/// The most a point within `bounds` has moved along each axis between two transforms.
fn moved_by(bounds: &Aabb, a: DMat4, b: DMat4) -> DVec3 {
    let far = origin::dvec3(bounds.min.abs().max_by_component(bounds.max.abs()));
    (0..3).map(|i| (a.cols[i].xyz() - b.cols[i].xyz()).abs() * far[i]).fold((a.cols[3].xyz() - b.cols[3].xyz()).abs(), |sum, d| sum + d)
}

/// The points where the triangles cross the height `level`, one per cell of a grid of `SPACING`,
/// and their obstacles: ranges of points that hang together.
fn cut(vertices: &[Vertex], indices: &[u32], transform: DMat4, level: f64) -> (Vec<DVec3>, Vec<Range<usize>>) {
    let world: Vec<DVec3> = vertices.iter().map(|v| transform.transform_point3(point(v))).collect();
    let mut cells: HashMap<(i32, i32), DVec3> = HashMap::new();
    for triangle in indices.as_chunks::<3>().0 {
        let corners = triangle.map(|i| world[i as usize]);
        let mut ends = [0, 1, 2].into_iter().filter_map(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % 3]);
            ((a.y < level) != (b.y < level)).then(|| a + (b - a) * ((level - a.y) / (b.y - a.y)))
        });
        let (Some(a), Some(b)) = (ends.next(), ends.next()) else { continue };
        let steps = ((b - a).mag() / SPACING * 2.0).ceil().max(1.0);
        for i in 0..=steps as usize {
            let p = a + (b - a) * (i as f64 / steps);
            cells.entry(((p.x / SPACING).floor() as i32, (p.z / SPACING).floor() as i32)).or_insert(p);
        }
    }

    let to_local = transform.inversed();
    let (mut points, mut obstacles) = (Vec::with_capacity(cells.len()), Vec::new());
    while let Some(&first) = cells.keys().next() {
        let start = points.len();
        let mut open = vec![first];
        while let Some((x, z)) = open.pop() {
            let Some(p) = cells.remove(&(x, z)) else { continue };
            points.push(to_local.transform_point3(p));
            open.extend((-GAP..=GAP).flat_map(|i| (-GAP..=GAP).map(move |j| (x + i, z + j))).filter(|cell| cells.contains_key(cell)));
        }
        obstacles.push(start..points.len());
    }
    (points, obstacles)
}

impl Cut {
    fn new(mesh: &Mesh, bounds: Aabb, level: f32) -> Self {
        let placed = bounds.transformed(origin::mat4(mesh.transform));
        let crosses = !bounds.is_empty() && placed.min.y < level && placed.max.y > level;
        let (points, obstacles) = if crosses { cut(&mesh.vertices, &mesh.indices, mesh.transform, f64::from(level)) } else { Default::default() };
        Self { vertices: Arc::clone(&mesh.vertices), bounds, transform: mesh.transform, level, points, obstacles, placed: Vec::new(), placed_at: mesh.transform, toward: [0.0; 2], walls: Arc::new([]), walls_at: mesh.transform }
    }

    fn find_walls(&mut self, transform: DMat4) {
        self.walls_at = transform;
        let placed = self.obstacles.iter().map(|obstacle| self.points[obstacle.clone()].iter().map(|&p| transform.transform_point3(p)).map(|p| [p.x, p.z]).collect::<Vec<_>>());
        let long = |points: &Vec<[f64; 2]>| {
            let ends = |k: usize| points.iter().fold((f64::MAX, f64::MIN), |(low, high), p| (low.min(p[k]), high.max(p[k])));
            let [x, z] = [ends(0), ends(1)].map(|(low, high)| high - low);
            x.hypot(z) >= WALL
        };
        self.walls = placed.filter(long).flatten().collect();
    }

    fn place(&mut self, transform: DMat4, toward: [f32; 2]) {
        (self.placed_at, self.toward) = (transform, toward);
        self.placed.clear();
        let [tx, tz] = toward.map(f64::from);
        for obstacle in &self.obstacles {
            let points: Vec<DVec3> = self.points[obstacle.clone()].iter().map(|&p| transform.transform_point3(p)).collect();
            let across = |p: &DVec3| p.z * tx - p.x * tz;
            let (low, high) = points.iter().map(across).fold((f64::MAX, f64::MIN), |(low, high), a| (low.min(a), high.max(a)));
            self.placed.extend(points.iter().map(|p| {
                let inside = (across(p) - low).min(high - across(p));
                ([p.x, p.z], [(LEE * (inside + 0.5)).min(MAX_LEE) as f32, (high - low) as f32])
            }));
        }
    }
}

impl Waterlines {
    /// What stands in the sea at height `level` within `range` metres of `center` (world): per point
    /// its place (x, z, relative to `render_origin`), how far waves running `toward` (unit x, z) are
    /// lower behind it, and how wide its obstacle stands across them.
    pub fn points(&mut self, world: &World, level: f32, center: DVec3, range: f64, render_origin: DVec3, toward: [f32; 2]) -> Vec<[f32; 4]> {
        let handles = world.get_entity_handles::<Mesh>();
        if self.cuts.len() != handles.len() || self.cuts.iter().zip(&handles).any(|((id, _), handle)| *id != handle.id) {
            let mut known: HashMap<EntityKey, Option<Cut>> = self.cuts.drain(..).collect();
            self.cuts = handles.iter().map(|h| (h.id, known.remove(&h.id).flatten())).collect();
        }
        // Instances share their vertices.
        let mut bounds: HashMap<*const Vertex, Aabb> = HashMap::new();
        let mut out = Vec::new();
        for ((_, slot), handle) in self.cuts.iter_mut().zip(&handles) {
            let mesh = handle.entity;
            // A terrain's shores are the shore map's.
            if mesh.terrain.is_some() || mesh.skin.is_some() || mesh.is_blended() {
                *slot = None;
                continue;
            }
            let known = slot.as_ref().filter(|c| Arc::ptr_eq(&c.vertices, &mesh.vertices) && c.level == level);
            let moved = known.is_none_or(|c| c.placed_at != mesh.transform);
            if known.is_none_or(|c| moved && moved_by(&c.bounds, c.transform, mesh.transform).y > RECUT) {
                let bounds = *bounds.entry(mesh.vertices.as_ptr()).or_insert_with(|| Aabb::from_points(mesh.vertices.iter().map(|v| v.position.into())));
                let mut new = Cut::new(mesh, bounds, level);
                match known {
                    // Bobbing isn't worth another surf map.
                    Some(old) if old.points.is_empty() == new.points.is_empty() => (new.walls, new.walls_at) = (Arc::clone(&old.walls), old.walls_at),
                    _ => new.find_walls(mesh.transform),
                }
                *slot = Some(new);
            }
            let Some(cut) = slot else { continue };
            if cut.points.is_empty() {
                cut.placed_at = mesh.transform;
                continue;
            }
            if moved && !cut.walls.is_empty() {
                let by = moved_by(&cut.bounds, cut.walls_at, mesh.transform);
                if by.x.hypot(by.z) > WALL_MOVED {
                    cut.find_walls(mesh.transform);
                }
            }
            if moved || cut.toward != toward {
                cut.place(mesh.transform, toward);
            }
            out.extend(cut.placed.iter().filter(|([x, z], _)| (x - center.x).abs().max((z - center.z).abs()) < range).map(|&([x, z], [lee, width])| {
                [(x - render_origin.x) as f32, (z - render_origin.z) as f32, lee, width]
            }));
        }
        if out.len() > MAX_POINTS {
            let away = |p: &[f32; 4]| (f64::from(p[0]) + render_origin.x - center.x).hypot(f64::from(p[1]) + render_origin.z - center.z);
            out.select_nth_unstable_by(MAX_POINTS, |a, b| away(a).total_cmp(&away(b)));
            out.truncate(MAX_POINTS);
        }
        out
    }

    /// What the swell has to go round, as `points` last found it: points (world x, z) of each mesh,
    /// the same `Arc` for as long as it stays where it is.
    pub fn walls(&self) -> Vec<Arc<[[f64; 2]]>> {
        self.cuts.iter().filter_map(|(_, cut)| cut.as_ref()).filter(|c| !c.walls.is_empty()).map(|c| Arc::clone(&c.walls)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of `size` standing from −2 to +2 m.
    fn block(size: [f32; 2], at: DVec3) -> Mesh {
        let [x, z] = size.map(|s| s / 2.0);
        let corner = |x, y, z| Vertex { position: [x, y, z], ..bytemuck::Zeroable::zeroed() };
        let ring = [(-x, -z), (x, -z), (x, z), (-x, z)];
        let vertices = ring.iter().flat_map(|&(x, z)| [corner(x, -2.0, z), corner(x, 2.0, z)]).collect();
        let indices = (0..4u32).flat_map(|i| [i * 2, i * 2 + 1, (i * 2 + 2) % 8, (i * 2 + 2) % 8, i * 2 + 1, (i * 2 + 3) % 8]).collect();
        Mesh { transform: DMat4::from_translation(at), ..Mesh::new(vertices, indices, None, None) }
    }

    fn points(lines: &mut Waterlines, world: &World) -> Vec<[f32; 4]> {
        lines.points(world, 0.0, DVec3::zero(), 500.0, DVec3::zero(), [0.0, 1.0])
    }

    #[test]
    fn a_wide_obstacle_shelters_further_than_a_narrow_one() {
        let longest = |size| {
            let mut world = World::default();
            world.add_entity(block(size, DVec3::zero()));
            points(&mut Waterlines::default(), &world).iter().map(|p| p[2]).fold(0.0, f32::max)
        };
        assert!(longest([40.0, 4.0]) > 80.0 && longest([4.0, 40.0]) < 15.0);
    }

    #[test]
    fn lines_follow_moving_meshes_and_only_those_in_the_water() {
        let mut world = World::default();
        let boat = world.add_entity(block([4.0, 8.0], DVec3::zero()));
        world.add_entity(block([4.0, 8.0], DVec3::new(0.0, 3.0, 0.0)));
        let mut lines = Waterlines::default();
        let before = points(&mut lines, &world);
        assert!((12..40).contains(&before.len()) && before.iter().all(|p| p[0].abs() < 2.1 && p[1].abs() < 4.1), "{before:?}");

        world.get_entity_mut::<Mesh>(boat).expect("boat").transform = DMat4::from_translation(DVec3::new(100.0, 0.1, 0.0));
        let after = points(&mut lines, &world);
        assert!(after.len() == before.len() && after.iter().all(|p| (p[0] - 100.0).abs() < 2.1));

        world.get_entity_mut::<Mesh>(boat).expect("boat").transform = DMat4::from_translation(DVec3::new(100.0, 9.0, 0.0));
        assert!(points(&mut lines, &world).is_empty(), "lifted out");
    }

    #[test]
    fn only_long_obstacles_are_walls_and_bobbing_keeps_them() {
        let mut world = World::default();
        world.add_entity(block([4.0, 8.0], DVec3::zero()));
        let ship = world.add_entity(block([10.0, 40.0], DVec3::new(100.0, 0.0, 0.0)));
        let mut lines = Waterlines::default();
        let mut walls_at = |x: f64, y: f64| {
            world.get_entity_mut::<Mesh>(ship).expect("ship").transform = DMat4::from_translation(DVec3::new(x, y, 0.0));
            points(&mut lines, &world);
            lines.walls()
        };
        let first = walls_at(100.0, 0.0);
        assert!(first.len() == 1 && first[0].iter().all(|p| (p[0] - 100.0).abs() < 5.1));
        assert!(Arc::ptr_eq(&first[0], &walls_at(100.5, 0.6)[0]), "bobbing");
        assert!(walls_at(110.0, 0.0)[0].iter().all(|p| (p[0] - 110.0).abs() < 5.1));
        assert!(walls_at(110.0, 9.0).is_empty(), "lifted out");
        assert_eq!(walls_at(110.0, 0.0).len(), 1, "back in");
    }
}
