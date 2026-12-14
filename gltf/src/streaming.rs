//! Streaming extents and priorities of a scene's mesh nodes, after GTA V's map containers: a node
//! is wanted only while the streaming cell is within its reach of its bounds, and a node's optional
//! priority lets low quality tiers leave it out. A node's `extras.blackbird_streaming
//! { priority, distance }` sets both; without it a node is required and its reach follows its size.
//! The streaming cell (`Cell`) is the camera, where its velocity takes it next, and points game code asked
//! for.

use rendering::{
    mesh::DMat4,
    origin::{self, CELL_SIZE, cell_of},
};
use serde::Deserialize;
use serde_json::Value;
use ultraviolet::DVec3;

pub const EXTRAS_KEY: &str = "blackbird_streaming";

/// Reach per metre of a node's radius when none is authored: about where its bounds shrink under
/// 2 px at 1080p with a 60° field of view.
const REACH_PER_RADIUS: f64 = 1000.0;

/// Metres closer required content scores than optional content at the same distance.
const REQUIRED_BONUS: f64 = CELL_SIZE;

/// Metres worse content wholly behind the camera scores.
const BEHIND_PENALTY: f64 = CELL_SIZE;

/// Seconds ahead along the camera's velocity content is also requested for.
const PREDICTION: f64 = 1.5;

/// Speed (m/s) past which the camera is flying: optional content then loads only within
/// `FLYING_REACH` (GTA V's high detail streaming while flying, off).
const FLYING_SPEED: f64 = 50.0;
const FLYING_REACH: f64 = 200.0;

/// Speed (m/s) past which a move is a teleport, not motion.
const TELEPORT_SPEED: f64 = 1000.0;

/// What a node holds, least droppable first. Quality tiers drop optional levels from the end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Priority {
    /// Structure, collision, anything gameplay touches: always loaded.
    #[default]
    Required,
    High,
    Medium,
    Low,
}

impl Priority {
    /// The lowest priority a tier loading `optional_levels` of the optional ones (0–3) keeps.
    pub fn lowest_kept(optional_levels: u32) -> Self {
        [Self::Required, Self::High, Self::Medium, Self::Low][optional_levels.min(3) as usize]
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct StreamingData {
    priority: Priority,
    /// Metres past the node's bounds it is wanted from.
    distance: Option<f64>,
}

/// One mesh node's streaming data, in the node's own space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeStreaming {
    min: DVec3,
    max: DVec3,
    pub(crate) priority: Priority,
    reach: Option<f64>,
}

impl NodeStreaming {
    /// `node`'s mesh bounds (its accessors' min / max) and `blackbird_streaming`; `None` without a mesh.
    pub(crate) fn read(node: &gltf::Node<'_>) -> Option<Self> {
        let (mut min, mut max) = (DVec3::broadcast(f64::MAX), DVec3::broadcast(f64::MIN));
        for bounds in node.mesh()?.primitives().map(|p| p.bounding_box()) {
            min = min.min_by_component(DVec3::from(bounds.min.map(f64::from)));
            max = max.max_by_component(DVec3::from(bounds.max.map(f64::from)));
        }
        if min.x > max.x {
            (min, max) = (DVec3::zero(), DVec3::zero());
        }
        let data = node.extras().as_ref().and_then(|raw| {
            let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
            serde_json::from_value::<StreamingData>(extras.remove(EXTRAS_KEY)?)
                .inspect_err(|err| log::warn!("node {:?}: invalid {EXTRAS_KEY}: {err}", node.name().unwrap_or("<unnamed>")))
                .ok()
        });
        let data = data.unwrap_or_default();
        Some(Self { min, max, priority: data.priority, reach: data.distance })
    }

    /// The node's bounds placed by `world`.
    pub(crate) fn bounds(&self, world: DMat4) -> (DVec3, DVec3) {
        let (mut min, mut max) = (DVec3::broadcast(f64::MAX), DVec3::broadcast(f64::MIN));
        for i in 0..8 {
            let corner = DVec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            let p = world.transform_point3(corner);
            min = min.min_by_component(p);
            max = max.max_by_component(p);
        }
        (min, max)
    }

    /// How soon the node at `bounds` is wanted from `eye`: metres from `eye` to them, less
    /// `REQUIRED_BONUS` if required. `None` while `eye` is outside its streaming extents (its
    /// reach, at most `cap`, around them).
    pub(crate) fn score((min, max): (DVec3, DVec3), node: &Self, eye: DVec3, cap: f64) -> Option<f64> {
        let gap = (eye.clamped(min, max) - eye).mag();
        let reach = node.reach.unwrap_or_else(|| (max - min).mag() * 0.5 * REACH_PER_RADIUS).min(cap);
        let bonus = if node.priority == Priority::Required { REQUIRED_BONUS } else { 0.0 };
        (gap <= reach).then_some(gap - bonus)
    }
}

/// Where a scene streams content for: the camera, the point its velocity reaches in `PREDICTION`
/// seconds, and points game code requested.
#[derive(Clone, Debug, Default)]
pub(crate) struct Cell {
    pub(crate) eye: DVec3,
    /// Unit view direction, or zero for none.
    pub(crate) forward: DVec3,
    /// Smoothed metres per second.
    pub(crate) velocity: DVec3,
    pub(crate) requested: Vec<DVec3>,
    /// Bumped on every change to `requested`.
    pub(crate) requests_changed: usize,
}

/// What a scene re-sorts its nodes on a change of: the eye's and the predicted point's streaming
/// cells, the view's quadrant in XZ, and the requested points.
pub(crate) type CellKey = (origin::Cell, origin::Cell, (bool, bool), usize);

impl Cell {
    /// Moves the eye, estimating the velocity from the last move `delta` seconds ago.
    pub(crate) fn move_to(&mut self, eye: DVec3, forward: DVec3, delta: f32) {
        if delta > 0.0 {
            let velocity = (eye - self.eye) / f64::from(delta);
            self.velocity = if velocity.mag() > TELEPORT_SPEED { DVec3::zero() } else { self.velocity + (velocity - self.velocity) * 0.2 };
        }
        self.eye = eye;
        self.forward = if forward.mag_sq() > 0.0 { forward.normalized() } else { DVec3::zero() };
    }

    pub(crate) fn key(&self) -> CellKey {
        (cell_of(self.eye), cell_of(self.eye + self.velocity * PREDICTION), (self.forward.x < 0.0, self.forward.z < 0.0), self.requests_changed)
    }

    /// The best score of `node` placed by `world` from the eye, the predicted point (one cell
    /// worse wholly behind the camera; optional content within `FLYING_REACH` when flying) and the
    /// requested points. `None` if none of them is within its reach.
    pub(crate) fn score(&self, node: &NodeStreaming, world: DMat4) -> Option<f64> {
        let bounds = node.bounds(world);
        let flying = self.velocity.mag() > FLYING_SPEED && node.priority != Priority::Required;
        let cap = if flying { FLYING_REACH } else { f64::INFINITY };
        let behind = (self.eye.clamped(bounds.0, bounds.1) - self.eye).dot(self.forward) < 0.0;
        let viewed = [self.eye, self.eye + self.velocity * PREDICTION]
            .into_iter()
            .filter_map(|p| NodeStreaming::score(bounds, node, p, cap))
            .map(|s| if behind { s + BEHIND_PENALTY } else { s });
        let requested = self.requested.iter().filter_map(|&p| NodeStreaming::score(bounds, node, p, f64::INFINITY));
        viewed.chain(requested).min_by(f64::total_cmp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(node: &NodeStreaming, world: DMat4, eye: DVec3) -> Option<f64> {
        NodeStreaming::score(node.bounds(world), node, eye, f64::INFINITY)
    }

    #[test]
    fn nodes_are_wanted_within_their_reach() {
        let node = NodeStreaming { min: DVec3::zero(), max: DVec3::one(), priority: Priority::Low, reach: Some(10.0) };
        let at = DMat4::from_translation(DVec3::new(100.0, 0.0, 0.0));
        assert_eq!(score(&node, at, DVec3::new(100.5, 0.5, 0.5)), Some(0.0));
        assert_eq!(score(&node, at, DVec3::new(111.0, 0.5, 0.5)), Some(10.0));
        assert_eq!(score(&node, at, DVec3::new(111.5, 0.5, 0.5)), None);
        let required = NodeStreaming { priority: Priority::Required, ..node };
        assert_eq!(score(&required, at, DVec3::new(111.0, 0.5, 0.5)), Some(10.0 - REQUIRED_BONUS));
        let sized = NodeStreaming { reach: None, ..node };
        assert!(score(&sized, at, DVec3::new(100.0 + 800.0, 0.0, 0.0)).is_some());
        assert!(score(&sized, at, DVec3::new(100.0 + 900.0, 0.0, 0.0)).is_none());
        assert_eq!(Priority::lowest_kept(0), Priority::Required);
        assert_eq!(Priority::lowest_kept(9), Priority::Low);
    }

    #[test]
    fn the_cell_looks_ahead_and_behind() {
        let node = NodeStreaming { min: DVec3::zero(), max: DVec3::one(), priority: Priority::Low, reach: Some(10.0) };
        let at = |x: f64| DMat4::from_translation(DVec3::new(x, 0.0, 0.0));
        let mut cell = Cell::default();
        cell.move_to(DVec3::zero(), DVec3::unit_x(), 0.0);
        // Moving +X at 20 m/s for a while: the point 1.5 s ahead (~30 m) reaches a node at 35 m.
        for i in 1..=60 {
            cell.move_to(DVec3::new(f64::from(i) * 2.0, 0.0, 0.0), DVec3::unit_x(), 0.1);
        }
        let eye = cell.eye.x;
        assert!(cell.score(&node, at(eye + 35.0)).is_some());
        assert!(cell.score(&node, at(eye + 60.0)).is_none());
        // Behind the camera scores a cell worse than the same distance ahead.
        let (ahead, behind) = (cell.score(&node, at(eye + 5.0)).unwrap(), cell.score(&node, at(eye - 6.0)).unwrap());
        assert!((behind - ahead - BEHIND_PENALTY).abs() < 1e-9);
        // A teleport resets the velocity; a requested point brings far content within reach.
        cell.move_to(DVec3::new(5000.0, 0.0, 0.0), DVec3::unit_x(), 0.1);
        assert_eq!(cell.velocity, DVec3::zero());
        assert!(cell.score(&node, at(-500.0)).is_none());
        cell.requested.push(DVec3::new(-505.0, 0.5, 0.5));
        assert_eq!(cell.score(&node, at(-500.0)), Some(5.0));
    }

    #[test]
    fn flying_keeps_optional_content_near() {
        let optional = NodeStreaming { min: DVec3::zero(), max: DVec3::one(), priority: Priority::High, reach: Some(500.0) };
        let required = NodeStreaming { priority: Priority::Required, ..optional };
        let far = DMat4::from_translation(DVec3::new(0.0, 0.0, 300.0));
        let mut cell = Cell::default();
        cell.move_to(DVec3::zero(), DVec3::zero(), 0.0);
        for i in 1..=40 {
            cell.move_to(DVec3::new(f64::from(i) * 10.0, 0.0, 0.0), DVec3::zero(), 0.1);
        }
        cell.move_to(DVec3::zero(), DVec3::zero(), 0.0);
        assert!(cell.velocity.mag() > FLYING_SPEED);
        assert!(cell.score(&optional, far).is_none());
        assert!(cell.score(&required, far).is_some());
    }
}
