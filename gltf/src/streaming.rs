//! Streaming extents and priorities of a scene's mesh nodes, after GTA V's map containers: a node
//! is wanted only while the focus is within its reach of its bounds, and a node's optional
//! priority lets low quality tiers leave it out. A node's `extras.blackbird_streaming
//! { priority, distance }` sets both; without it a node is required and its reach follows its size.

use rendering::mesh::DMat4;
use serde::Deserialize;
use serde_json::Value;
use ultraviolet::DVec3;

pub const EXTRAS_KEY: &str = "blackbird_streaming";

/// Reach per metre of a node's radius when none is authored: about where its bounds shrink under
/// 2 px at 1080p with a 60° field of view.
const REACH_PER_RADIUS: f64 = 1000.0;

/// Metres closer required content scores than optional content at the same distance.
const REQUIRED_BONUS: f64 = rendering::origin::CELL_SIZE;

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

    /// How soon the node placed by `world` is wanted from `eye`: metres from `eye` to its bounds,
    /// less `REQUIRED_BONUS` if required. `None` while `eye` is outside its streaming extents.
    pub(crate) fn score(&self, world: DMat4, eye: DVec3) -> Option<f64> {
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
        let gap = (min - eye).max_by_component(eye - max).max_by_component(DVec3::zero()).mag();
        let reach = self.reach.unwrap_or_else(|| (max - min).mag() * 0.5 * REACH_PER_RADIUS);
        let bonus = if self.priority == Priority::Required { REQUIRED_BONUS } else { 0.0 };
        (gap <= reach).then_some(gap - bonus)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_are_wanted_within_their_reach() {
        let node = NodeStreaming { min: DVec3::zero(), max: DVec3::one(), priority: Priority::Low, reach: Some(10.0) };
        let at = DMat4::from_translation(DVec3::new(100.0, 0.0, 0.0));
        assert_eq!(node.score(at, DVec3::new(100.5, 0.5, 0.5)), Some(0.0));
        assert_eq!(node.score(at, DVec3::new(111.0, 0.5, 0.5)), Some(10.0));
        assert_eq!(node.score(at, DVec3::new(111.5, 0.5, 0.5)), None);
        let required = NodeStreaming { priority: Priority::Required, ..node };
        assert_eq!(required.score(at, DVec3::new(111.0, 0.5, 0.5)), Some(10.0 - REQUIRED_BONUS));
        let sized = NodeStreaming { reach: None, ..node };
        assert!(sized.score(at, DVec3::new(100.0 + 800.0, 0.0, 0.0)).is_some());
        assert!(sized.score(at, DVec3::new(100.0 + 900.0, 0.0, 0.0)).is_none());
        assert_eq!(Priority::lowest_kept(0), Priority::Required);
        assert_eq!(Priority::lowest_kept(9), Priority::Low);
    }
}
