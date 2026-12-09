mod entity;

use engine_core::entity::EntityKey;
use engine_core::world::World;

pub use entity::{Camera, DEFAULT_FRAME_TIME, DepthOfField, FULL_FRAME_SENSOR_HEIGHT};

/// The camera the renderer draws from: the first one marked `active`, else the first.
pub fn active(world: &World) -> Option<&Camera> {
    active_handle(world).map(|(_, camera)| camera)
}

/// `active`'s entity, to tell a cut to another camera from the same camera moving.
pub fn active_key(world: &World) -> Option<EntityKey> {
    active_handle(world).map(|(key, _)| key)
}

fn active_handle(world: &World) -> Option<(EntityKey, &Camera)> {
    let cameras = world.get_entity_handles::<Camera>();
    let index = cameras.iter().position(|c| c.entity.active).unwrap_or(0);
    cameras.into_iter().nth(index).map(|h| (h.id, h.entity))
}
