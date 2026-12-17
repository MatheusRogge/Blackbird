//! Things the player can use, stored as `blackbird_interactions` in the root `extras`: a point in
//! the world and the `blackbird_animations` clip (by name) that using it plays.

use engine_core::animation::Playback;
use serde::Deserialize;
use serde_json::Value;
use ultraviolet::Vec3;

use crate::animation::PlayingClip;

pub const EXTRAS_KEY: &str = "blackbird_interactions";

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Interaction {
    #[serde(default)]
    pub name: String,
    pub clip: String,
    /// World-space point the player aims at (a handle, a switch).
    pub position: [f32; 3],
    /// Metres from the eye within which it can be used.
    #[serde(default = "default_range")]
    pub range: f32,
    #[serde(default)]
    pub mode: Mode,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Plays forward, then back on the next use (doors, switches). Reversible mid-way.
    #[default]
    Toggle,
    /// Plays from the start on every use (a push that swings something).
    Restart,
}

fn default_range() -> f32 {
    2.0
}

/// Smallest cosine between the view direction and the direction to an interaction's point.
const AIM_COS: f32 = 0.9;

pub fn read_interactions(doc: &gltf::Document) -> Result<Vec<Interaction>, serde_json::Error> {
    let Some(raw) = &doc.as_json().extras else { return Ok(Vec::new()) };
    let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return Ok(Vec::new()) };
    match extras.remove(EXTRAS_KEY) {
        Some(value) => serde_json::from_value(value),
        None => Ok(Vec::new()),
    }
}

/// The interaction in range that `forward` (unit) from `eye` points most directly at.
pub fn aimed(interactions: &[Interaction], eye: Vec3, forward: Vec3) -> Option<&Interaction> {
    interactions
        .iter()
        .filter_map(|i| {
            let to = Vec3::from(i.position) - eye;
            let distance = to.mag();
            let cos = if distance > 1e-4 { to.dot(forward) / distance } else { 1.0 };
            (distance <= i.range && cos >= AIM_COS).then_some((i, cos))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// Starts `interaction`'s clip. Returns false if the scene has no clip of that name.
pub fn trigger(clips: &mut [PlayingClip], interaction: &Interaction) -> bool {
    let Some(playing) = clips.iter_mut().find(|c| c.clip.name == interaction.clip) else { return false };
    let duration = playing.clip.duration();
    let p = &mut playing.playback;
    let speed = p.speed.abs().max(f32::EPSILON);
    match interaction.mode {
        Mode::Toggle => {
            let forward = p.speed < 0.0 || p.elapsed <= 0.0;
            *p = Playback { elapsed: p.elapsed.clamp(0.0, duration), speed: if forward { speed } else { -speed }, playing: true };
        }
        Mode::Restart => *p = Playback { elapsed: 0.0, speed, playing: true },
    }
    true
}

/// Stops the clips interactions play, so one authored with `autoplay` (the default) waits for the
/// player. Call once the scene is built.
pub fn hold(clips: &mut [PlayingClip], interactions: &[Interaction]) {
    for playing in clips.iter_mut().filter(|c| interactions.iter().any(|i| i.clip == c.clip.name)) {
        playing.playback.playing = false;
    }
}

/// Stops the clips interactions play once they reach either end, so they hold there instead of
/// running on. Call after `GltfScene::animate`.
pub fn settle(clips: &mut [PlayingClip], interactions: &[Interaction]) {
    for playing in clips.iter_mut().filter(|c| interactions.iter().any(|i| i.clip == c.clip.name)) {
        let duration = playing.clip.duration();
        let p = &mut playing.playback;
        if p.playing && ((p.speed > 0.0 && p.elapsed >= duration) || (p.speed < 0.0 && p.elapsed <= 0.0)) {
            p.elapsed = p.elapsed.clamp(0.0, duration);
            p.playing = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_core::animation::{Clip, Curve, Interpolation, Key, Wrap};

    use super::*;
    use crate::animation::Target;

    fn door() -> Vec<PlayingClip> {
        let keys = vec![Key::new(0.0, [0.0; 4], Interpolation::Linear), Key::new(1.0, [1.0, 0.0, 0.0, 0.0], Interpolation::Linear)];
        let clip = Clip { name: "Open".into(), tracks: vec![(Target::Translation(0), Curve::new(3, keys))], wrap: Wrap::Once };
        vec![PlayingClip { clip, playback: Playback { elapsed: 0.0, speed: 1.0, playing: false } }]
    }

    fn interaction(mode: Mode) -> Interaction {
        Interaction { name: String::new(), clip: "Open".into(), position: [0.0, 0.0, -1.0], range: 2.0, mode }
    }

    #[test]
    fn toggle_opens_holds_and_closes() {
        let (mut clips, i) = (door(), interaction(Mode::Toggle));
        assert!(trigger(&mut clips, &i));
        clips[0].playback.advance(1.5);
        settle(&mut clips, std::slice::from_ref(&i));
        assert_eq!(clips[0].playback, Playback { elapsed: 1.0, speed: 1.0, playing: false });
        trigger(&mut clips, &i);
        assert_eq!(clips[0].playback.speed, -1.0);
        clips[0].playback.advance(0.4);
        trigger(&mut clips, &i);
        assert_eq!(clips[0].playback.speed, 1.0, "reverses mid-way");
        assert!((clips[0].playback.elapsed - 0.6).abs() < 1e-6);
    }

    #[test]
    fn hold_stops_autoplaying_clips() {
        let mut clips = door();
        clips[0].playback.playing = true;
        hold(&mut clips, &[interaction(Mode::Toggle)]);
        assert!(!clips[0].playback.playing);
    }

    #[test]
    fn restart_plays_from_the_start() {
        let (mut clips, i) = (door(), interaction(Mode::Restart));
        clips[0].playback.elapsed = 0.7;
        trigger(&mut clips, &i);
        assert_eq!(clips[0].playback, Playback { elapsed: 0.0, speed: 1.0, playing: true });
    }

    #[test]
    fn aims_at_the_closest_to_the_view_ray_in_range() {
        let mut far = interaction(Mode::Toggle);
        far.position = [0.0, 0.0, -3.0];
        let mut off = interaction(Mode::Toggle);
        off.position = [1.0, 0.0, -1.0];
        let near = interaction(Mode::Toggle);
        let list = [far, off, near.clone()];
        assert_eq!(aimed(&list, Vec3::zero(), -Vec3::unit_z()), Some(&near));
        assert_eq!(aimed(&list, Vec3::zero(), Vec3::unit_z()), None);
    }

    #[test]
    fn reads_root_extras() {
        let json = r#"{ "asset": { "version": "2.0" }, "extras": { "blackbird_interactions": [
            { "clip": "Open", "position": [1, 2, 3], "mode": "restart" } ] } }"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).unwrap().document;
        let list = read_interactions(&doc).unwrap();
        assert_eq!(list[0].range, 2.0);
        assert_eq!(list[0].mode, Mode::Restart);
    }
}
