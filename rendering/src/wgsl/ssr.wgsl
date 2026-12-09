// SSR traces pixels below SSR_MAX_ROUGHNESS, fading out from SSR_FADE_ROUGHNESS. Hits at least
// SSR_BOUNCE_MIN_ROUGHNESS rough take last frame's reflections too, fully from SSR_BOUNCE_FULL_ROUGHNESS.
const SSR_MAX_ROUGHNESS:  f32 = 0.4;
const SSR_FADE_ROUGHNESS: f32 = 0.25;
const SSR_BOUNCE_MIN_ROUGHNESS:  f32 = 0.3;
const SSR_BOUNCE_FULL_ROUGHNESS: f32 = 0.6;
