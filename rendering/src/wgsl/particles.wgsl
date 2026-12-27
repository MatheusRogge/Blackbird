struct Particle {
    pos:   vec3<f32>,
    age:   f32,
    // Diameter in meters.
    size:  f32,
    life:  f32,
    // Per-particle random in [0, 1): speed variation.
    rand:  f32,
    flags: u32,
}

struct ParticleParams {
    // Emitters, slots in use, spawns this frame, 0.
    counts:   vec4<u32>,
    screen:   vec4<f32>,
    // xyz: the render origin's move since last frame (rendering::origin), which live particles undo.
    shift:    vec4<f32>,
    emitters: array<GpuEmitter, MAX_EMITTERS>,
}

// Mirrors rendering::pass::particle_sim::GpuEmitter.
struct GpuEmitter {
    transform: mat4x4<f32>,
    // Box half extents (xyz) or sphere radius (x); w: 0 box, 1 sphere.
    extent:   vec4<f32>,
    // Box shear (xz per unit y) in xy; z: spawn rate.
    shear:    vec4<f32>,
    // World-space velocity; w: turbulence speed.
    velocity: vec4<f32>,
    color:    vec4<f32>,
    // Size min / max, lifetime min / max.
    ranges:   vec4<f32>,
    // First slot, slot count, first spawn thread, spawns this frame.
    slots:    vec4<u32>,
    // Step (s), time (s), streak length (s of motion), 0.
    step:     vec4<f32>,
    // Seed, flags, spawn generation, render mode (RENDER_*).
    info:     vec4<u32>,
}

// Mirrors rendering::pass::particle_sim::MAX_EMITTERS.
const MAX_EMITTERS: u32 = 256u;

// Particle::flags. A splash (from ParticleCollision::Splash) also rests.
const PARTICLE_RESTING: u32 = 1u;
const PARTICLE_SPLASH: u32 = 2u;
