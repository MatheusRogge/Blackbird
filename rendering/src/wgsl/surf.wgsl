// The swell near a terrain's shores (rendering::surf): trains of single waves that arrive by the
// baked travel times, rise as the water gets shallower, lean over, break and run up the beach.

struct SurfPlace {
    // Seconds the swell takes to here, metres of water (negative on land), height against the open
    // sea's, speed (m/s).
    time:   f32,
    depth:  f32,
    height: f32,
    speed:  f32,
    // Which way it runs (x, z): unit, less where waves from two ways meet.
    toward: vec2<f32>,
    // 0..1: how far the swell is these waves here, not the open sea's.
    share:  f32,
}

struct SurfShape {
    // Metres the surface moves along the way the waves run, and up.
    ahead: f32,
    up:    f32,
    // How thick foam lies.
    foam:  f32,
}

// Waves break where they are higher than this share of the depth, and go on as foaming bores.
const SURF_BREAKS: f32 = 0.78;
const SURF_BORE: f32 = 0.5;
// Up to this share of a period waves are early or late, by their height once the water is shallow:
// higher ones are faster there and run over those in front.
const SURF_CATCH_UP: f32 = 1.15;
const SURF_JITTER: f32 = 0.22;

// The place of `x` (origin-relative x, z), smooth to the first derivative (quadratic B-spline).
fn surf_place(ocean: OceanParams, map: texture_2d<f32>, x: vec2<f32>) -> SurfPlace {
    var place = SurfPlace(0.0, 0.0, 0.0, 1.0, vec2f(1.0, 0.0), 0.0);
    let uv = x * ocean.shore.xy + ocean.shore.zw;
    if ocean.surf.z <= 0.0 || any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) { return place; }
    let size = vec2f(textureDimensions(map));
    let p = uv * size - 0.5;
    let base = round(p);
    let f = p - base;
    let w = array(0.5 * (0.5 - f) * (0.5 - f), 0.75 - f * f, 0.5 * (0.5 + f) * (0.5 + f));
    let d = array(f - 0.5, -2.0 * f, f + 0.5);
    var sum = vec4f(0.0);
    var slope = vec2f(0.0);
    for (var j = 0; j < 3; j++) {
        for (var i = 0; i < 3; i++) {
            let at = clamp(vec2<i32>(base) + vec2(i - 1, j - 1), vec2(0), vec2<i32>(size) - 1);
            let texel = textureLoad(map, at, 0);
            sum += texel * w[i].x * w[j].y;
            slope += texel.x * vec2f(d[i].x * w[j].y, w[i].x * d[j].y);
        }
    }
    slope *= ocean.shore.xy * size;
    place.time = sum.x;
    place.depth = sum.y;
    place.height = sum.z;
    place.speed = sum.w;
    let ahead = slope * place.speed;
    place.toward = ahead / max(length(ahead), 1.0);
    place.share = ocean_inland(uv, OCEAN_SURF_EDGE) * ocean_calm(ocean, x);
    return place;
}

fn surf_random(i: i32, j: i32) -> vec3<f32> {
    return vec3f(pcg3d(vec3u(vec2<u32>(vec2(i, j) + 65536), 77u)) >> vec3u(8u)) / 16777216.0;
}

// Smooth noise along a crest, 0..1.
fn surf_along(i: i32, x: f32) -> f32 {
    let cell = floor(x);
    let f = x - cell;
    return mix(surf_random(i, i32(cell)).x, surf_random(i, i32(cell) + 1).x, f * f * (3.0 - 2.0 * f));
}

// Smooth noise over the plane, -1..1.
fn surf_lumps(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let w = f * f * (3.0 - 2.0 * f);
    let c = vec2<i32>(cell);
    let near = mix(surf_random(c.x, c.y).z, surf_random(c.x + 1, c.y).z, w.x);
    return 2.0 * mix(near, mix(surf_random(c.x, c.y + 1).z, surf_random(c.x + 1, c.y + 1).z, w.x), w.y) - 1.0;
}

fn sech2(x: f32) -> f32 {
    let c = 2.0 / (exp(min(abs(x), 20.0)) + exp(-min(abs(x), 20.0)));
    return c * c;
}

// The surface at `place` (`x` in the world), `time` seconds in, drawn no finer than `cell` metres.
fn surf_shape(ocean: OceanParams, place: SurfPlace, x: vec2<f32>, time: f32, cell: f32) -> SurfShape {
    let swell = ocean.surf.z * place.height * place.share;
    var shape = SurfShape(0.0, 0.0, 0.0);
    if swell < 0.005 || place.depth < -4.0 { return shape; }
    let period = ocean.surf.w;
    let count = i32(round(3600.0 / period));
    let depth = max(place.depth, 0.0);
    let length = place.speed * period;
    let shallow = smoothstep(4.0, 0.7, depth / max(ocean.surf.z, 0.1));
    let beach = 1.0 - smoothstep(0.0, 1.2, depth);
    // Along the crests, as they lie in the open sea.
    let across = dot(x, vec2f(-ocean.surf.y, ocean.surf.x));

    let turns = (time - place.time) / period;
    var crests = 0.0;
    var level = 0.0;
    var lead = 0.0;
    var swash = 0.0;
    for (var o = -1; o <= 2; o++) {
        let n = i32(floor(turns)) + o;
        let wave = ((n % count) + count) % count;
        let r = surf_random(wave, -9);
        let along = surf_along(wave, across / 55.0);
        // Waves come in sets, and none is as high all along.
        let set_of = 0.8 + 0.3 * sin(2.0 * PI * f32(wave) / 7.0 + 1.3);
        let size = set_of * mix(0.65, 1.3, r.x) * mix(0.55, 1.25, along);
        let high = swell * size;
        let early = (size - 0.9) * SURF_CATCH_UP * shallow + (r.y - 0.5) * SURF_JITTER + (surf_along(wave + 7919, across / 90.0) - 0.5) * 0.25;
        // Seconds since the crest went by, and metres it is behind this point.
        let since = (turns - f32(n) - 0.5 + early) * period;
        let ahead = -since * place.speed;

        // Ragged along the crest, or every wave would start to foam along the same smooth line.
        let ragged = 0.8 + 0.4 * mix(surf_along(wave + 311, across / 11.0), surf_along(wave + 523, across / 3.5), 0.4);
        let strain = high * ragged / max(SURF_BREAKS * depth, 0.05);
        let broken = smoothstep(0.95, 1.6, strain);
        let height = mix(min(high, SURF_BREAKS * depth), SURF_BORE * depth, broken);
        let steep = smoothstep(0.35, 1.0, strain);
        // A solitary wave's width in shallow water, a swell's in deep.
        let width = min(0.17 * length, 1.25 * sqrt(1.33 * depth * depth * depth / max(height, 0.02)) + 0.3);
        let side = select(width * mix(1.0, 1.8, steep), width * mix(1.0, 0.42, steep), ahead > 0.0);
        let e = sech2(ahead / max(side, 1.5 * cell));
        // The crest outruns its foot: it leans, throws its lip over, and tumbles on as a bore.
        let plunge = smoothstep(0.8, 1.05, strain) * (1.0 - smoothstep(1.5, 2.4, strain));
        let white = smoothstep(0.85, 1.5, strain) * smoothstep(0.0, 0.25, depth);
        var y = height * e;
        if white * e > 0.02 && cell < 0.6 {
            // White water tumbles.
            let p = vec2f(across, ahead - 0.7 * time);
            y *= 1.0 + white * (0.3 * surf_lumps(p * 0.9) + 0.25 * surf_lumps(p.yx * 2.3 + 40.0));
        }
        lead = max(lead, height * e * e * (0.3 * steep + 1.5 * plunge) * step(cell, 2.0));
        crests += y * y * y;
        // The first and last wave fade out of the sum, or the water would step where they change.
        let counts = select(select(1.0, fract(turns), o == 2), 1.0 - fract(turns), o == -1);
        level += 1.87 * counts * width * height / length;

        let trail = select(0.0, exp(-since / (0.2 * period)), since > 0.0) * mix(0.6, 1.1, surf_along(wave + 97, across / 13.0));
        // Whole along the front's few metres, whatever the wave's width; torn behind it.
        let front = smoothstep(0.1, 0.5, e) * smoothstep(-3.5, -0.5, ahead);
        // Stretches of a crest run on without foaming much.
        let whole = mix(0.3, 1.0, smoothstep(0.3, 0.6, surf_along(wave + 211, across / 21.0)));
        shape.foam = max(shape.foam, white * whole * max(1.4 * front, 0.9 * trail));
        // Each wave's last water rushes up the beach and drains back.
        if since > 0.0 {
            let run = (1.0 - exp(-since / 0.7)) * exp(-since / (0.28 * period));
            swash = max(swash, 0.55 * min(high, 1.6) * run);
            shape.foam = max(shape.foam, (1.0 - smoothstep(0.05, 0.4, depth)) * 0.75 * exp(-since / (0.3 * period)));
        }
    }
    // Higher waves swallow lower ones rather than stand on top of them.
    shape.up = max(pow(crests, 1.0 / 3.0) - level, -0.7 * depth) * (1.0 - beach) + swash * beach;
    shape.ahead = lead;
    return shape;
}
