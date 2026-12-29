#import math
#import ocean
#import surf

// What stands in the sea (rendering::waterline), drawn from above into a map around the camera:
// r: the share of the waves it holds back, g: how near it is.

@group(0) @binding(0) var<uniform> ocean: OceanParams;
// Without what stands in it, whose bent waves run every way.
@group(0) @binding(1) var t_open_surf: texture_2d<f32>;

// Metres a point's shelter reaches to either side, and its foam around it.
const LEE_WIDTH: f32 = 2.5;
const FOAM_REACH: f32 = 7.0;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    // x: along the lee, 0..1, or across the foam; y: across, -1..1.
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) lee: u32,
    @location(2) @interpolate(flat) foam: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @location(0) point: vec4<f32>) -> VertexOutput {
    let corner = vec2f(f32((0x1Au >> (vi % 6u)) & 1u), f32((0x34u >> (vi % 6u)) & 1u));
    var out: VertexOutput;
    out.lee = u32(vi < 6u);
    // Boats ride the waves that break on a wall.
    out.foam = mix(0.55, 1.0, smoothstep(4.0, 25.0, point.w));
    var x = point.xy;
    if vi < 6u {
        out.at = vec2f(corner.x, corner.y * 2.0 - 1.0);
        let place = surf_place(ocean, t_open_surf, x);
        let toward = normalize(select(ocean.far.xy, place.toward, place.share > 0.0 && any(place.toward != vec2f(0.0))));
        x += toward * corner.x * point.z + vec2f(-toward.y, toward.x) * out.at.y * LEE_WIDTH;
    } else {
        out.at = corner * 2.0 - 1.0;
        x += out.at * FOAM_REACH;
    }
    let uv = x * ocean.objects.x + ocean.objects.yz;
    out.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    if in.lee != 0u {
        return vec4f((1.0 - smoothstep(0.2, 1.0, in.at.x)) * (1.0 - smoothstep(0.4, 1.0, abs(in.at.y))), 0.0, 0.0, 0.0);
    }
    return vec4f(0.0, in.foam * (1.0 - smoothstep(0.1, 1.0, length(in.at))), 0.0, 0.0);
}
