// The first sky light's shadow on the air. An importer declares `camera` (CameraUniform), `sp`
// (ShadowParams, from `lights`) and `t_shadow`, its shadow cascades (rendering::pass::shadow).

// Whether the first sky light reaches `pos` past the scene: one texel of the far cascade, or of the
// last where the scene ends within the shadow distance. A point deeper than every caster is still
// behind those its texel holds, so hills shade a valley however far a low sun's shadows run. Past the
// far cascade's sides the horizon cascade takes over: lit there, a shaded valley's far end glowed.
fn far_sun(pos: vec3<f32>) -> f32 {
    let d = pos - camera.inv_view[3].xyz;
    let pos_vs = vec3f(dot(d, camera.inv_view[0].xyz), dot(d, camera.inv_view[1].xyz), dot(d, camera.inv_view[2].xyz));
    var cascade = 0u;
    while cascade < 3u && -pos_vs.z >= sp.cascade_splits[cascade] { cascade++; }
    var ndc = (sp.view_to_shadow[cascade] * vec4f(pos_vs, 1.0)).xyz;
    if any(abs(ndc.xy) >= vec2f(1.0)) && sp.view_to_shadow[4][3].w > 0.0 {
        cascade = 4u;
        ndc = (sp.view_to_shadow[4] * vec4f(pos_vs, 1.0)).xyz;
    }
    let uv = ndc.xy * vec2f(0.5, -0.5) + 0.5;
    if any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0)) { return 1.0; }
    let texel = vec2<i32>(uv * vec2f(textureDimensions(t_shadow)));
    return select(0.0, 1.0, textureLoad(t_shadow, texel, i32(cascade), 0) >= min(ndc.z - cascade_texel(sp.view_to_shadow[cascade], sp.inv_shadow_map_size).y, 1.0));
}
