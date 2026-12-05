// kbd.wgsl - the whole UI is instanced rectangles: (x, y, w, h) in framebuffer pixels and an RGBA8 colour.

struct U { size: vec2f, srgb: f32, pad: f32 };
@group(0) @binding(0) var<uniform> u: U;

struct VO { @builtin(position) pos: vec4f, @location(0) col: vec4f };

@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) r: vec4f, @location(1) c: vec4f) -> VO {
    let corner = vec2f(f32(vi & 1u), f32(vi >> 1u));          // triangle strip: (0,0) (1,0) (0,1) (1,1)
    let p = r.xy + corner * r.zw;
    var o: VO;
    o.pos = vec4f(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0, 0.0, 1.0);
    // colours are given in sRGB; an sRGB target expects linear values
    o.col = select(c, vec4f(pow(c.rgb, vec3f(2.2)), c.a), u.srgb > 0.5);
    return o;
}

@fragment fn fs(i: VO) -> @location(0) vec4f { return i.col; }
