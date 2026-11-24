// Thick anti-aliased polylines. One instance per segment (points[i] → points[i+1]).

struct LineU {
    color: vec4<f32>,        // straight alpha
    viewport_px: vec2<f32>,
    half_width_px: f32,
    aa: f32,                 // edge softness as a fraction of half width
    dots: u32,               // 1 = each point is its own dot (instance i draws point i only)
};

@group(0) @binding(0) var<uniform> u: LineU;
// x, y (NDC), alpha, unused
@group(0) @binding(1) var<storage, read> pts: array<vec4<f32>>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) across: f32,
    @location(1) alpha: f32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    var out: VOut;
    var ts = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    var ss = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
    let t = ts[vi];
    let s = ss[vi];
    let half = u.viewport_px * 0.5;
    let a = pts[ii].xy * half;
    var b = pts[ii + 1u].xy * half;
    if (u.dots == 1u) {
        b = a;
    }
    var d = b - a;
    let len = length(d);
    if (len < 1e-4) {
        d = vec2<f32>(1.0, 0.0);
    } else {
        d = d / len;
    }
    let n = vec2<f32>(-d.y, d.x);
    let hw = u.half_width_px;
    // Extend each segment by half the width so joints overlap instead of leaving gaps.
    let p = mix(a - d * hw, b + d * hw, t) + n * hw * s;
    out.pos = vec4<f32>(p / half, 0.0, 1.0);
    out.across = s;
    out.alpha = select(mix(pts[ii].z, pts[ii + 1u].z, t), pts[ii].z, u.dots == 1u);
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let edge = 1.0 - smoothstep(1.0 - u.aa, 1.0, abs(in.across));
    let a = u.color.a * in.alpha * edge;
    return vec4<f32>(u.color.rgb * a, a);
}
