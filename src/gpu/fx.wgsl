// Shared full-screen passes for the per-view effects pipeline.
// Snippets are concatenated in Rust: COMMON + one of FADE / BLUR / COMPOSITE.

//--- COMMON
struct FullOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FullOut {
    var out: FullOut;
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

//--- FADE
// Output is irrelevant: the blend state multiplies the destination by the blend constant.
@fragment
fn fs_fade() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}

//--- BLUR
struct BlurU {
    step: vec2<f32>,
    _pad: vec2<f32>,
};
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> bu: BlurU;

@fragment
fn fs_blur(in: FullOut) -> @location(0) vec4<f32> {
    var w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    var c = textureSample(src, samp, in.uv) * w[0];
    for (var i = 1; i < 5; i++) {
        let o = bu.step * f32(i);
        c += (textureSample(src, samp, in.uv + o) + textureSample(src, samp, in.uv - o)) * w[i];
    }
    return c;
}

//--- COMPOSITE
struct CompU {
    glow: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};
@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var glow_tex: texture_2d<f32>;
@group(0) @binding(2) var csamp: sampler;
@group(0) @binding(3) var<uniform> cu: CompU;

@fragment
fn fs_composite(in: FullOut) -> @location(0) vec4<f32> {
    // Both inputs are premultiplied and may exceed 1 (additive drawing in a float target).
    let c = textureSample(scene, csamp, in.uv) + textureSample(glow_tex, csamp, in.uv) * cu.glow;
    let a = clamp(c.a, 0.0, 1.0);
    return vec4<f32>(min(c.rgb, vec3<f32>(a)), a);
}
