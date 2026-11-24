// Waveform: one instance per (series, column). Each instance draws two quads: the outer
// peak band (min..max) and the inner RMS band. Output is premultiplied alpha.

struct Uniforms {
    cols: u32,
    nseries: u32,
    color_mode: u32,   // 0 = level gradient, 1 = per-channel color
    show_rms: u32,
    gain: f32,
    rms_mix: f32,
    min_h: f32,        // minimum band height in NDC (≈1 px) so silence still shows a line
    x_start: f32,      // left edge of column 0, NDC
    pitch: f32,        // column pitch (bar + gap), NDC
    bar: f32,          // bar width, NDC
    _pad0: f32,
    _pad1: f32,
    lane: array<vec4<f32>, 2>,          // per series: (center_y, half_height, 0, 0) in NDC
    series_color: array<vec4<f32>, 2>,  // straight alpha
    rms_color: vec4<f32>,
    grad_colors: array<vec4<f32>, 8>,
    grad_pos: array<vec4<f32>, 2>,
    grad_count: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Per instance: (min, max, rms, unused)
@group(0) @binding(1) var<storage, read> data: array<vec4<f32>>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn gpos(i: u32) -> f32 {
    return u.grad_pos[i / 4u][i % 4u];
}

fn gradient(t: f32) -> vec4<f32> {
    let n = u.grad_count.x;
    if (n == 0u) {
        return vec4<f32>(1.0);
    }
    if (t <= gpos(0u)) {
        return u.grad_colors[0];
    }
    for (var i = 1u; i < n; i++) {
        let p1 = gpos(i);
        if (t <= p1) {
            let p0 = gpos(i - 1u);
            let f = select(1.0, (t - p0) / (p1 - p0), p1 > p0);
            return mix(u.grad_colors[i - 1u], u.grad_colors[i], f);
        }
    }
    return u.grad_colors[n - 1u];
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    var out: VOut;
    let series = ii / u.cols;
    let col = ii % u.cols;
    let d = data[ii];
    let quad = vi / 6u;
    let corner = vi % 6u;

    var cx = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    var cy = array<f32, 6>(0.0, 0.0, 1.0, 1.0, 0.0, 1.0);

    let x0 = u.x_start + u.pitch * f32(col);
    let x1 = x0 + u.bar;

    var lo = clamp(d.x * u.gain, -1.0, 1.0);
    var hi = clamp(d.y * u.gain, -1.0, 1.0);
    if (quad == 1u) {
        let r = min(d.z * u.gain, 1.0);
        lo = max(-r, lo);
        hi = min(r, hi);
    }
    let lane = u.lane[series];
    var y_lo = lane.x + lo * lane.y;
    var y_hi = lane.x + hi * lane.y;
    if (y_hi - y_lo < u.min_h) {
        let mid = 0.5 * (y_lo + y_hi);
        y_lo = mid - 0.5 * u.min_h;
        y_hi = mid + 0.5 * u.min_h;
    }

    let peak = clamp(max(abs(d.x), abs(d.y)) * u.gain, 0.0, 1.0);
    var c: vec4<f32>;
    if (u.color_mode == 0u) {
        c = gradient(peak);
    } else {
        c = u.series_color[series];
    }
    if (quad == 1u) {
        c = mix(c, vec4<f32>(u.rms_color.rgb, c.a), u.rms_mix);
        if (u.show_rms == 0u) {
            c = vec4<f32>(0.0);
        }
    }

    out.pos = vec4<f32>(mix(x0, x1, cx[corner]), mix(y_lo, y_hi, cy[corner]), 0.0, 1.0);
    out.color = vec4<f32>(c.rgb * c.a, c.a);
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    return in.color;
}
