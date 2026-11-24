// Spectrogram: history texture (x = FFT bin, y = time slice, wrapping ring) mapped through the
// view's frequency axis and the theme colormap. Prepended with the shared vs_full.

struct SpecU {
    bins: f32,          // texture width (FFT bins kept)
    slices: f32,        // texture height (ring length)
    head: f32,          // index of the newest slice
    filled: f32,        // number of valid slices
    visible: f32,       // slices across the view
    bin_hz: f32,
    min_hz: f32,
    max_hz: f32,
    db_min: f32,
    db_max: f32,
    slope: f32,         // dB per octave around 1 kHz
    log_axis: u32,
    vertical: u32,      // 1 = waterfall (newest at top), 0 = newest at right
    grad_count: u32,
    _pad0: u32,
    _pad1: u32,
    grad_colors: array<vec4<f32>, 8>,
    grad_pos: array<vec4<f32>, 2>,
};

@group(0) @binding(0) var hist: texture_2d<f32>;
@group(0) @binding(1) var hsamp: sampler;
@group(0) @binding(2) var<uniform> u: SpecU;

// dB encoding of the 8-bit history texture.
const DB_FLOOR: f32 = -140.0;

fn gpos(i: u32) -> f32 {
    return u.grad_pos[i / 4u][i % 4u];
}

fn colormap(t: f32) -> vec4<f32> {
    let n = u.grad_count;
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

@fragment
fn fs_spec(in: FullOut) -> @location(0) vec4<f32> {
    var time_t: f32;
    var freq_t: f32;
    if (u.vertical == 1u) {
        time_t = 1.0 - in.uv.y;
        freq_t = in.uv.x;
    } else {
        time_t = in.uv.x;
        freq_t = 1.0 - in.uv.y;
    }
    let age = (1.0 - time_t) * (u.visible - 1.0);
    if (age > u.filled - 1.0 || u.grad_count == 0u) {
        return vec4<f32>(0.0);
    }
    var freq: f32;
    if (u.log_axis == 1u) {
        freq = u.min_hz * pow(u.max_hz / u.min_hz, freq_t);
    } else {
        freq = mix(u.min_hz, u.max_hz, freq_t);
    }
    let slice = u.head - age;
    let uv = vec2<f32>((freq / u.bin_hz + 0.5) / u.bins, (slice + 0.5) / u.slices);
    let v = textureSampleLevel(hist, hsamp, uv, 0.0).r;
    let db = DB_FLOOR + v * -DB_FLOOR + u.slope * log2(max(freq, 1.0) / 1000.0);
    let c = colormap(clamp((db - u.db_min) / (u.db_max - u.db_min), 0.0, 1.0));
    return vec4<f32>(c.rgb * c.a, c.a);
}
