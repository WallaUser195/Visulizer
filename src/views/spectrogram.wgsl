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
    gain_db: f32,       // global auto gain
    focus_db: f32,      // "loudest only": range below each slice's loudest bin
    contrast: f32,      // exponent on the colormap position
    axis: u32,          // 0 linear, 1 log, 2 mel
    vertical: u32,      // 1 = waterfall (newest at top), 0 = newest at right
    mode: u32,          // 0 absolute, 1 loudest only
    peaks: u32,         // 1 = only spectral peaks
    grad_count: u32,
    freq_px: f32,       // pixels along the frequency axis
    grad_colors: array<vec4<f32>, 8>,
    grad_pos: array<vec4<f32>, 2>,
};

@group(0) @binding(0) var hist: texture_2d<f32>;
@group(0) @binding(1) var hsamp: sampler;
@group(0) @binding(2) var<uniform> u: SpecU;

// dB encoding of the 8-bit history texture. Channels: r = level, g = level relative to the
// slice's loudest bin, b = 1 on spectral peaks.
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

fn axis_freq(freq_t: f32) -> f32 {
    if (u.axis == 1u) {
        return u.min_hz * pow(u.max_hz / u.min_hz, freq_t);
    } else if (u.axis == 2u) {
        let m0 = 2595.0 * log2(1.0 + u.min_hz / 700.0) / log2(10.0);
        let m1 = 2595.0 * log2(1.0 + u.max_hz / 700.0) / log2(10.0);
        return 700.0 * (pow(10.0, mix(m0, m1, freq_t) / 2595.0) - 1.0);
    }
    return mix(u.min_hz, u.max_hz, freq_t);
}

// Colormap position (0..1) for one frequency in one slice.
fn level_at(freq: f32, slice: f32) -> f32 {
    let uv = vec2<f32>((freq / u.bin_hz + 0.5) / u.bins, (slice + 0.5) / u.slices);
    let s = textureSampleLevel(hist, hsamp, uv, 0.0);
    let db = DB_FLOOR + s.r * -DB_FLOOR + u.slope * log2(max(freq, 1.0) / 1000.0) + u.gain_db;
    var t = clamp((db - u.db_min) / (u.db_max - u.db_min), 0.0, 1.0);
    if (u.mode == 1u) {
        let rel = DB_FLOOR + s.g * -DB_FLOOR;
        // Relative to this moment's loudest sound, but true silence stays hidden.
        t = select(0.0, clamp(1.0 + rel / u.focus_db, 0.0, 1.0), db > u.db_min);
    }
    if (u.peaks == 1u) {
        t = t * s.b;
    }
    return t;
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
    // A pixel can span several FFT bins (high up on log/mel axes). Take the strongest of a few
    // samples across its span so thin peaks don't flicker in and out.
    let half_px = 0.5 / u.freq_px;
    var t = 0.0;
    for (var k = 0; k < 4; k++) {
        let ft = clamp(freq_t + half_px * (f32(k) / 1.5 - 1.0), 0.0, 1.0);
        t = max(t, level_at(axis_freq(ft), u.head - age));
    }
    let c = colormap(pow(t, u.contrast));
    return vec4<f32>(c.rgb * c.a, c.a);
}
