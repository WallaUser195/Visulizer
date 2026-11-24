// Rectangles ("bars") with either a per-bar color or a vertical theme gradient.

struct BarsU {
    // Gradient position t = (y - y_bottom) / (y_top - y_bottom), in NDC.
    y_bottom: f32,
    y_top: f32,
    opacity: f32,
    grad_count: u32,
    grad_colors: array<vec4<f32>, 8>,
    grad_pos: array<vec4<f32>, 2>,
};

struct Bar {
    rect: vec4<f32>,   // x0, y0, x1, y1 in NDC
    color: vec4<f32>,  // straight alpha; alpha == 0 means "use the gradient"
};

@group(0) @binding(0) var<uniform> u: BarsU;
@group(0) @binding(1) var<storage, read> bars: array<Bar>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) t: f32,
    @location(1) color: vec4<f32>,
};

fn gpos(i: u32) -> f32 {
    return u.grad_pos[i / 4u][i % 4u];
}

fn gradient(t: f32) -> vec4<f32> {
    let n = u.grad_count;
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
    var cx = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    var cy = array<f32, 6>(0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
    let b = bars[ii];
    let x = mix(b.rect.x, b.rect.z, cx[vi]);
    let y = mix(b.rect.y, b.rect.w, cy[vi]);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.t = (y - u.y_bottom) / (u.y_top - u.y_bottom);
    out.color = b.color;
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    var c = in.color;
    if (c.a <= 0.0) {
        c = gradient(clamp(in.t, 0.0, 1.0));
    }
    let a = c.a * u.opacity;
    return vec4<f32>(c.rgb * a, a);
}
