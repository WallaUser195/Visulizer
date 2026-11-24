//! Scrolling waveform (min/max peak band + RMS band), rendered with a wgpu shader.

use std::collections::HashMap;

use eframe::egui_wgpu::{self, wgpu};
use egui::{Response, Sense, Stroke, Ui};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt as _;

use super::{FxSettings, ViewCtx, slider, wheel_steps};
use crate::gpu::{self, FxParams, SCENE_FORMAT, size_px};
use crate::analysis::{BLOCK, CH_L, CH_MID, CH_R};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Layout {
    /// Left on top, right below.
    Split,
    /// Left and right drawn on top of each other.
    Overlay,
    /// Mono sum.
    Mid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorMode {
    /// Color by loudness using the theme's waveform gradient.
    Level,
    /// Theme's left/right channel colors.
    Channel,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Waveform {
    pub window_secs: f32,
    pub layout: Layout,
    pub color_mode: ColorMode,
    pub show_rms: bool,
    /// Manual gain. Scroll over the waveform to change it.
    pub gain_db: f32,
    /// Automatically scale so the recent RMS level sits at `auto_target_db`.
    pub auto_gain: bool,
    pub auto_target_db: f32,
    /// How quickly auto gain follows changes in level (seconds).
    pub auto_speed_secs: f32,
    /// Bar width and gap between bars, in physical pixels.
    pub bar_px: f32,
    pub gap_px: f32,
    pub show_center: bool,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

#[derive(Clone, Debug, Default)]
struct Runtime {
    auto_db: f32,
    /// Time of the last gain change, for the on-screen gain readout.
    gain_shown_at: f64,
}

impl Default for Waveform {
    fn default() -> Self {
        Waveform {
            window_secs: 5.0,
            layout: Layout::Split,
            color_mode: ColorMode::Level,
            show_rms: true,
            gain_db: 0.0,
            auto_gain: false,
            auto_target_db: -12.0,
            auto_speed_secs: 2.0,
            bar_px: 1.0,
            gap_px: 0.0,
            show_center: true,
            fx: FxSettings::default(),
            rt: Runtime::default(),
        }
    }
}

const MAX_COLS: usize = 4096;
/// Auto gain never boosts or cuts by more than this.
const AUTO_LIMIT_DB: f32 = 30.0;
/// RMS measurement window for auto gain.
const AUTO_WINDOW_SECS: f64 = 3.0;

impl Waveform {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 2.0 || rect.height() < 2.0 {
            return resp;
        }
        let now = ui.input(|i| i.time);
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);

        // Scroll over the waveform: gain ±1 dB per notch (Shift: ±0.1 dB).
        let (steps, fine) = wheel_steps(ui, &resp);
        if steps != 0.0 {
            self.gain_db = (self.gain_db + steps * if fine { 0.1 } else { 1.0 }).clamp(-30.0, 40.0);
            self.rt.gain_shown_at = now;
        }

        let ppp = ui.ctx().pixels_per_point();
        let width_px = (rect.width() * ppp).round().max(1.0);
        let bar = self.bar_px.round().max(1.0);
        let pitch = bar + self.gap_px.round().max(0.0);
        let cols = ((width_px / pitch) as usize).clamp(1, MAX_COLS);
        let series: &[usize] = match self.layout {
            Layout::Split | Layout::Overlay => &[CH_L, CH_R],
            Layout::Mid => &[CH_MID],
        };

        let mut data = Vec::with_capacity(cols * series.len());
        let mut recent_rms: Option<f32> = None;
        {
            let a = cx.analysis.lock();
            if a.rate == 0 {
                data.resize(cols * series.len(), [0.0; 4]);
            } else {
                let bpc = self.window_secs as f64 * a.blocks_per_sec() / cols as f64;
                let k_last = (a.total as f64 / bpc).floor() as i64;
                for &ch in series {
                    for c in 0..cols {
                        let k = k_last - (cols - 1 - c) as i64;
                        if k < 0 {
                            data.push([0.0; 4]);
                            continue;
                        }
                        let start = (k as f64 * bpc).floor() as u64;
                        let end = (((k + 1) as f64 * bpc).floor() as u64).max(start + 1);
                        let (mut mn, mut mx, mut ss, mut n) = (f32::MAX, f32::MIN, 0.0f32, 0u32);
                        for b in a.range(start, end) {
                            mn = mn.min(b.min[ch]);
                            mx = mx.max(b.max[ch]);
                            ss += b.sumsq[ch];
                            n += 1;
                        }
                        data.push(if n == 0 {
                            [0.0; 4]
                        } else {
                            [mn, mx, (ss / (n as usize * BLOCK) as f32).sqrt(), 0.0]
                        });
                    }
                }
                if self.auto_gain {
                    let n = (AUTO_WINDOW_SECS * a.blocks_per_sec()) as u64;
                    let (mut ss, mut count) = (0.0f32, 0usize);
                    for b in a.range(a.total.saturating_sub(n), a.total) {
                        ss += b.sumsq[CH_MID];
                        count += 1;
                    }
                    if count > 0 {
                        recent_rms = Some((ss / (count * BLOCK) as f32).sqrt());
                    }
                }
            }
        }

        // Auto gain: ease toward the gain that puts recent RMS at the target level.
        // Near-silence (pauses, fades) holds the current gain instead of boosting noise.
        if self.auto_gain {
            if let Some(rms) = recent_rms.filter(|r| *r > 1e-4) {
                let want = (self.auto_target_db - 20.0 * rms.log10()).clamp(-AUTO_LIMIT_DB, AUTO_LIMIT_DB);
                let k = 1.0 - (-dt / self.auto_speed_secs.max(0.05)).exp();
                self.rt.auto_db += (want - self.rt.auto_db) * k;
            }
        } else {
            self.rt.auto_db = 0.0;
        }
        let total_gain_db = self.gain_db + self.rt.auto_db;

        // Lanes in NDC (y up). A little vertical padding keeps full-scale peaks off the edges.
        let pad = 0.94;
        let lanes: [[f32; 4]; 2] = match self.layout {
            Layout::Split => [[0.5, 0.5 * pad, 0.0, 0.0], [-0.5, 0.5 * pad, 0.0, 0.0]],
            Layout::Overlay | Layout::Mid => [[0.0, pad, 0.0, 0.0], [0.0, pad, 0.0, 0.0]],
        };

        let theme = cx.theme;
        let t = &theme.waveform;
        if self.show_center {
            let stroke = Stroke::new(theme.style.line_width, t.center_line.c32());
            let lane_count = if self.layout == Layout::Split { 2 } else { 1 };
            for lane in &lanes[..lane_count] {
                let y = rect.center().y - lane[0] * rect.height() * 0.5;
                ui.painter().hline(rect.x_range(), y, stroke);
            }
        }

        // Pixel-exact columns: right-aligned so the newest audio touches the right edge.
        let offset_px = width_px - cols as f32 * pitch;
        let (grad_colors, grad_pos, grad_count) = t.gradient.gpu();
        let uniforms = Uniforms {
            cols: cols as u32,
            nseries: series.len() as u32,
            color_mode: (self.color_mode == ColorMode::Channel) as u32,
            show_rms: self.show_rms as u32,
            gain: 10f32.powf(total_gain_db / 20.0),
            rms_mix: t.rms_mix,
            min_h: 2.0 / (rect.height() * ppp),
            x_start: -1.0 + 2.0 * offset_px / width_px,
            pitch: 2.0 * pitch / width_px,
            bar: 2.0 * bar / width_px,
            _pad: [0.0; 2],
            lane: lanes,
            series_color: [theme.colors.left.f32(), theme.colors.right.f32()],
            rms_color: t.rms_color.f32(),
            grad_colors,
            grad_pos,
            grad_count: [grad_count, 0, 0, 0],
        };
        let instances = data.len() as u32;
        let size = size_px(rect, ppp);
        let fx = self.fx.params(ui, theme);
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            WaveCallback { id, size, fx, uniforms, data, instances },
        ));

        // Gain readout: shown briefly after scrolling, and always while hovering.
        let since = (now - self.rt.gain_shown_at) as f32;
        let alpha = if resp.hovered() { 1.0 } else { (1.5 - since).clamp(0.0, 1.0) };
        if alpha > 0.0 && (total_gain_db.abs() > 0.05 || since < 1.5) {
            let text = if self.auto_gain {
                format!("Gain {:+.1} dB (auto {:+.1})", total_gain_db, self.rt.auto_db)
            } else {
                format!("Gain {:+.1} dB", total_gain_db)
            };
            ui.painter().text(
                rect.right_top() + egui::vec2(-6.0, 4.0),
                egui::Align2::RIGHT_TOP,
                text,
                egui::FontId::proportional(theme.style.font_size * 0.8),
                theme.colors.text_dim.with_alpha_mul(alpha),
            );
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Waveform");
        slider(ui, "Time window", &mut self.window_secs, 0.1..=60.0, " s", 0.5);
        slider(ui, "Gain", &mut self.gain_db, -30.0..=40.0, " dB", 1.0);
        ui.checkbox(&mut self.auto_gain, "Auto gain")
            .on_hover_text("Scales the waveform so tracks of different loudness look similar in size.");
        ui.add_enabled_ui(self.auto_gain, |ui| {
            slider(ui, "  Target RMS", &mut self.auto_target_db, -30.0..=-3.0, " dB", 1.0);
            slider(ui, "  Speed", &mut self.auto_speed_secs, 0.1..=10.0, " s", 0.5);
        });
        ui.separator();
        egui::ComboBox::from_id_salt("layout")
            .selected_text(match self.layout {
                Layout::Split => "Split (L / R)",
                Layout::Overlay => "Overlay",
                Layout::Mid => "Mid (mono)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.layout, Layout::Split, "Split (L / R)");
                ui.selectable_value(&mut self.layout, Layout::Overlay, "Overlay");
                ui.selectable_value(&mut self.layout, Layout::Mid, "Mid (mono)");
            });
        egui::ComboBox::from_id_salt("color")
            .selected_text(match self.color_mode {
                ColorMode::Level => "Color: level",
                ColorMode::Channel => "Color: channel",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.color_mode, ColorMode::Level, "Level gradient");
                ui.selectable_value(&mut self.color_mode, ColorMode::Channel, "Channel colors");
            });
        ui.checkbox(&mut self.show_rms, "RMS band");
        ui.checkbox(&mut self.show_center, "Center line");
        slider(ui, "Bar width", &mut self.bar_px, 1.0..=16.0, " px", 1.0);
        slider(ui, "Bar gap", &mut self.gap_px, 0.0..=16.0, " px", 1.0);
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Waveform::default();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    cols: u32,
    nseries: u32,
    color_mode: u32,
    show_rms: u32,
    gain: f32,
    rms_mix: f32,
    min_h: f32,
    x_start: f32,
    pitch: f32,
    bar: f32,
    _pad: [f32; 2],
    lane: [[f32; 4]; 2],
    series_color: [[f32; 4]; 2],
    rms_color: [f32; 4],
    grad_colors: [[f32; 4]; 8],
    grad_pos: [[f32; 4]; 2],
    grad_count: [u32; 4],
}

struct ViewBuffers {
    uniform: wgpu::Buffer,
    storage: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

pub struct WaveformGpu {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    views: HashMap<u64, ViewBuffers>,
}

pub fn init_gpu(rs: &egui_wgpu::RenderState) {
    let device = &rs.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("waveform"),
        source: wgpu::ShaderSource::Wgsl(include_str!("waveform.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("waveform"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("waveform"),
        bind_group_layouts: &[Some(&layout)],
        ..Default::default()
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("waveform"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format: SCENE_FORMAT,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    rs.renderer.write().callback_resources.insert(WaveformGpu { pipeline, layout, views: HashMap::new() });
}

struct WaveCallback {
    id: u64,
    size: [u32; 2],
    fx: FxParams,
    uniforms: Uniforms,
    data: Vec<[f32; 4]>,
    instances: u32,
}

impl egui_wgpu::CallbackTrait for WaveCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(gpu) = resources.get_mut::<WaveformGpu>() else { return vec![] };
        let gpu: &mut WaveformGpu = gpu;
        let needed = (self.data.len().max(1) * 16) as u64;
        let recreate = gpu.views.get(&self.id).is_none_or(|v| v.storage.size() < needed);
        if recreate {
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("waveform uniforms"),
                contents: bytemuck::bytes_of(&self.uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            // Allocate for the largest possible view so resizing the panel doesn't reallocate.
            let storage = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("waveform columns"),
                size: needed.max((MAX_COLS * 2 * 16) as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("waveform"),
                layout: &gpu.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: storage.as_entire_binding() },
                ],
            });
            gpu.views.insert(self.id, ViewBuffers { uniform, storage, bind_group });
        }
        let v = &gpu.views[&self.id];
        queue.write_buffer(&v.uniform, 0, bytemuck::bytes_of(&self.uniforms));
        if !self.data.is_empty() {
            queue.write_buffer(&v.storage, 0, bytemuck::cast_slice(&self.data));
        }
        let (pipeline, bg) = (gpu.pipeline.clone(), v.bind_group.clone());
        let instances = self.instances;
        gpu::with_fx(resources, |fx, _| {
            fx.render(device, queue, encoder, self.id, self.size, self.fx, |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..12, 0..instances);
            });
        });
        vec![]
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(fx) = resources.get::<gpu::Fx>() {
            fx.composite(pass, self.id);
        }
    }
}
