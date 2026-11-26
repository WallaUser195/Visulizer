//! Scrolling spectrogram. History lives in a GPU ring texture; the frequency axis, dB range,
//! slope and colormap are applied in the shader, so changing them keeps the history.

use std::collections::HashMap;

use eframe::egui_wgpu::{self, wgpu};
use egui::{Response, Sense, Ui};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt as _;

use super::fft::{self, Analyzer};
use super::{AudioSource, Channel, FreqAxis, FxSettings, ViewCtx, choice, freq_grid, slider};
use crate::gpu::{self, FxParams, SCENE_FORMAT, size_px};

/// Time slices kept in the history texture (also the maximum visible width in pixels).
const SLICES: usize = 4096;
/// Must match DB_FLOOR in the shader.
const DB_FLOOR: f32 = -140.0;
const MAX_LOG2: u32 = 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// Levels against a fixed dB range.
    Absolute,
    /// Each moment relative to its own loudest frequency: only the prominent sounds show.
    Loudest,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Spectrogram {
    /// Whole mix, or one Deep mode stem (e.g. only the vocals).
    pub source: AudioSource,
    pub fft_log2: u32,
    pub channel: Channel,
    /// Time shown across the view.
    pub window_secs: f32,
    pub axis: FreqAxis,
    pub min_hz: f32,
    pub max_hz: f32,
    pub db_min: f32,
    pub db_max: f32,
    pub slope_db_oct: f32,
    /// Waterfall: time runs top → bottom instead of right → left.
    pub vertical: bool,
    pub show_grid: bool,
    pub mode: Mode,
    /// "Loudest only": how far below each moment's loudest sound is still shown.
    pub focus_db: f32,
    /// "Loudest only": at most this fraction of frequencies shows at any moment. Keeps dense,
    /// heavily compressed (loud) masters readable.
    pub density: f32,
    /// Keep only spectral peaks (local maxima): notes become sharp lines.
    pub peaks_only: bool,
    /// Contrast curve; above 1 darkens the quiet end.
    pub contrast: f32,
    pub auto_gain: bool,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Spectrogram {
    fn default() -> Self {
        Spectrogram {
            source: AudioSource::Mix,
            fft_log2: 12,
            channel: Channel::Mid,
            window_secs: 10.0,
            axis: FreqAxis::Mel,
            min_hz: 30.0,
            max_hz: 16_000.0,
            db_min: -100.0,
            db_max: -15.0,
            slope_db_oct: 3.0,
            vertical: false,
            show_grid: true,
            mode: Mode::Loudest,
            focus_db: 30.0,
            density: 0.05,
            peaks_only: true,
            contrast: 1.5,
            auto_gain: true,
            fx: FxSettings::default(),
            rt: Runtime::default(),
        }
    }
}

#[derive(Default)]
struct Runtime {
    analyzer: Option<Analyzer>,
    frames: Vec<[f32; 2]>,
    mags: Vec<f32>,
    /// Absolute frame index where the next slice ends.
    next_frame: u64,
    hop: u64,
    generation: u64,
    head: u32,
    filled: u32,
    /// Bumped to make the GPU side drop its history (size/format change).
    epoch: u64,
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Runtime::default()
    }
}

/// Encode one slice as RGBA8: R = level; G = "loudest only" brightness (0 below the threshold,
/// rising to 1 at the slice's loudest bin, slope applied); B = 255 on spectral peaks.
///
/// The threshold is the stricter of "within `focus` dB of the loudest" and "in the loudest
/// `density` fraction of bins", so dense loud masters don't flood the display.
fn encode_slice(mags: &[f32], bin_hz: f32, slope: f32, focus: f32, density: f32) -> Vec<u8> {
    let enc = |d: f32| (((d - DB_FLOOR) / -DB_FLOOR).clamp(0.0, 1.0) * 255.0).round() as u8;
    let sloped: Vec<f32> = mags
        .iter()
        .enumerate()
        .map(|(i, d)| d + slope * ((i.max(1) as f32 * bin_hz) / 1000.0).log2())
        .collect();
    // Loudest bin above 20 Hz decides what "loud" means for this moment.
    let first = (20.0 / bin_hz).ceil() as usize;
    let max = sloped.iter().skip(first).copied().fold(f32::MIN, f32::max);
    let mut sorted: Vec<f32> = sloped.iter().skip(first).copied().collect();
    let k = ((sorted.len() as f32 * (1.0 - density.clamp(0.001, 1.0))) as usize).min(sorted.len().saturating_sub(1));
    let pct = if sorted.is_empty() { max } else { *sorted.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1 };
    let threshold = (max - focus.max(1.0)).max(pct).min(max - 0.5);
    let mut out = Vec::with_capacity(mags.len() * 4);
    for i in 0..mags.len() {
        let peak = i > 0 && i + 1 < mags.len() && mags[i] >= mags[i - 1] && mags[i] >= mags[i + 1];
        let t = ((sloped[i] - threshold) / (max - threshold)).clamp(0.0, 1.0);
        out.extend_from_slice(&[enc(mags[i]), (t * 255.0).round() as u8, if peak { 255 } else { 0 }, 255]);
    }
    out
}

impl Spectrogram {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 4.0 || rect.height() < 4.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let size = size_px(rect, ppp);
        let n_fft = 1usize << self.fft_log2.clamp(fft::MIN_LOG2, MAX_LOG2);
        let bins = n_fft / 2;
        let along = if self.vertical { size[1] } else { size[0] };
        let visible = (along as usize).clamp(2, SLICES);

        let rt = &mut self.rt;
        if rt.analyzer.as_ref().is_none_or(|a| a.size != n_fft) {
            rt.analyzer = Some(Analyzer::new(n_fft));
            rt.epoch += 1;
            rt.filled = 0;
        }

        // Compute every slice that became due since last frame.
        let mut slices: Vec<(u32, Vec<u8>)> = Vec::new();
        let rate;
        {
            let a = cx.analysis.lock();
            rate = a.rate;
            if rate > 0 {
                let hop = ((self.window_secs as f64 * rate as f64) / visible as f64).max(1.0) as u64;
                if a.generation != rt.generation || hop != rt.hop || rt.next_frame == 0 {
                    rt.generation = a.generation;
                    rt.hop = hop;
                    rt.next_frame = a.now_frame().max(1);
                    rt.filled = 0;
                }
                // Too far behind (e.g. view was hidden): skip ahead instead of catching up.
                let max_pending = visible as u64;
                if a.now_frame() > rt.next_frame + max_pending * hop {
                    rt.next_frame = a.now_frame() - max_pending * hop;
                }
                if a.now_frame() >= rt.next_frame {
                    let last = rt.next_frame + (a.now_frame() - rt.next_frame) / hop * hop;
                    rt.frames.clear();
                    let start = rt.next_frame.saturating_sub(n_fft as u64);
                    let first = a.copy_frames_from(self.source.stem(), start, last, &mut rt.frames);
                    drop(a);
                    let analyzer = rt.analyzer.as_mut().expect("created above");
                    let mut end = rt.next_frame;
                    while end <= last {
                        let mut pcm = Vec::with_capacity(n_fft);
                        for f in end.saturating_sub(n_fft as u64)..end {
                            let idx = f.checked_sub(first).map(|i| i as usize);
                            pcm.push(idx.and_then(|i| rt.frames.get(i)).map_or(0.0, |fr| self.channel.sample(*fr, 0)));
                        }
                        analyzer.magnitudes_db(pcm.into_iter(), &mut rt.mags);
                        let row = encode_slice(&rt.mags[..bins], rate as f32 / n_fft as f32, self.slope_db_oct, self.focus_db, self.density);
                        rt.head = (rt.head + 1) % SLICES as u32;
                        rt.filled = (rt.filled + 1).min(SLICES as u32);
                        slices.push((rt.head, row));
                        end += hop;
                    }
                    rt.next_frame = end;
                }
            }
        }

        let (grad_colors, grad_pos, grad_count) = theme.spectrogram.colormap.gpu();
        let u = SpecU {
            bins: bins as f32,
            slices: SLICES as f32,
            head: rt.head as f32,
            filled: rt.filled as f32,
            visible: visible as f32,
            bin_hz: if rate > 0 { rate as f32 / n_fft as f32 } else { 1.0 },
            min_hz: self.min_hz.max(1.0),
            max_hz: self.max_hz.max(self.min_hz + 1.0),
            db_min: self.db_min,
            db_max: self.db_max.max(self.db_min + 1.0),
            slope: self.slope_db_oct,
            gain_db: if self.auto_gain { cx.auto_gain_db } else { 0.0 },
            focus_db: self.focus_db.max(1.0),
            contrast: self.contrast.max(0.1),
            axis: match self.axis {
                FreqAxis::Linear => 0,
                FreqAxis::Log => 1,
                FreqAxis::Mel => 2,
            },
            vertical: self.vertical as u32,
            mode: (self.mode == Mode::Loudest) as u32,
            peaks: self.peaks_only as u32,
            grad_count,
            freq_px: (if self.vertical { size[0] } else { size[1] }).max(1) as f32,
            grad_colors,
            grad_pos,
        };
        let fx = self.fx.params(ui, theme, theme.spectrogram.glow);
        let cb = SpecCallback { id, size, fx, bins: bins as u32, epoch: rt.epoch, slices, u };
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, cb));
        // Labels on top of the image.
        if self.show_grid {
            freq_grid(&ui.painter_at(rect), rect, self.axis, self.min_hz, self.max_hz, self.vertical, theme, true);
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Spectrogram");
        choice(ui, "Show", &mut self.mode, &[(Mode::Loudest, "Loudest sounds only"), (Mode::Absolute, "Everything (absolute levels)")]);
        if self.mode == Mode::Loudest {
            slider(ui, "  Focus", &mut self.focus_db, 6.0..=80.0, " dB", 3.0)
                .on_hover_text("How far below each moment's loudest sound is still shown. Smaller = sharper.");
            let mut pct = self.density * 100.0;
            slider(ui, "  Density", &mut pct, 0.5..=30.0, " %", 0.5)
                .on_hover_text("At most this share of frequencies shows at once. Keeps loud, dense songs readable. Applies to new audio.");
            self.density = pct / 100.0;
        }
        ui.checkbox(&mut self.peaks_only, "Peaks only (sharp note lines)");
        slider(ui, "Contrast", &mut self.contrast, 0.3..=4.0, "", 0.1);
        ui.checkbox(&mut self.auto_gain, "Auto gain").on_hover_text("Follow the song's loudness (Settings in the top bar).");
        ui.separator();
        slider(ui, "Time window", &mut self.window_secs, 1.0..=60.0, " s", 1.0);
        self.source.choice(ui);
        self.channel.choice(ui, false);
        self.axis.choice(ui);
        ui.checkbox(&mut self.vertical, "Waterfall (vertical)");
        let mut log2 = self.fft_log2 as f32;
        slider(ui, "FFT size (2^n)", &mut log2, fft::MIN_LOG2 as f32..=MAX_LOG2 as f32, "", 1.0)
            .on_hover_text("Larger = finer frequency detail, blurrier timing. 12 = 4096 samples.");
        self.fft_log2 = log2.round() as u32;
        slider(ui, "Low freq", &mut self.min_hz, 10.0..=1000.0, " Hz", 10.0);
        slider(ui, "High freq", &mut self.max_hz, 1000.0..=24000.0, " Hz", 500.0);
        slider(ui, "Floor", &mut self.db_min, -140.0..=-30.0, " dB", 3.0);
        slider(ui, "Ceiling", &mut self.db_max, -60.0..=10.0, " dB", 3.0);
        slider(ui, "Slope", &mut self.slope_db_oct, 0.0..=6.0, " dB/oct", 0.5);
        ui.checkbox(&mut self.show_grid, "Grid");
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Spectrogram::default();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SpecU {
    bins: f32,
    slices: f32,
    head: f32,
    filled: f32,
    visible: f32,
    bin_hz: f32,
    min_hz: f32,
    max_hz: f32,
    db_min: f32,
    db_max: f32,
    slope: f32,
    gain_db: f32,
    focus_db: f32,
    contrast: f32,
    axis: u32,
    vertical: u32,
    mode: u32,
    peaks: u32,
    grad_count: u32,
    freq_px: f32,
    grad_colors: [[f32; 4]; 8],
    grad_pos: [[f32; 4]; 2],
}

struct ViewTex {
    bins: u32,
    epoch: u64,
    texture: wgpu::Texture,
    ubuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

pub struct SpectrogramGpu {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    views: HashMap<u64, ViewTex>,
}

pub fn init_gpu(rs: &egui_wgpu::RenderState) {
    let device = &rs.device;
    let src = format!("{}{}", gpu::fullscreen_vs(), include_str!("spectrogram.wgsl"));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("spectrogram"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("spectrogram"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            gpu::uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
        ],
    });
    let pipeline = gpu::pipeline(
        device,
        "spectrogram",
        &shader,
        "vs_full",
        "fs_spec",
        &[&bgl],
        SCENE_FORMAT,
        Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
    );
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("spectrogram"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    rs.renderer.write().callback_resources.insert(SpectrogramGpu { pipeline, bgl, sampler, views: HashMap::new() });
}

struct SpecCallback {
    id: u64,
    size: [u32; 2],
    fx: FxParams,
    bins: u32,
    epoch: u64,
    slices: Vec<(u32, Vec<u8>)>,
    u: SpecU,
}

impl egui_wgpu::CallbackTrait for SpecCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(g) = res.get_mut::<SpectrogramGpu>() else { return vec![] };
        if g.views.get(&self.id).is_none_or(|v| v.bins != self.bins || v.epoch != self.epoch) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spectrogram history"),
                size: wgpu::Extent3d { width: self.bins, height: SLICES as u32, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spectrogram u"),
                contents: bytemuck::bytes_of(&self.u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let view = texture.create_view(&Default::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spectrogram"),
                layout: &g.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&g.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: ubuf.as_entire_binding() },
                ],
            });
            g.views.insert(self.id, ViewTex { bins: self.bins, epoch: self.epoch, texture, ubuf, bg });
        }
        let v = &g.views[&self.id];
        for (row, data) in &self.slices {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &v.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: *row, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.bins * 4), rows_per_image: Some(1) },
                wgpu::Extent3d { width: self.bins, height: 1, depth_or_array_layers: 1 },
            );
        }
        queue.write_buffer(&v.ubuf, 0, bytemuck::bytes_of(&self.u));
        let (pipeline, bg) = (g.pipeline.clone(), v.bg.clone());
        gpu::with_fx(res, |fx, _| {
            fx.render(device, queue, encoder, self.id, self.size, self.fx, |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..3, 0..1);
            });
        });
        vec![]
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
        if let Some(fx) = res.get::<gpu::Fx>() {
            fx.composite(pass, self.id);
        }
    }
}
