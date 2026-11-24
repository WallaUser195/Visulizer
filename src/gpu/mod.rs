//! GPU infrastructure shared by views.
//!
//! Every GPU view renders into its own offscreen float texture (the "scene") during
//! `CallbackTrait::prepare`, then composites it into egui's pass during `paint`. That lets the
//! theme apply effects per view:
//! - **trails**: the previous frame is faded instead of cleared (phosphor persistence)
//! - **glow**: a blurred copy of the scene is added on top
//!
//! Drawing primitives live in submodules ([`lines`], [`bars`]) and render into the scene.

pub mod bars;
pub mod lines;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use eframe::egui_wgpu::{self, wgpu};
use wgpu::util::DeviceExt as _;

/// Format of per-view scene textures. Float so additive drawing and slow fades stay smooth.
pub const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const FX_SRC: &str = include_str!("fx.wgsl");

/// The shared full-screen-triangle vertex shader (`vs_full`, output struct `FullOut`).
pub fn fullscreen_vs() -> String {
    shader_part(FX_SRC, "COMMON")
}

/// Extract one `//--- NAME` section of a multi-part shader file.
pub fn shader_part(src: &str, name: &str) -> String {
    let tag = format!("//--- {name}\n");
    let start = src.find(&tag).map(|i| i + tag.len()).unwrap_or_else(|| panic!("shader part {name}"));
    let end = src[start..].find("//--- ").map_or(src.len(), |i| start + i);
    src[start..end].to_string()
}

/// Per-frame effect parameters for one view.
#[derive(Clone, Copy, Debug, Default)]
pub struct FxParams {
    /// Phosphor persistence time constant in seconds; 0 = clear every frame.
    pub trails_secs: f32,
    /// Frame time, for frame-rate-independent fading.
    pub dt: f32,
    /// Glow intensity; 0 = off.
    pub glow: f32,
    /// Glow blur radius in physical pixels.
    pub glow_radius_px: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlurU {
    step: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompU {
    glow: f32,
    _pad: [f32; 3],
}

struct Targets {
    size: [u32; 2],
    scene: wgpu::TextureView,
    glow_a: wgpu::TextureView,
    glow_b: wgpu::TextureView,
    blur_h_u: wgpu::Buffer,
    blur_v_u: wgpu::Buffer,
    comp_u: wgpu::Buffer,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    comp_bg: wgpu::BindGroup,
    /// Scene has valid content from a previous frame (trails can build on it).
    primed: bool,
    last_used: Instant,
}

/// Callback resource holding the shared effect pipelines and every view's offscreen targets.
pub struct Fx {
    fade: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    blur_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    targets: HashMap<u64, Targets>,
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

pub fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

pub fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A render pipeline drawing with no vertex buffers into `format`.
pub fn pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    layouts: &[&wgpu::BindGroupLayout],
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(|l| Some(*l)).collect();
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: shader, entry_point: Some(vs), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs),
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Additive blending (for phosphor-like drawing into the float scene).
pub const ADDITIVE: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

impl Fx {
    fn new(rs: &egui_wgpu::RenderState) -> Self {
        let device = &rs.device;
        let common = shader_part(FX_SRC, "COMMON");
        let module = |name: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(format!("{common}{}", shader_part(FX_SRC, name)).into()),
            })
        };
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx blur"),
            entries: &[tex_entry(0), sampler_entry(1), uniform_entry(2, wgpu::ShaderStages::FRAGMENT)],
        });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx composite"),
            entries: &[tex_entry(0), tex_entry(1), sampler_entry(2), uniform_entry(3, wgpu::ShaderStages::FRAGMENT)],
        });
        let fade_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Constant,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Constant,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let fade = pipeline(device, "fx fade", &module("FADE"), "vs_full", "fs_fade", &[], SCENE_FORMAT, Some(fade_blend));
        let blur = pipeline(device, "fx blur", &module("BLUR"), "vs_full", "fs_blur", &[&blur_bgl], SCENE_FORMAT, None);
        let composite = pipeline(
            device,
            "fx composite",
            &module("COMPOSITE"),
            "vs_full",
            "fs_composite",
            &[&comp_bgl],
            rs.target_format,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fx"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Fx { fade, blur, composite, blur_bgl, comp_bgl, sampler, targets: HashMap::new() }
    }

    fn make_targets(&self, device: &wgpu::Device, size: [u32; 2]) -> Targets {
        let tex = |label: &str, w: u32, h: u32| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: SCENE_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let (w, h) = (size[0], size[1]);
        let scene = tex("fx scene", w, h);
        let glow_a = tex("fx glow a", w / 2, h / 2);
        let glow_b = tex("fx glow b", w / 2, h / 2);
        let ubuf = |label: &str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let zero_blur = BlurU { step: [0.0; 2], _pad: [0.0; 2] };
        let blur_h_u = ubuf("fx blur h", bytemuck::bytes_of(&zero_blur));
        let blur_v_u = ubuf("fx blur v", bytemuck::bytes_of(&zero_blur));
        let comp_u = ubuf("fx comp", bytemuck::bytes_of(&CompU { glow: 0.0, _pad: [0.0; 3] }));
        let blur_bg = |src: &wgpu::TextureView, u: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fx blur"),
                layout: &self.blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: u.as_entire_binding() },
                ],
            })
        };
        let blur_h_bg = blur_bg(&scene, &blur_h_u);
        let blur_v_bg = blur_bg(&glow_a, &blur_v_u);
        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fx composite"),
            layout: &self.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&scene) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&glow_b) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: comp_u.as_entire_binding() },
            ],
        });
        Targets {
            size,
            scene,
            glow_a,
            glow_b,
            blur_h_u,
            blur_v_u,
            comp_u,
            blur_h_bg,
            blur_v_bg,
            comp_bg,
            primed: false,
            last_used: Instant::now(),
        }
    }

    /// Render one view's scene: fade or clear, let `draw` add this frame's content, then glow.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        id: u64,
        size: [u32; 2],
        fx: FxParams,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let size = [size[0].clamp(1, 8192), size[1].clamp(1, 8192)];
        // Drop targets of views that no longer exist.
        self.targets.retain(|_, t| t.last_used.elapsed() < Duration::from_secs(10));
        if self.targets.get(&id).is_none_or(|t| t.size != size) {
            let t = self.make_targets(device, size);
            self.targets.insert(id, t);
        }
        let t = self.targets.get_mut(&id).expect("just inserted");
        t.last_used = Instant::now();

        let trails = fx.trails_secs > 0.0 && t.primed;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fx scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.scene,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: if trails { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            if trails {
                let keep = (-fx.dt.max(0.0) / fx.trails_secs).exp() as f64;
                pass.set_pipeline(&self.fade);
                pass.set_blend_constant(wgpu::Color { r: keep, g: keep, b: keep, a: keep });
                pass.draw(0..3, 0..1);
            }
            draw(&mut pass);
        }
        t.primed = true;

        let glow = fx.glow > 0.0 && fx.glow_radius_px > 0.0;
        if glow {
            let step = fx.glow_radius_px / 4.0;
            let h = BlurU { step: [step / size[0] as f32, 0.0], _pad: [0.0; 2] };
            let v = BlurU { step: [0.0, step / size[1] as f32], _pad: [0.0; 2] };
            queue.write_buffer(&t.blur_h_u, 0, bytemuck::bytes_of(&h));
            queue.write_buffer(&t.blur_v_u, 0, bytemuck::bytes_of(&v));
            for (target, bg) in [(&t.glow_a, &t.blur_h_bg), (&t.glow_b, &t.blur_v_bg)] {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fx blur"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&self.blur);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        let comp = CompU { glow: if glow { fx.glow } else { 0.0 }, _pad: [0.0; 3] };
        queue.write_buffer(&t.comp_u, 0, bytemuck::bytes_of(&comp));
    }

    /// Draw a view's finished scene into egui's render pass (viewport = the view's rect).
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'static>, id: u64) {
        let Some(t) = self.targets.get(&id) else { return };
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &t.comp_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Create all shared GPU resources. Call once at startup.
pub fn init(rs: &egui_wgpu::RenderState) {
    let fx = Fx::new(rs);
    let lines = lines::Lines::new(&rs.device);
    let bars = bars::Bars::new(&rs.device);
    let mut r = rs.renderer.write();
    r.callback_resources.insert(fx);
    r.callback_resources.insert(lines);
    r.callback_resources.insert(bars);
}

/// Physical pixel size of a rect, for sizing a view's scene texture.
pub fn size_px(rect: egui::Rect, ppp: f32) -> [u32; 2] {
    [(rect.width() * ppp).round().max(1.0) as u32, (rect.height() * ppp).round().max(1.0) as u32]
}

/// What a [`SceneCallback`] draws, in order.
pub enum Layer {
    Lines(lines::LineBatch),
    Bars(bars::BarBatch),
}

/// Generic paint callback for views built from lines and bars: renders the layers into the
/// view's scene (with theme effects) and composites it.
pub struct SceneCallback {
    pub id: u64,
    pub size: [u32; 2],
    pub fx: FxParams,
    pub layers: Vec<Layer>,
}

impl egui_wgpu::CallbackTrait for SceneCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        for (i, layer) in self.layers.iter().enumerate() {
            let key = (self.id, i as u32);
            match layer {
                Layer::Lines(b) => {
                    if let Some(l) = res.get_mut::<lines::Lines>() {
                        l.upload(device, queue, key, b, self.size);
                    }
                }
                Layer::Bars(b) => {
                    if let Some(l) = res.get_mut::<bars::Bars>() {
                        l.upload(device, queue, key, b);
                    }
                }
            }
        }
        with_fx(res, |fx, res| {
            let (lines, bars) = (res.get::<lines::Lines>(), res.get::<bars::Bars>());
            fx.render(device, queue, encoder, self.id, self.size, self.fx, |pass| {
                for (i, layer) in self.layers.iter().enumerate() {
                    let key = (self.id, i as u32);
                    match (layer, lines, bars) {
                        (Layer::Lines(_), Some(l), _) => l.draw(pass, key),
                        (Layer::Bars(_), _, Some(b)) => b.draw(pass, key),
                        _ => {}
                    }
                }
            });
        });
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
        if let Some(fx) = res.get::<Fx>() {
            fx.composite(pass, self.id);
        }
    }
}

/// Run `f` with the effects pipeline taken out of the resource map, so `f` can also read the
/// other resources (view pipelines) while `Fx` is borrowed mutably.
pub fn with_fx(res: &mut egui_wgpu::CallbackResources, f: impl FnOnce(&mut Fx, &egui_wgpu::CallbackResources)) {
    if let Some(mut fx) = res.remove::<Fx>() {
        f(&mut fx, res);
        res.insert(fx);
    }
}
