//! Thick anti-aliased polylines drawn into a view's scene.

use std::collections::HashMap;

use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt as _;

use super::{SCENE_FORMAT, pipeline, storage_entry, uniform_entry};

/// One polyline to draw. Points are (x, y) in NDC plus a per-point alpha.
pub struct LineBatch {
    pub color: [f32; 4],
    pub width_px: f32,
    /// Additive blending: overlapping parts get brighter (phosphor look).
    pub additive: bool,
    /// Draw each point as a separate dot instead of connecting them.
    pub dots: bool,
    pub points: Vec<[f32; 4]>,
}

impl LineBatch {
    pub fn new(color: [f32; 4], width_px: f32, additive: bool) -> Self {
        LineBatch { color, width_px, additive, dots: false, points: Vec::new() }
    }
    pub fn push(&mut self, x: f32, y: f32, alpha: f32) {
        self.points.push([x, y, alpha, 0.0]);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LineU {
    color: [f32; 4],
    viewport_px: [f32; 2],
    half_width_px: f32,
    aa: f32,
    dots: u32,
    _pad: [u32; 3],
}

struct Slot {
    ubuf: wgpu::Buffer,
    sbuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    segments: u32,
    additive: bool,
    last_used: std::time::Instant,
}

pub struct Lines {
    bgl: wgpu::BindGroupLayout,
    alpha: wgpu::RenderPipeline,
    additive: wgpu::RenderPipeline,
    slots: HashMap<(u64, u32), Slot>,
}

impl Lines {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lines"),
            source: wgpu::ShaderSource::Wgsl(include_str!("lines.wgsl").into()),
        });
        let vis = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lines"),
            entries: &[uniform_entry(0, vis), storage_entry(1, wgpu::ShaderStages::VERTEX)],
        });
        let alpha = pipeline(
            device,
            "lines",
            &shader,
            "vs",
            "fs",
            &[&bgl],
            SCENE_FORMAT,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let additive = pipeline(device, "lines add", &shader, "vs", "fs", &[&bgl], SCENE_FORMAT, Some(super::ADDITIVE));
        Lines { bgl, alpha, additive, slots: HashMap::new() }
    }

    /// Upload a batch under `key` (view id, batch index). Call during `prepare`, before drawing.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: (u64, u32), batch: &LineBatch, viewport_px: [u32; 2]) {
        let hw = (batch.width_px * 0.5).max(0.5);
        let u = LineU {
            color: batch.color,
            viewport_px: [viewport_px[0] as f32, viewport_px[1] as f32],
            half_width_px: hw + 0.5, // half a pixel extra for the anti-aliased edge
            aa: (1.0 / (hw + 0.5)).min(1.0),
            dots: batch.dots as u32,
            _pad: [0; 3],
        };
        // Drop buffers of views that stopped drawing (removed modules). Runs before the
        // create-if-missing check so a pruned slot is simply recreated.
        self.slots.retain(|_, s| s.last_used.elapsed() < std::time::Duration::from_secs(10));
        let bytes: &[u8] = bytemuck::cast_slice(&batch.points);
        let needed = (bytes.len() as u64).max(16);
        if self.slots.get(&key).is_none_or(|s| s.sbuf.size() < needed) {
            let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lines u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let sbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lines pts"),
                size: needed.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lines"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sbuf.as_entire_binding() },
                ],
            });
            self.slots.insert(key, Slot { ubuf, sbuf, bg, segments: 0, additive: false, last_used: std::time::Instant::now() });
        }
        let slot = self.slots.get_mut(&key).expect("created above");
        slot.last_used = std::time::Instant::now();
        queue.write_buffer(&slot.ubuf, 0, bytemuck::bytes_of(&u));
        if !bytes.is_empty() {
            queue.write_buffer(&slot.sbuf, 0, bytes);
        }
        slot.segments = if batch.dots { batch.points.len() } else { batch.points.len().saturating_sub(1) } as u32;
        slot.additive = batch.additive;
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, key: (u64, u32)) {
        let Some(slot) = self.slots.get(&key) else { return };
        if slot.segments == 0 {
            return;
        }
        pass.set_pipeline(if slot.additive { &self.additive } else { &self.alpha });
        pass.set_bind_group(0, &slot.bg, &[]);
        pass.draw(0..6, 0..slot.segments);
    }
}
