//! Filled rectangles drawn into a view's scene, colored per bar or by a vertical gradient.

use std::collections::HashMap;

use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt as _;

use super::{SCENE_FORMAT, pipeline, storage_entry, uniform_entry};
use crate::theme::Gradient;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bar {
    /// x0, y0, x1, y1 in NDC.
    pub rect: [f32; 4],
    /// Straight-alpha color; alpha 0 = use the batch gradient.
    pub color: [f32; 4],
}

pub struct BarBatch {
    pub bars: Vec<Bar>,
    pub gradient: Gradient,
    /// NDC y range the gradient spans (bottom → top).
    pub y_range: [f32; 2],
    pub opacity: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BarsU {
    y_bottom: f32,
    y_top: f32,
    opacity: f32,
    grad_count: u32,
    grad_colors: [[f32; 4]; 8],
    grad_pos: [[f32; 4]; 2],
}

struct Slot {
    ubuf: wgpu::Buffer,
    sbuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    count: u32,
    last_used: std::time::Instant,
}

pub struct Bars {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    slots: HashMap<(u64, u32), Slot>,
}

impl Bars {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bars"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bars.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bars"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_entry(1, wgpu::ShaderStages::VERTEX),
            ],
        });
        let pipeline = pipeline(
            device,
            "bars",
            &shader,
            "vs",
            "fs",
            &[&bgl],
            SCENE_FORMAT,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        Bars { bgl, pipeline, slots: HashMap::new() }
    }

    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: (u64, u32), batch: &BarBatch) {
        let (grad_colors, grad_pos, grad_count) = batch.gradient.gpu();
        let u = BarsU {
            y_bottom: batch.y_range[0],
            y_top: batch.y_range[1],
            opacity: batch.opacity,
            grad_count,
            grad_colors,
            grad_pos,
        };
        // Drop buffers of views that stopped drawing (removed modules). Runs before the
        // create-if-missing check so a pruned slot is simply recreated.
        self.slots.retain(|_, s| s.last_used.elapsed() < std::time::Duration::from_secs(10));
        let bytes: &[u8] = bytemuck::cast_slice(&batch.bars);
        let needed = (bytes.len() as u64).max(32);
        if self.slots.get(&key).is_none_or(|s| s.sbuf.size() < needed) {
            let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bars u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let sbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bars"),
                size: needed.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bars"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sbuf.as_entire_binding() },
                ],
            });
            self.slots.insert(key, Slot { ubuf, sbuf, bg, count: 0, last_used: std::time::Instant::now() });
        }
        let slot = self.slots.get_mut(&key).expect("created above");
        slot.last_used = std::time::Instant::now();
        queue.write_buffer(&slot.ubuf, 0, bytemuck::bytes_of(&u));
        if !bytes.is_empty() {
            queue.write_buffer(&slot.sbuf, 0, bytes);
        }
        slot.count = batch.bars.len() as u32;
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, key: (u64, u32)) {
        let Some(slot) = self.slots.get(&key) else { return };
        if slot.count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &slot.bg, &[]);
        pass.draw(0..6, 0..slot.count);
    }
}
