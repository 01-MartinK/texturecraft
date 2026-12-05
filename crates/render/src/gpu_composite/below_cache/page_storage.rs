use std::mem::size_of;
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use texturecraft_core::Channel;

use super::super::channel_slot;
use super::super::gpu_compositor::upload_composite_buffer;

const RANGE_GROUPS: usize = 4;
const WORKGROUP: u32 = 64;

// Keep these in sync with material_cache_storage.wgsl.
const CONSTANT: u32 = 0;
const UNORM8: u32 = 1;
const UNORM16: u32 = 2;
const SNORM16: u32 = 3;
const HALF: u32 = 4;
const BFLOAT16: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PageParams {
    page: [u32; 4],
    rect: [u32; 4],
    scratch: [u32; 4],
}

impl PageParams {
    fn new([width, height]: [u32; 2]) -> Self {
        Self { page: [width, height, 0, 0], ..Self::zeroed() }
    }

    fn upload(&self, device: &wgpu::Device) -> Result<wgpu::Buffer, String> {
        upload_composite_buffer(device, "tc_material_page_params", bytemuck::bytes_of(self), wgpu::BufferUsages::UNIFORM)
    }
}

pub(in super::super) struct PageCodec {
    classify: wgpu::ComputePipeline,
    pack: wgpu::ComputePipeline,
    restore: wgpu::ComputePipeline,
}

pub(in super::super) struct PendingPage {
    raw: wgpu::Texture,
    size: [u32; 2],
    allow_8_bits: Vec<bool>,
    readback: wgpu::Buffer,
    mapped: Mutex<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

impl PendingPage {
    pub(in super::super) fn bytes(&self) -> u64 {
        let [width, height] = self.size;
        u64::from(width) * u64::from(height) * self.allow_8_bits.len() as u64 * 4 + 2 * self.readback.size()
    }
}

pub(in super::super) struct StoredPage {
    packed: wgpu::Buffer,
    size: [u32; 2],
    planes: u32,
}

impl StoredPage {
    pub(in super::super) fn bytes(&self) -> u64 {
        self.packed.size()
    }
}

pub(in super::super) struct RestoreRegion {
    pub(in super::super) origin: [u32; 2],
    pub(in super::super) size: [u32; 2],
    pub(in super::super) word: u32,
    pub(in super::super) pitch: u32,
    pub(in super::super) plane_words: u32,
}

impl PageCodec {
    pub(in super::super) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tc_material_cache_storage"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/material_cache_storage.wgsl").into()),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self { classify: pipeline("classify_page"), pack: pipeline("pack_page"), restore: pipeline("restore_page") }
    }

    /// Classify each component plane on the GPU. Only the small array of range summaries maps
    /// to the CPU, so the allocator can reserve exactly the bytes the page needs.
    pub(in super::super) fn begin(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: wgpu::Texture,
        size: [u32; 2],
        channels: u32,
    ) -> Result<PendingPage, String> {
        let mut selected: Vec<_> =
            Channel::ALL.into_iter().take(Channel::SHADED_COUNT).filter(|&channel| channels & (1 << channel_slot(channel)) != 0).collect();
        selected.sort_unstable_by_key(|&channel| channel_slot(channel));
        let allow_8_bits: Vec<bool> = selected
            .into_iter()
            .flat_map(|channel| std::iter::repeat_n(matches!(channel, Channel::Roughness | Channel::Metallic), channel.components()))
            .collect();
        let planes = allow_8_bits.len() as u32;
        if planes == 0 || raw.width() != size[0] || raw.height() != size[1] || raw.depth_or_array_layers() != planes {
            return Err("The GPU material cache page does not match the requested layout.".into());
        }

        let readback = crate::gpu_trace::scoped(device, "classifying a GPU material cache page", || {
            let bytes = (planes as usize * RANGE_GROUPS * size_of::<[u32; 2]>()) as u64;
            let stats = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tc_material_page_bounds"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tc_material_page_range_readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params = PageParams::new(size).upload(device)?;
            let raw_view = raw_view(&raw);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_material_page_bounds"),
                layout: &self.classify.get_bind_group_layout(0),
                entries: &[
                    binding(0, params.as_entire_binding()),
                    binding(1, wgpu::BindingResource::TextureView(&raw_view)),
                    binding(2, stats.as_entire_binding()),
                ],
            });
            let mut encoder = encoder(device);
            dispatch(&mut encoder, &self.classify, &group, [RANGE_GROUPS as u32, planes, 1]);
            encoder.copy_buffer_to_buffer(&stats, 0, &readback, 0, bytes);
            queue.submit([encoder.finish()]);
            Ok::<_, String>(readback)
        })??;

        let (send, mapped) = mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |result| drop(send.send(result)));
        Ok(PendingPage { raw, size, allow_8_bits, readback, mapped: Mutex::new(mapped) })
    }

    /// Pack the page on the same queue that produced it and will restore its pixels.
    pub(in super::super) fn finish(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pending: &mut PendingPage,
        available_bytes: u64,
    ) -> Option<Result<StoredPage, String>> {
        if let Err(error) = device.poll(wgpu::PollType::Poll) {
            return Some(Err(error.to_string()));
        }
        match pending.mapped.get_mut().unwrap_or_else(PoisonError::into_inner).try_recv() {
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("The GPU material cache classification was interrupted.".into())),
            Ok(Err(error)) => Some(Err(error.to_string())),
            Ok(Ok(())) => Some(self.pack_page(device, queue, pending, available_bytes)),
        }
    }

    fn pack_page(&self, device: &wgpu::Device, queue: &wgpu::Queue, pending: &PendingPage, available_bytes: u64) -> Result<StoredPage, String> {
        let planes = pending.allow_8_bits.len() as u32;
        let [width, height] = pending.size;
        let area = width * height;
        let (headers, words) = {
            let data = pending.readback.slice(..).get_mapped_range().map_err(|error| error.to_string())?;
            let bounds: &[[u32; 2]] = bytemuck::try_cast_slice(&data).map_err(|error| error.to_string())?;
            page_layout(bounds, &pending.allow_8_bits, area)
        };
        pending.readback.unmap();
        let size = u64::from(words) * size_of::<u32>() as u64;
        if size > available_bytes {
            return Err("The GPU cache budget has no room for another material page.".into());
        }

        crate::gpu_trace::scoped(device, "storing a GPU material cache page", || {
            let packed = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tc_material_cache_page"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params = (words > 2 * planes).then(|| PageParams::new(pending.size).upload(device)).transpose()?;
            queue.write_buffer(&packed, 0, bytemuck::cast_slice(&headers));
            if let Some(params) = params {
                let raw_view = raw_view(&pending.raw);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tc_pack_material_page"),
                    layout: &self.pack.get_bind_group_layout(0),
                    entries: &[
                        binding(0, params.as_entire_binding()),
                        binding(1, wgpu::BindingResource::TextureView(&raw_view)),
                        binding(3, packed.as_entire_binding()),
                    ],
                });
                let mut encoder = encoder(device);
                dispatch(&mut encoder, &self.pack, &group, [area.div_ceil(2 * WORKGROUP), planes, 1]);
                queue.submit([encoder.finish()]);
            }
            Ok(StoredPage { packed, size: pending.size, planes })
        })?
    }

    pub(in super::super) fn restore(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        page: &StoredPage,
        scratch: &wgpu::Buffer,
        target: RestoreRegion,
    ) -> Result<(), String> {
        let mut params = PageParams::new(page.size);
        params.rect = [target.origin[0], target.origin[1], target.size[0], target.size[1]];
        params.scratch = [target.word, target.pitch, target.plane_words, 0];
        let params = params.upload(device)?;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tc_restore_material_page"),
            layout: &self.restore.get_bind_group_layout(0),
            entries: &[binding(0, params.as_entire_binding()), binding(4, page.packed.as_entire_binding()), binding(5, scratch.as_entire_binding())],
        });
        dispatch(encoder, &self.restore, &group, [target.size[0].div_ceil(8), target.size[1].div_ceil(8), page.planes]);
        Ok(())
    }
}

fn unsort(key: u32) -> u32 {
    if key & (1 << 31) != 0 { key ^ (1 << 31) } else { !key }
}

fn page_layout(bounds: &[[u32; 2]], allow_8_bits: &[bool], area: u32) -> (Vec<[u32; 2]>, u32) {
    let mut offset = 2 * allow_8_bits.len() as u32;
    let headers = bounds
        .as_chunks::<RANGE_GROUPS>()
        .0
        .iter()
        .zip(allow_8_bits)
        .map(|(groups, &allow_8_bits)| {
            let [low, high] = groups.iter().fold([u32::MAX, 0], |[low, high], &[lo, hi]| [low.min(lo), high.max(hi)]).map(unsort);
            if low == high {
                return [CONSTANT, low];
            }

            let (low, high) = (f32::from_bits(low), f32::from_bits(high));
            let mode = if low >= 0.0 && high <= 1.0 {
                if allow_8_bits { UNORM8 } else { UNORM16 }
            } else if low >= -1.0 && high <= 1.0 {
                SNORM16
            } else if low >= -65504.0 && high <= 65504.0 {
                HALF
            } else {
                BFLOAT16
            };
            let header = [mode, offset];
            offset += area.div_ceil(if mode == UNORM8 { 4 } else { 2 });
            header
        })
        .collect();
    (headers, offset)
}

fn raw_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn binding(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn encoder(device: &wgpu::Device) -> wgpu::CommandEncoder {
    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_material_cache_storage") })
}

fn dispatch(encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, group: &wgpu::BindGroup, [x, y, z]: [u32; 3]) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(x, y, z);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::headless::Headless;

    #[test]
    fn material_page_compacts_constant_and_byte_planes_and_restores_a_subregion() {
        let Some(gpu) = Headless::for_required_tests() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let size = [9, 7];
        let area = size[0] * size[1];
        let planes = 7;
        let channels = [Channel::BaseColor, Channel::AmbientOcclusion, Channel::Roughness, Channel::Metallic, Channel::Height]
            .into_iter()
            .map(|channel| 1 << channel_slot(channel))
            .fold(0, |mask, bit| mask | bit);
        let fixture = |plane, texel| {
            let t = texel as f32 / (area - 1) as f32;
            match plane {
                0 => 0.321234,
                1 => t,
                2 => 0.0,
                3 => -80000.0 + 240000.0 * t,
                4 => t * 0.8,
                5 => 1.0 - t,
                _ => 0.7 - 1.5 * t,
            }
        };
        let raw = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tc_material_cache_raw_fixture"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: planes },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pixels: Vec<u32> = (0..planes).flat_map(|plane| (0..area).map(move |texel| fixture(plane, texel).to_bits())).collect();
        queue.write_texture(
            raw.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size[0] * 4), rows_per_image: Some(size[1]) },
            raw.size(),
        );
        let codec = PageCodec::new(device);
        let mut pending = codec.begin(device, queue, raw, size, channels).unwrap();
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        let page = codec.finish(device, queue, &mut pending, u64::MAX).unwrap().unwrap();
        let all_varying_planes_at_16_bits = u64::from(planes * 2 + (planes - 2) * area.div_ceil(2)) * 4;
        assert!(page.bytes() < all_varying_planes_at_16_bits);

        let [x, y] = [1, 2];
        let [width, height] = [3, 2];
        let (base, pitch, plane_words) = (2, 5, 15);
        let bytes = u64::from(base + planes * plane_words) * 4;
        let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage, mapped_at_creation: false });
        let scratch = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut encoder = encoder(device);
        codec.restore(device, &mut encoder, &page, &scratch, RestoreRegion { origin: [x, y], size: [width, height], word: base, pitch, plane_words }).unwrap();
        encoder.copy_buffer_to_buffer(&scratch, 0, &staging, 0, bytes);
        queue.submit([encoder.finish()]);
        let (send, received) = mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| drop(send.send(result)));
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        received.recv().unwrap().unwrap();
        let data = staging.slice(..).get_mapped_range().unwrap();
        let pixels: &[f32] = bytemuck::cast_slice(&data);
        let tolerances = [0.0, 1.0 / 65535.0, 0.0, 512.0, 0.5 / 255.0 + f32::EPSILON, 0.5 / 255.0 + f32::EPSILON, 1.0 / 32767.0];
        for plane in 0..planes {
            for row in 0..height {
                for col in 0..width {
                    let expected = fixture(plane, (y + row) * size[0] + x + col);
                    let actual = pixels[(base + plane * plane_words + row * pitch + col) as usize];
                    assert!((actual - expected).abs() <= tolerances[plane as usize], "plane {plane}: got {actual}, expected {expected}");
                }
            }
        }
    }
}
