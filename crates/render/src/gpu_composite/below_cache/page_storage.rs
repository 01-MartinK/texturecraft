use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use texturecraft_core::Channel;

use super::super::channel_slot;
use super::super::gpu_compositor::upload_composite_buffer;
use super::MATERIAL_CACHE_PAGE;
use crate::cached_pipelines::CachedPipelines as _;

const RANGE_GROUPS: u32 = 4;
const WORKGROUP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PageParams {
    page: [u32; 4],
    rect: [u32; 4],
    scratch: [u32; 4],
}

impl PageParams {
    fn for_batch([width, height]: [u32; 2]) -> Self {
        Self { page: [width, height, width.div_ceil(MATERIAL_CACHE_PAGE), MATERIAL_CACHE_PAGE], ..Self::zeroed() }
    }

    fn upload(&self, device: &wgpu::Device) -> Result<wgpu::Buffer, String> {
        upload_composite_buffer(device, "tc_material_page_params", bytemuck::bytes_of(self), wgpu::BufferUsages::UNIFORM)
    }
}

pub(in super::super) struct PageCodec {
    classify: wgpu::ComputePipeline,
    layout: wgpu::ComputePipeline,
    pack: wgpu::ComputePipeline,
    restore: wgpu::ComputePipeline,
}

pub(in super::super) struct StoredPage {
    // The compressed pages prepared together share one allocation.
    packed: wgpu::Buffer,
    layout: PageLayout,
    planes: u32,
}

struct PageLayout {
    size: [u32; 2],
    header: u32,
}

impl StoredPage {
    pub(super) fn can_restore_together(&self, next: &Self, distance: u32) -> bool {
        self.packed == next.packed && self.layout.size == next.layout.size && next.layout.header == self.layout.header + distance * self.planes * 2
    }

    pub(in super::super) fn allocation(&self) -> &wgpu::Buffer {
        &self.packed
    }

    pub(in super::super) fn use_allocation(&mut self, packed: wgpu::Buffer) {
        self.packed = packed;
    }
}

/// Allocator telemetry collected after the cache is usable. Shader decisions and
/// rendered texels stay on the GPU.
pub(in super::super) struct PendingPackedSize {
    pub(in super::super) allocation: wgpu::Buffer,
    header_bytes: u64,
    readback: wgpu::Buffer,
    mapped: Mutex<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

impl PendingPackedSize {
    pub(in super::super) fn take(&mut self) -> Option<Result<u64, String>> {
        match self.mapped.get_mut().unwrap_or_else(PoisonError::into_inner).try_recv() {
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("The material cache allocator counter was interrupted.".into())),
            Ok(Err(error)) => Some(Err(error.to_string())),
            Ok(Ok(())) => {
                let bytes = self.readback.slice(..).get_mapped_range().map(|bytes| u64::from(bytemuck::pod_read_unaligned::<u32>(&bytes)) * 4);
                self.readback.unmap();
                Some(bytes.map(|payload| self.header_bytes + payload).map_err(|error| error.to_string()))
            }
        }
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
            device.cached_compute_pipeline(wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self { classify: pipeline("classify_page"), layout: pipeline("layout_pages"), pack: pipeline("pack_page"), restore: pipeline("restore_page") }
    }

    /// The capacity required if all enabled component planes vary at 16 bits. Formats and
    /// offsets are chosen on the device. Constant planes receive header words only within
    /// this reservation; absent channels have no planes at all.
    pub(in super::super) fn packed_capacity(size: [u32; 2], planes: u32) -> u64 {
        let pages = page_count(size);
        let columns = size[0].div_ceil(MATERIAL_CACHE_PAGE);
        (0..pages)
            .map(|page| {
                let [width, height] = page_size(page, columns, size);
                u64::from(2 + (width * height).div_ceil(2)) * u64::from(planes) * 4
            })
            .sum()
    }

    /// Encode, lay out and pack the material on the queue that produced it. A later
    /// foreground draw on the same queue can use the result immediately after submission.
    pub(in super::super) fn store(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &wgpu::Texture,
        size: [u32; 2],
        channels: u32,
    ) -> Result<(Vec<StoredPage>, PendingPackedSize), String> {
        let (planes, allow_8_bits) = plane_formats(channels);
        if planes == 0 || raw.width() != size[0] || raw.height() != size[1] || raw.depth_or_array_layers() != planes {
            return Err("The GPU material cache batch does not match the requested layout.".into());
        }

        let pages = page_count(size);
        let (packed, readback) = crate::gpu_trace::scoped(device, "packing GPU material cache pages", || {
            let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
            let storage = wgpu::BufferUsages::STORAGE;
            let from_gpu = storage | wgpu::BufferUsages::COPY_SRC;
            let stats = buffer("tc_material_page_bounds", u64::from(pages) * u64::from(planes) * u64::from(RANGE_GROUPS) * 8, storage);
            let cursor = buffer("tc_material_page_offset", 4, from_gpu);
            let readback = buffer("tc_material_cache_used_bytes", 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
            let packed = buffer("tc_material_cache_batch", Self::packed_capacity(size, planes), from_gpu);
            let mut params = PageParams::for_batch(size);
            params.rect = [allow_8_bits[0], allow_8_bits[1], 2 * pages * planes, 0];
            let params = params.upload(device)?;
            let raw_view = raw_view(raw);
            let raw_binding = || binding(1, wgpu::BindingResource::TextureView(&raw_view));
            let params_binding = || binding(0, params.as_entire_binding());
            let stats_binding = || binding(2, stats.as_entire_binding());
            let packed_binding = || binding(3, packed.as_entire_binding());
            let group = |pipeline: &wgpu::ComputePipeline, entries: &[wgpu::BindGroupEntry<'_>]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries })
            };
            let classify = group(&self.classify, &[params_binding(), raw_binding(), stats_binding()]);
            let layout = group(&self.layout, &[params_binding(), stats_binding(), packed_binding(), binding(6, cursor.as_entire_binding())]);
            let pack = group(&self.pack, &[params_binding(), raw_binding(), packed_binding()]);
            let mut encoder = encoder(device);
            dispatch(&mut encoder, &self.classify, &classify, [RANGE_GROUPS, planes, pages]);
            dispatch(&mut encoder, &self.layout, &layout, [pages.div_ceil(WORKGROUP), planes, 1]);
            let area = size.map(|side| side.min(MATERIAL_CACHE_PAGE)).into_iter().product::<u32>();
            dispatch(&mut encoder, &self.pack, &pack, [area.div_ceil(2 * WORKGROUP), planes, pages]);
            encoder.copy_buffer_to_buffer(&cursor, 0, &readback, 0, 4);
            queue.submit([encoder.finish()]);
            Ok::<_, String>((packed, readback))
        })??;

        let (send, mapped) = mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |result| drop(send.send(result)));
        let pending = PendingPackedSize { allocation: packed.clone(), header_bytes: u64::from(pages * planes) * 8, readback, mapped: Mutex::new(mapped) };
        let columns = size[0].div_ceil(MATERIAL_CACHE_PAGE);
        let stored = (0..pages)
            .map(|page| StoredPage { packed: packed.clone(), layout: PageLayout { size: page_size(page, columns, size), header: page * planes * 2 }, planes })
            .collect();
        Ok((stored, pending))
    }

    pub(in super::super) fn restore(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        page: &StoredPage,
        scratch: &wgpu::Buffer,
        target: RestoreRegion,
    ) -> Result<(), String> {
        let [width, height] = page.layout.size;
        let mut params = PageParams { page: [width, height, page.layout.header, page.planes * 2], ..PageParams::zeroed() };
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

fn page_count(size: [u32; 2]) -> u32 {
    size.into_iter().map(|side| side.div_ceil(MATERIAL_CACHE_PAGE)).product()
}

fn page_size(page: u32, columns: u32, size: [u32; 2]) -> [u32; 2] {
    let origin = [page % columns, page / columns].map(|index| index * MATERIAL_CACHE_PAGE);
    std::array::from_fn(|axis| (size[axis] - origin[axis]).min(MATERIAL_CACHE_PAGE))
}

fn plane_formats(channels: u32) -> (u32, [u32; 2]) {
    let mut selected: Vec<_> = Channel::ALL.into_iter().take(Channel::SHADED_COUNT).filter(|&channel| channels & (1 << channel_slot(channel)) != 0).collect();
    selected.sort_unstable_by_key(|&channel| channel_slot(channel));
    let mut planes = 0;
    let mut allow_8_bits = [0; 2];
    for channel in selected {
        if matches!(channel, Channel::Roughness | Channel::Metallic) {
            allow_8_bits[planes / 32] |= 1 << (planes % 32);
        }
        planes += channel.components();
    }
    (planes as u32, allow_8_bits)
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
    use super::super::{BelowCache, CompositeRegion, MaterialCacheJob};
    use super::*;
    use crate::headless::Headless;

    #[test]
    fn material_batch_compacts_pages_independently_and_restores_subregions() {
        let Some(gpu) = Headless::for_required_tests() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let size = [MATERIAL_CACHE_PAGE + 9, MATERIAL_CACHE_PAGE + 7];
        let area = size[0] * size[1];
        let planes = 7;
        let channels = [Channel::BaseColor, Channel::AmbientOcclusion, Channel::Roughness, Channel::Metallic, Channel::Height]
            .into_iter()
            .map(|channel| 1 << channel_slot(channel))
            .fold(0, |mask, bit| mask | bit);
        let fixture = |plane, texel| {
            let t = texel as f32 / (area - 1) as f32;
            let page_x = texel % size[0] / MATERIAL_CACHE_PAGE;
            let page_y = texel / size[0] / MATERIAL_CACHE_PAGE;
            match plane {
                0 => 0.321234 + 0.125 * (page_x + 2 * page_y) as f32,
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
        let (pages, allocation) = codec.store(device, queue, &raw, size, channels).unwrap();
        assert_eq!(pages.len(), 4);
        assert!(pages.iter().all(|page| page.allocation() == pages[0].allocation()));

        let [x, y] = [1, 2];
        let [width, height] = [3, 2];
        let (base, pitch, plane_words) = (2, 5, 15);
        let segment = planes * plane_words;
        let scratch_bytes = u64::from(base + pages.len() as u32 * segment) * 4;
        let header_bytes = (pages.len() as u64) * u64::from(planes) * 8;
        let buffer = |size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let scratch = buffer(scratch_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(scratch_bytes + header_bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut encoder = encoder(device);
        for (index, page) in pages.iter().enumerate() {
            let target = RestoreRegion { origin: [x, y], size: [width, height], word: base + index as u32 * segment, pitch, plane_words };
            codec.restore(device, &mut encoder, page, &scratch, target).unwrap();
        }
        encoder.copy_buffer_to_buffer(&scratch, 0, &staging, 0, scratch_bytes);
        encoder.copy_buffer_to_buffer(pages[0].allocation(), 0, &staging, scratch_bytes, header_bytes);
        queue.submit([encoder.finish()]);
        let (send, received) = mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| drop(send.send(result)));
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        received.recv().unwrap().unwrap();
        let data = staging.slice(..).get_mapped_range().unwrap();
        let (pixels, headers) = data.split_at(scratch_bytes as usize);
        let pixels: &[f32] = bytemuck::cast_slice(pixels);
        let headers: &[[u32; 2]] = bytemuck::cast_slice(headers);
        // Shader encodings for constant, unsigned 8/16-bit, signed 16-bit and bfloat16.
        let encodings = [0, 2, 0, 5, 1, 1, 3];
        let mut payload = Vec::new();
        for (page, headers) in pages.iter().zip(headers.chunks_exact(planes as usize)) {
            let [width, height] = page.layout.size;
            for (&[encoding, offset], expected) in headers.iter().zip(encodings) {
                assert_eq!(encoding, expected);
                if encoding != 0 {
                    let words = (width * height).div_ceil(if encoding == 1 { 4 } else { 2 });
                    payload.push((offset, words));
                }
            }
        }
        payload.sort_unstable();
        let mut next = (header_bytes / 4) as u32;
        for (offset, words) in payload {
            assert_eq!(offset, next, "the GPU packs varying planes without gaps or overlap");
            next += words;
        }
        assert!(u64::from(next) * 4 < pages[0].allocation().size(), "constant and 8-bit planes occupy fewer words than the reservation");
        let tolerances = [0.0, 1.0 / 65535.0, 0.0, 512.0, 0.5 / 255.0 + f32::EPSILON, 0.5 / 255.0 + f32::EPSILON, 1.0 / 32767.0];
        for page in 0..4 {
            let [left, top] = [page % 2, page / 2].map(|index| index * MATERIAL_CACHE_PAGE);
            for plane in 0..planes {
                for row in 0..height {
                    for col in 0..width {
                        let expected = fixture(plane, (top + y + row) * size[0] + left + x + col);
                        let actual = pixels[(base + page * segment + plane * plane_words + row * pitch + col) as usize];
                        assert!((actual - expected).abs() <= tolerances[plane as usize], "page {page}, plane {plane}: got {actual}, expected {expected}");
                    }
                }
            }
        }
        let mut cache = BelowCache::default();
        let region = CompositeRegion::from_pixels([0, 0], size);
        cache.insert(region, (pages, allocation), MaterialCacheJob::new(region)).unwrap();
        cache.reclaim_unused_capacity(device, queue, u64::MAX);
        assert_eq!(cache.stored_bytes(), u64::from(next) * 4, "idle reclamation keeps only the bytes the GPU wrote");
    }
}
