//! A bounded, disposable material image for a viewport with a cold composite.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use texturecraft_compose::{BakedMaps, Composite, DisplayKind, ImageStore, Inputs, PixelStore, all_tiles, composite_tiles, kinds_for, tile_bytes};
use texturecraft_core::{AoMixing, Channel, Project};
use texturecraft_geom::{Mesh, UvGBuffer};
use texturecraft_texel::TILE;

use crate::Session;
use crate::composite_device::{CompositeDevice, CompositeJob};
use crate::gpu_failure::GpuFailure;

/// Packed display maps, sampled across the entire atlas before full-size tiles arrive.
pub struct MaterialOverview {
    pub size: (u32, u32),
    pub maps: Vec<(DisplayKind, Vec<u8>)>,
}

/// An owned copy of what one texture set's overview reads, so it can be made off the UI thread
/// ([`OverviewSnapshot::render`])
pub struct OverviewSnapshot {
    ts: usize,
    /// The set's size halved this many times (the overview's step is 2^shift texels)
    shift: u32,
    /// The project as the viewport shows it (a soloed layer alone)
    project: Project,
    pixels: PixelStore,
    baked: BakedMaps,
    images: ImageStore,
    mesh: Arc<Mesh>,
    /// The set's G-buffer at its full size
    gbuf: Arc<UvGBuffer>,
    /// The coverage the viewport pads UV islands from, when it pads from one
    padding: Option<Arc<UvGBuffer>>,
}

impl Session {
    /// Evaluate the ordinary material stack on a small UV grid, sharing its source pixels,
    /// images and bakes. This never enters a paint, undo or export cache.
    pub fn material_overview(&self, ts: usize, max_edge: u32) -> Option<MaterialOverview> {
        self.overview_snapshot(ts, max_edge)?.on_cpu()
    }

    /// What [`Self::material_overview`] reads, owned: render it on another thread
    pub fn overview_snapshot(&self, ts: usize, max_edge: u32) -> Option<OverviewSnapshot> {
        let set = self.doc.project.texture_sets.get(ts)?;
        let (w, h) = set.size();
        let limit = max_edge.clamp(TILE, 256);
        let mut shift = 0;
        while w.max(h) >> shift > limit {
            shift += 1;
        }
        let cache = self.caches.get(ts)?;
        Some(OverviewSnapshot {
            ts,
            shift,
            project: self.solo_view().unwrap_or_else(|| self.doc.project.clone()),
            pixels: self.doc.pixels.clone(),
            baked: self.doc.baked.get(&ts).cloned().unwrap_or_default(),
            images: self.images.clone(),
            mesh: self.mesh.clone(),
            gbuf: cache.gbuf.clone(),
            padding: cache.dilation.mixed_coverage(),
        })
    }
}

impl OverviewSnapshot {
    /// The overview composited on `device` when given (at the set's size halved by the
    /// overview's step, reading every step-th texel); without a device, or when it refuses the
    /// material, on the CPU. A device error is returned, not redone on the CPU. Once `cancel`
    /// is set the device stops before its next composite and nothing composites on the CPU.
    pub fn render(&self, device: Option<&dyn CompositeDevice>, cancel: Option<&AtomicBool>) -> Result<MaterialOverview, String> {
        if let Some(device) = device {
            match self.on_device(device, cancel) {
                Ok(overview) => return Ok(overview),
                Err(GpuFailure::Refused(_)) if cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) => return Err("the overview was cancelled".into()),
                Err(GpuFailure::Refused(_)) => {}
                Err(GpuFailure::Device(error)) => return Err(error),
            }
        }

        if cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
            return Err("the overview was cancelled".into());
        }
        self.on_cpu().ok_or_else(|| "the texture set no longer exists".to_string())
    }

    fn on_device(&self, device: &dyn CompositeDevice, cancel: Option<&AtomicBool>) -> Result<MaterialOverview, GpuFailure> {
        let set = self.project.texture_sets.get(self.ts).ok_or_else(|| GpuFailure::Refused("the texture set no longer exists".into()))?;
        let job = CompositeJob {
            project: &self.project,
            ts: self.ts,
            pixels: &self.pixels,
            mesh: &self.mesh,
            gbuf: &self.gbuf,
            baked: &self.baked,
            images: &self.images,
            shift: self.shift,
            padding: self.padding.as_ref().map(|coverage| (coverage, crate::session::DISPLAY_PADDING)),
            cancel,
        };
        let kinds: Vec<DisplayKind> = kinds_for(&set.channel_list()).collect();
        let (size, maps) = device.display_maps(&job, &kinds)?;

        // The renderer may halve beyond the overview's step for its texture limit; the viewport
        // seeds an overview of at most 256 texels a side
        if size.0 == 0 || size.1 == 0 || size.0.max(size.1) > 256 || maps.len() != kinds.len() {
            return Err(GpuFailure::Refused("the GPU overview is not the overview's size".into()));
        }
        Ok(MaterialOverview { size, maps: kinds.into_iter().zip(maps).collect() })
    }

    /// The overview on the CPU: the set's G-buffer sampled at block centres, composited with the
    /// reduced block scales and padded as the viewport pads
    fn on_cpu(&self) -> Option<MaterialOverview> {
        let set = self.project.texture_sets.get(self.ts)?;
        let (w, h) = set.size();
        let step = 1 << self.shift;
        let (width, height) = ((w / step).max(1), (h / step).max(1));
        let source = &self.gbuf;

        // Reuse the full UV raster to avoid traversing the mesh again for an overview
        let positions = (0..height).flat_map(|y| {
            (0..width).map(move |x| {
                let sx = ((x as u64 * 2 + 1) * w as u64 / (2 * width as u64)) as usize;
                let sy = ((y as u64 * 2 + 1) * h as u64 / (2 * height as u64)) as usize;
                sy * w as usize + sx
            })
        });
        let (tri, bary) =
            positions.map(|i| (source.tri.get(i).copied().unwrap_or(texturecraft_geom::NO_TRI), source.bary.get(i).copied().unwrap_or_default())).unzip();
        let gbuf = Arc::new(UvGBuffer { width, height, tri, bary, overlaps: 0, shared_surfaces: false });
        let channels = set.channel_list();
        let scales = set.block_scales().at_reduced_resolution(step);
        let inputs = Inputs {
            project: &self.project,
            ts: self.ts,
            mesh: &self.mesh,
            gbuf: &gbuf,
            pixels: &self.pixels,
            baked: &self.baked,
            block_scales: scales.clone(),
            preview: None,
            images: &self.images,
            bounds: self.mesh.bounds(),
        };
        let mut composite = Composite { block_scales: scales, ..Composite::with_size(&channels, width, height) };
        let tiles = all_tiles(width, height);
        composite_tiles(&inputs, &mut composite, &tiles);
        let (block_width, block_height) = set.block_size();
        let block = ((block_width / step).max(1), (block_height / step).max(1));
        let has_coverage = gbuf.tri.iter().any(|&triangle| triangle != texturecraft_geom::NO_TRI);
        let padding = crate::session::DisplayPadding::new(&self.mesh, set, &gbuf, has_coverage, block);
        padding.apply_to_tiles(&mut composite, &tiles);
        let maps = pack_overview(&composite, &self.baked, set.ao_mixing, &channels, &tiles);
        Some(MaterialOverview { size: (width, height), maps })
    }
}

fn pack_overview(composite: &Composite, baked: &BakedMaps, ao_mixing: AoMixing, channels: &[Channel], tiles: &[(u32, u32)]) -> Vec<(DisplayKind, Vec<u8>)> {
    let (width, height) = (composite.resolution, composite.height);
    kinds_for(channels)
        .map(|kind| {
            let stride = kind.bytes_per_texel();
            let mut image = vec![0; width as usize * height as usize * stride];
            for &(tx, ty) in tiles {
                let data = tile_bytes(composite, baked, ao_mixing, kind, tx, ty);
                let (left, top) = (tx * TILE, ty * TILE);
                let row_bytes = (width - left).min(TILE) as usize * stride;
                for (row, src) in data.chunks_exact(TILE as usize * stride).take((height - top) as usize).enumerate() {
                    let offset = ((top as usize + row) * width as usize + left as usize) * stride;
                    image[offset..offset + row_bytes].copy_from_slice(&src[..row_bytes]);

                    // A preview tile can span several mixed-resolution UDIM blocks
                    if kind == DisplayKind::Extra {
                        for (x, px) in image[offset..offset + row_bytes].chunks_exact_mut(stride).enumerate() {
                            px[3] = (-32.0 * composite.block_scales.at(left + x as u32, top + row as u32).log2()).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
            (kind, image)
        })
        .collect()
}
