//! Padding of the viewport composite. Uniform UV coverage has no pixels to copy.

use std::collections::BTreeSet;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use texturecraft_compose::{Composite, PaddingMaps, SeamPaddingInput, pad_tiles};
use texturecraft_core::{TextureSet, UvPaddingMode};
use texturecraft_geom::{Mesh, NO_TRI, UvGBuffer};
use texturecraft_texel::DilationMap;

use crate::display_seam_geometry::DisplaySeamGeometry;
use crate::session::DISPLAY_PADDING;

/// The viewport's padding map. Reading the dense map explicitly also works for uniform UVs.
pub struct DisplayPadding {
    dense: Arc<OnceLock<PaddingMaps>>,
    size: (u32, u32),
    mixed: Option<Arc<UvGBuffer>>,
    block: (u32, u32),
    seam_geometry: Option<Arc<DisplaySeamGeometry>>,
    #[cfg(not(target_arch = "wasm32"))]
    worker_started: bool,
    /// All texels covered or all uncovered. Mixed coverage needs the ordinary dilation map.
    uniform: Option<bool>,
}

impl DisplayPadding {
    pub(crate) fn new(mesh: &Arc<Mesh>, set: &TextureSet, gbuf: &Arc<UvGBuffer>, has_coverage: bool, block: (u32, u32)) -> Self {
        let size = (gbuf.width, gbuf.height);
        let uniform = if !has_coverage {
            Some(false)
        } else if !gbuf.tri.contains(&NO_TRI) {
            Some(true)
        } else {
            None
        };
        let mixed = uniform.is_none().then(|| Arc::clone(gbuf));
        let seam_geometry =
            if mixed.is_some() && set.uv_padding == UvPaddingMode::Space3d { DisplaySeamGeometry::new(mesh, set.material).map(Arc::new) } else { None };

        Self {
            dense: Arc::default(),
            size,
            mixed,
            block,
            seam_geometry,
            #[cfg(not(target_arch = "wasm32"))]
            worker_started: false,
            uniform,
        }
    }

    pub(crate) fn apply_to_tiles(&self, output: &mut Composite, tiles: &[(u32, u32)]) -> BTreeSet<(u32, u32)> {
        if self.uniform.is_some() { BTreeSet::new() } else { pad_tiles(output, self.maps(), tiles) }
    }

    /// The same nearest covered source as the dense map, without constructing it for one pick.
    pub(crate) fn source_for_sample(&self, across_seams: bool, x: u32, y: u32) -> Option<(u32, u32)> {
        if let Some(dense) = self.dense.get() {
            return dense.source(across_seams, x, y);
        }

        let gbuf = self.mixed.as_ref()?;
        if across_seams && self.seam_geometry.is_some() {
            return self.maps().source(true, x, y);
        }

        let bounds = |pos: u32, size: u32, block: u32| {
            let block = if block == 0 { u32::MAX } else { block };
            let start = pos / block * block;
            let last = start.saturating_add(block - 1).min(size - 1);
            pos.saturating_sub(DISPLAY_PADDING).max(start)..=pos.saturating_add(DISPLAY_PADDING).min(last)
        };
        let columns = bounds(x, self.size.0, self.block.0);
        bounds(y, self.size.1, self.block.1)
            .flat_map(|sy| columns.clone().map(move |sx| (sx, sy)))
            .filter(|&(sx, sy)| gbuf.tri[(sy * gbuf.width + sx) as usize] != NO_TRI)
            .min_by_key(|&(sx, sy)| (sx.abs_diff(x).max(sy.abs_diff(y)), sy, sx))
    }

    /// Seam continuation needs the CPU when the atlas has uncovered texels.
    pub fn needs_seam_padding(&self) -> bool {
        self.seam_geometry.is_some()
    }

    /// Whether every texel has a surface sample and the display needs no padding.
    pub fn fully_covered(&self) -> bool {
        self.uniform == Some(true)
    }

    /// Share the UV coverage so GPU display can calculate padding without the CPU map.
    pub fn mixed_coverage(&self) -> Option<Arc<UvGBuffer>> {
        self.mixed.clone()
    }

    /// Whether applying CPU viewport padding can proceed without waiting for the dense map.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn is_ready(&self) -> bool {
        self.mixed.is_none() || self.dense.get().is_some()
    }

    /// Start the dense CPU fallback on a worker so the viewport can keep drawing.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prepare_on_worker(&mut self) {
        if self.worker_started || self.is_ready() {
            return;
        }

        let Some(gbuf) = self.mixed.as_ref() else { return };
        let (gbuf, dense, block) = (Arc::downgrade(gbuf), Arc::downgrade(&self.dense), self.block);
        let seam_geometry = self.seam_geometry.as_ref().map(Arc::downgrade);
        self.worker_started = true;
        rayon::spawn(move || {
            let (Some(dense), Some(gbuf)) = (dense.upgrade(), gbuf.upgrade()) else { return };
            let seam_geometry = seam_geometry.and_then(|geometry| geometry.upgrade());
            dense.get_or_init(|| mixed_sources(&gbuf, block, seam_geometry.as_deref()));
        });
    }

    pub(crate) fn bytes(&self) -> usize {
        self.dense.get().map_or(0, PaddingMaps::bytes)
    }

    pub(crate) fn maps(&self) -> &PaddingMaps {
        self.dense.get_or_init(|| {
            if let Some(gbuf) = &self.mixed {
                return mixed_sources(gbuf, self.block, self.seam_geometry.as_deref());
            }

            let (width, height) = self.size;
            let texel_count = width as usize * height as usize;
            let src = if self.uniform == Some(true) { (0..texel_count as u32).collect() } else { vec![texturecraft_texel::dilate::NONE; texel_count] };
            PaddingMaps::from_flat(DilationMap { width, height, src })
        })
    }
}

impl Deref for DisplayPadding {
    type Target = DilationMap;

    fn deref(&self) -> &Self::Target {
        &self.maps().flat
    }
}

fn mixed_sources(gbuf: &UvGBuffer, block: (u32, u32), seam_geometry: Option<&DisplaySeamGeometry>) -> PaddingMaps {
    let seams = seam_geometry.map(|geometry| SeamPaddingInput::with_material_seams(&geometry.mesh, geometry.material, &gbuf.tri, &geometry.seams));
    let mode = if seams.is_some() { UvPaddingMode::Space3d } else { UvPaddingMode::Space2d };
    PaddingMaps::new(mode, &gbuf.coverage_mask(), (gbuf.width, gbuf.height), Some(DISPLAY_PADDING), block, seams.as_ref())
}
