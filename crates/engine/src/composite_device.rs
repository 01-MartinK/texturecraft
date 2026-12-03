//! A renderer can composite small material pictures (shelf and orb previews) on the GPU without
//! the engine depending on wgpu.

use std::sync::Arc;

use texturecraft_compose::{BakedMaps, DisplayKind, ImageStore, PixelStore};
use texturecraft_core::Project;
use texturecraft_geom::{Mesh, UvGBuffer};
use texturecraft_texel::srgb_to_linear;

use crate::gpu_failure::GpuFailure;
use crate::preview::Sample;

/// Texture set `ts` of `project` on `mesh`, at `gbuf`'s size (the set's size)
pub struct CompositeJob<'a> {
    pub project: &'a Project,
    pub ts: usize,
    pub pixels: &'a PixelStore,
    pub mesh: &'a Arc<Mesh>,
    pub gbuf: &'a Arc<UvGBuffer>,
    pub baked: &'a BakedMaps,
    pub images: &'a ImageStore,
}

pub trait CompositeDevice: Send + Sync {
    /// The display maps `kinds` of `job`, row-major at the set's size and packed as
    /// [`texturecraft_compose::tile_bytes`] packs them. A refusal composites on the CPU; a
    /// device error is returned to the caller, not redone on the CPU.
    fn display_maps(&self, job: &CompositeJob, kinds: &[DisplayKind]) -> Result<Vec<Vec<u8>>, GpuFailure>;
}

/// The material values at `texels` composited by `device`: None without a device or when it
/// refuses the material (the caller composites on the CPU); its error when it reports one.
/// Values come from the 8-bit display maps; roughness is the displayed one (1 − glossiness on
/// specular/glossiness sets).
pub(crate) fn samples(device: Option<&dyn CompositeDevice>, job: &CompositeJob, texels: &[(u32, u32)]) -> Result<Option<Vec<Sample>>, String> {
    let Some(device) = device else { return Ok(None) };
    let maps = match device.display_maps(job, &[DisplayKind::BaseColor, DisplayKind::Orm, DisplayKind::Height]) {
        Ok(maps) => maps,
        Err(GpuFailure::Refused(_)) => return Ok(None),
        Err(GpuFailure::Device(error)) => return Err(error),
    };
    let width = job.gbuf.width as usize;
    let texels_in_set = width * job.gbuf.height as usize;
    let [base, orm, height] = maps.as_slice() else { return Err("the GPU returned the wrong display maps".into()) };
    if base.len() != texels_in_set * 4 || orm.len() != texels_in_set * 4 || height.len() != texels_in_set * 8 {
        return Err("the GPU returned display maps of the wrong size".into());
    }
    let byte = |map: &[u8], texel: usize, k: usize| map.get(texel * 4 + k).map_or(0.0, |&value| f32::from(value) / 255.0);
    let samples = texels
        .iter()
        .map(|&(x, y)| {
            let texel = y as usize * width + x as usize;
            let height = height.get(texel * 8..texel * 8 + 2).map_or(0.0, |h| half::f16::from_le_bytes([h[0], h[1]]).to_f32());
            Sample { base: [0, 1, 2].map(|k| srgb_to_linear(byte(base, texel, k))), metallic: byte(orm, texel, 2), roughness: byte(orm, texel, 1), height }
        })
        .collect();
    Ok(Some(samples))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::orb_preview::OrbPreview;

    /// Answers every composite with `failure`, or with mid-gray base color, metallic 1,
    /// roughness 0 and height 0.25 everywhere; counts its composites
    struct FakeDevice {
        failure: Option<GpuFailure>,
        composites: AtomicUsize,
    }

    impl CompositeDevice for FakeDevice {
        fn display_maps(&self, job: &CompositeJob, kinds: &[DisplayKind]) -> Result<Vec<Vec<u8>>, GpuFailure> {
            self.composites.fetch_add(1, Ordering::Relaxed);
            if let Some(failure) = &self.failure {
                return Err(failure.clone());
            }

            let texels = (job.gbuf.width * job.gbuf.height) as usize;
            let height = half::f16::from_f32(0.25).to_le_bytes();
            Ok(kinds
                .iter()
                .map(|kind| match kind {
                    DisplayKind::Orm => [255, 0, 255, 128].repeat(texels),
                    DisplayKind::Height => [height[0], height[1], 0, 0, 0, 0, 0, 0].repeat(texels),
                    _ => [188, 188, 188, 255].repeat(texels),
                })
                .collect())
        }
    }

    fn device(failure: Option<GpuFailure>) -> FakeDevice {
        FakeDevice { failure, composites: AtomicUsize::new(0) }
    }

    /// The shelf's filter preview and the orb's material preview take their values from the device
    #[test]
    fn material_previews_composite_on_the_device() {
        let fake = device(None);
        let filter = crate::preview::filter("levels", 8, Some(&fake)).unwrap().unwrap();
        let mut orb = OrbPreview::new().unwrap();
        orb.set_composite_device(Some(Arc::new(device(None))));
        let material = orb.material("steel_painted_worn", 8).unwrap().unwrap();

        let samples = filter.iter().flatten().copied().chain(material.iter().flatten().map(|pixel| pixel.sample));
        let mut seen = 0;
        for sample in samples {
            assert!((sample.base[0] - srgb_to_linear(188.0 / 255.0)).abs() < 1e-5 && sample.metallic == 1.0 && sample.roughness == 0.0, "{sample:?}");
            assert_eq!(sample.height, 0.25);
            seen += 1;
        }
        assert!(seen > 0 && fake.composites.load(Ordering::Relaxed) == 1);
    }

    /// A device error is returned, not composited on the CPU; a refusal composites on the CPU
    #[test]
    fn a_device_error_fails_the_preview_and_a_refusal_composites_on_the_cpu() {
        let error = GpuFailure::Device("The GPU reported an error in a test".into());
        assert_eq!(crate::preview::filter("levels", 8, Some(&device(Some(error.clone())))).unwrap_err(), error.to_string());
        let mut orb = OrbPreview::new().unwrap();
        orb.set_composite_device(Some(Arc::new(device(Some(error.clone())))));
        assert_eq!(orb.material("steel", 8).unwrap_err(), error.to_string());

        let refused = device(Some(GpuFailure::Refused("a test refusal".into())));
        assert_eq!(crate::preview::filter("levels", 8, Some(&refused)).unwrap(), crate::preview::filter("levels", 8, None).unwrap());
        orb.set_composite_device(Some(Arc::new(device(Some(GpuFailure::Refused("a test refusal".into()))))));
        let on_cpu = orb.material("steel", 8).unwrap();
        orb.set_composite_device(None);
        assert_eq!(on_cpu, orb.material("steel", 8).unwrap());
    }
}
