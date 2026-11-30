use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;

use super::super::CompositeProgram;
use super::pipeline_features::PipelineFeatures;
use super::pipeline_slot::PipelineSlot;
use super::pipeline_variants::PipelineVariants;

pub(in crate::gpu_composite) struct CompositePipelines {
    pub(super) supports_curvature: bool,
    pub(super) supports_id: bool,
    variants: BTreeMap<PipelineFeatures, PipelineVariants>,
}

/// The pipelines a compositor uses: its own, or when `shared` (a compositor on the device tests
/// share, [`crate::headless::Headless::for_tests`]) one set for every such compositor, so a test
/// does not compile the variants an earlier one compiled (llvmpipe keeps what it compiled until
/// the process ends, and compiling dominates its tests' time).
pub(in crate::gpu_composite) fn shared(shared: bool, supports_curvature: bool, supports_id: bool) -> Arc<Mutex<CompositePipelines>> {
    #[cfg(all(any(test, feature = "test-support"), not(target_arch = "wasm32")))]
    if shared {
        static SHARED: std::sync::OnceLock<Arc<Mutex<CompositePipelines>>> = std::sync::OnceLock::new();
        return SHARED.get_or_init(|| Arc::new(Mutex::new(CompositePipelines::new(supports_curvature, supports_id)))).clone();
    }

    #[cfg(not(all(any(test, feature = "test-support"), not(target_arch = "wasm32"))))]
    let _ = shared;
    Arc::new(Mutex::new(CompositePipelines::new(supports_curvature, supports_id)))
}

impl CompositePipelines {
    pub(in crate::gpu_composite) fn new(supports_curvature: bool, supports_id: bool) -> Self {
        Self { supports_curvature, supports_id, variants: BTreeMap::new() }
    }

    /// Start compiling `program`'s pipelines without waiting (`get` returns them once ready).
    pub(in crate::gpu_composite) fn prewarm(&mut self, device: &wgpu::Device, layout: &wgpu::PipelineLayout, program: &CompositeProgram) {
        let _ = self.get(device, layout, program, !cfg!(target_arch = "wasm32"));
    }

    /// The program's compose and prepare pipelines; None while one still compiles (new ones
    /// compile on worker threads when `asynchronous`: the viewport keeps its last result), an
    /// error when a worker's compile failed.
    pub(in crate::gpu_composite) fn get(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        program: &CompositeProgram,
        asynchronous: bool,
    ) -> Result<Option<(wgpu::ComputePipeline, Option<wgpu::ComputePipeline>)>, String> {
        let features = PipelineFeatures::of(program);
        let supports_curvature = self.supports_curvature;
        let supports_id = self.supports_id;
        let variants = self.variants.entry(features).or_insert_with(|| PipelineVariants {
            module: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tc_gpu_composite"),
                source: wgpu::ShaderSource::Wgsl(features.source(supports_curvature, supports_id).into()),
            }),
            render: [None, None],
            prepare: [None, None],
        });
        let module = variants.module.clone();
        let pipeline = |entry: &'static str, label: &'static str, grouped: bool| {
            let compile = {
                let (device, layout, module) = (device.clone(), layout.clone(), module.clone());
                move || {
                    #[cfg(not(target_arch = "wasm32"))]
                    let started = std::time::Instant::now();
                    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions { constants: &features.constants(grouped), ..Default::default() },
                        cache: None,
                    });
                    #[cfg(not(target_arch = "wasm32"))]
                    log::debug!("GPU pipeline {label} compiled in {:.1} ms ({:?})", started.elapsed().as_secs_f64() * 1000.0, device.adapter_info().backend);
                    pipeline
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if asynchronous {
                let (sender, compiled) = mpsc::sync_channel(1);
                rayon::spawn(move || {
                    // Report panics from the device error handler as a failed compilation
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(compile)).map_err(|panic| {
                        let message = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()));
                        format!("GPU pipeline {label} failed to compile: {}", message.unwrap_or_default())
                    });
                    let _ = sender.send(result);
                });
                return PipelineSlot::Compiling(compiled);
            }

            PipelineSlot::Ready(compile())
        };

        let grouped = program.groups.depth != 0;
        let render = variants.render[usize::from(grouped)].get_or_insert_with(|| pipeline("compose", "tc_gpu_composite", grouped)).ready(!asynchronous)?;

        // Only material anchors need the group structure in the prepare pass
        let grouped_capture = grouped && features.material_anchors;
        let prepare = match features.spatial {
            true => match variants.prepare[usize::from(grouped_capture)]
                .get_or_insert_with(|| pipeline("prepare_filter", "tc_spatial_source", grouped_capture))
                .ready(!asynchronous)?
            {
                Some(prepare) => Some(prepare),
                None => return Ok(None),
            },
            false => None,
        };
        Ok(render.map(|render| (render, prepare)))
    }
}
