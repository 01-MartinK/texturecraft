use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use texturecraft_geom::{Mesh, glam::Vec2};
use texturecraft_paint::{BrushSettings, screen_point, triangle_scan_texels};

use crate::{stroke_view::StrokeView, uv_stroke_state::dab_upper_bound};

use super::{PaintPlacement, RecordedPaint, RecordedUvDab, ReplayScene, UvSample, WorldPaint};

#[derive(Clone, Copy)]
pub(super) struct ReplayBudget<'a> {
    pub(super) dabs: u64,
    pub(super) texel_visits: u64,
    pub(super) geometry_visits: u64,
    pub(super) planning_geometry_visits: u64,
    pub(super) view: Option<&'a StrokeView>,
    pub(super) cancel: &'a AtomicBool,
}

impl<'a> ReplayBudget<'a> {
    pub(super) fn reserve(&mut self, operation: &'a RecordedPaint, size: (u32, u32), scene: &ReplayScene<'_>) -> bool {
        match &operation.placement {
            PaintPlacement::Uv { dabs: Some(dabs), .. } => self.reserve_uv_dabs(dabs, size),
            PaintPlacement::Uv { samples, .. } => self.reserve_uv(&operation.settings, samples, size),
            PaintPlacement::World { world } => self.reserve_world(world, size, scene),
        }
    }

    fn pay(&mut self, dabs: u64, texels: u64, geometry: u64) -> bool {
        if self.cancel.load(Relaxed) || dabs > self.dabs || texels > self.texel_visits || geometry > self.geometry_visits {
            return false;
        }

        self.dabs -= dabs;
        self.texel_visits -= texels;
        self.geometry_visits -= geometry;
        true
    }

    fn reserve_uv(&mut self, settings: &BrushSettings, samples: &[UvSample], (width, height): (u32, u32)) -> bool {
        let size = Vec2::new(width as f32, height as f32);
        let mut last = None;
        for &[u, v, pressure] in samples {
            let uv = Vec2::new(u, v);
            let radius = settings.uv_stamp_radius(pressure);
            let dabs = dab_upper_bound(settings, last, uv, radius);
            let extent = Vec2::splat(radius * size.x * 1.42);
            let previous = last.unwrap_or(uv) * size;
            let point = uv * size;
            let low = previous.min(point) - extent;
            let high = previous.max(point) + extent;
            let clipped_span = high.min(size) - low.max(Vec2::ZERO);
            let per_dab = if radius > 0.0 && clipped_span.min_element() > 0.0 {
                // The rasterizer rounds the low and high edges independently
                let footprint = ((extent * 2.0).min(clipped_span) + Vec2::splat(2.0)).min(size).ceil();
                footprint.x as u64 * footprint.y as u64
            } else {
                0
            };
            let texels = dabs.saturating_mul(per_dab);
            if !self.pay(dabs, texels, 0) {
                return false;
            }

            last = Some(uv);
        }
        true
    }

    fn reserve_uv_dabs(&mut self, dabs: &[RecordedUvDab], (width, height): (u32, u32)) -> bool {
        let size = Vec2::new(width as f32, height as f32);
        dabs.iter().all(|dab| {
            let stamp = dab.stamp();
            let center = stamp.center * size;
            let radius = stamp.radius * size.x * 1.42;
            let low = (center - radius).floor().clamp(Vec2::ZERO, size);
            let high = (center + radius).ceil().clamp(Vec2::ZERO, size);
            let span = (high - low).as_uvec2();
            self.pay(1, u64::from(span.x) * u64::from(span.y), 0)
        })
    }

    fn reserve_world(&mut self, world: &'a WorldPaint, size: (u32, u32), scene: &ReplayScene<'_>) -> bool {
        if !self.pay(world.dabs.len() as u64, 0, 0) || !self.reserve_view(&world.view, scene.mesh) {
            return false;
        }

        let mut planning_visits = self.planning_geometry_visits;
        let fits = world.dabs.iter().filter(|dab| dab.radius > 0.0).all(|dab| {
            let extent = dab.world_extent();
            scene.bvh.query_box_with_budget(dab.center - extent, dab.center + extent, &mut planning_visits, |triangle| {
                // Count all candidates before material filtering to bound the later raster scan
                self.pay(0, triangle_scan_texels(scene.mesh, triangle, size), 1 + scene.mesh.submeshes.len() as u64)
            })
        });
        self.planning_geometry_visits = planning_visits;

        fits
    }

    fn reserve_view(&mut self, view: &'a StrokeView, mesh: &Mesh) -> bool {
        if self.view == Some(view) {
            return true;
        }

        let (width, height) = view.size;
        let base_cost = mesh.vertex_count().saturating_add(mesh.triangle_count()) as u64;
        if base_cost > self.planning_geometry_visits || !self.pay(0, u64::from(width) * u64::from(height), base_cost) {
            return false;
        }

        self.planning_geometry_visits -= base_cost;

        // Screen-space triangle bounds upper-bound camera-depth rasterization
        let size = Vec2::new(width as f32, height as f32);
        let view_proj = view.camera.view_proj(size.x / size.y);
        let screen: Vec<_> = mesh.positions.iter().map(|point| screen_point(view_proj, *point, size)).collect();
        for triangle in 0..mesh.triangle_count() {
            let Some([a, b, c]) = mesh.tri(triangle) else { continue };
            let (Some(Some(a)), Some(Some(b)), Some(Some(c))) = (screen.get(a), screen.get(b), screen.get(c)) else { continue };
            let low = a.min(*b).min(*c).floor().max(Vec2::ZERO);
            let high = a.max(*b).max(*c).ceil().min(size);
            let extent = (high - low).max(Vec2::ZERO).as_uvec2();
            if !self.pay(0, u64::from(extent.x) * u64::from(extent.y), 0) {
                return false;
            }
        }
        self.view = Some(view);
        true
    }
}
