use std::sync::Arc;

use texturecraft_geom::{Bvh, glam::Vec2};
use texturecraft_paint::EyeDepth;

use crate::{Session, stroke_view::StrokeView};

pub(crate) struct StrokeVisibility {
    mesh_id: u64,
    pub(crate) view: StrokeView,
    bvh: Arc<Bvh>,
    depth: Arc<EyeDepth>,
}

impl Session {
    /// The stroke view's BVH and camera depth; the depth device's error when it reports one.
    pub(crate) fn stroke_visibility(&mut self, viewport: Vec2) -> Result<(Arc<Bvh>, Arc<EyeDepth>), String> {
        let view = if self.painting_paths {
            StrokeView::with_hidden_materials(self.camera, viewport, self.path_hidden_materials.clone())
        } else {
            StrokeView::capture(self.camera, viewport, &self.doc.project.texture_sets)
        };
        let cached = self.stroke_visibility.as_ref().filter(|scene| scene.mesh_id == self.mesh_id);
        if let Some(scene) = cached.filter(|scene| scene.view == view) {
            return Ok((scene.bvh.clone(), scene.depth.clone()));
        }

        let (bvh, depth) = view.visibility(&self.mesh, &self.bvh, cached.map(|scene| (&scene.view, &scene.bvh)), self.depth_device.as_deref())?;
        let depth = Arc::new(depth);
        self.stroke_visibility = Some(StrokeVisibility { mesh_id: self.mesh_id, view, bvh: bvh.clone(), depth: depth.clone() });
        Ok((bvh, depth))
    }
}
