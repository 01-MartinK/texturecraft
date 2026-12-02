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
    pub(crate) fn stroke_visibility(&mut self, viewport: Vec2) -> (Arc<Bvh>, Arc<EyeDepth>) {
        // Stored paths use the same mesh whether their texture set is shown or hidden
        let sets = if self.painting_paths { &[][..] } else { &self.doc.project.texture_sets };
        let view = StrokeView::capture(self.camera, viewport, sets);
        let cached = self.stroke_visibility.as_ref().filter(|scene| scene.mesh_id == self.mesh_id);
        if let Some(scene) = cached.filter(|scene| scene.view == view) {
            return (scene.bvh.clone(), scene.depth.clone());
        }

        let (bvh, depth) = view.visibility(&self.mesh, &self.bvh, cached.map(|scene| (&scene.view, &scene.bvh)));
        let depth = Arc::new(depth);
        self.stroke_visibility = Some(StrokeVisibility { mesh_id: self.mesh_id, view, bvh: bvh.clone(), depth: depth.clone() });
        (bvh, depth)
    }
}
