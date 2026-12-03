use crate::BakeError;
use texturecraft_geom::glam::Vec2;

/// Hardest brush edge: a fully hard edge would divide by zero in the falloff
const MAX_HARDNESS: f32 = 0.999;
/// Dab spacing along a stroke as a share of the brush radius, so dabs overlap into a line
const DAB_SPACING_PER_RADIUS: f32 = 0.25;
/// Smallest dab spacing in UV units
const MIN_DAB_SPACING: f32 = 1e-5;

#[derive(Clone, Debug, PartialEq)]
pub struct BakePaintMap {
    pub width: u32,
    pub height: u32,
    /// Values in 0..=1 over the texture set UV atlas
    pub values: Vec<f32>,
}

impl BakePaintMap {
    pub fn constant(value: f32) -> BakePaintMap {
        BakePaintMap { width: 1, height: 1, values: vec![value] }
    }

    pub fn validate(&self) -> Result<(), BakeError> {
        let invalid = |m: &str| Err(BakeError::Invalid(m.into()));
        let texels = u64::from(self.width) * u64::from(self.height);
        if self.width == 0 || self.height == 0 || self.values.len() as u64 != texels {
            return invalid("the bake paint map's size doesn't match its values");
        }
        if self.values.iter().any(|v| !v.is_finite()) {
            return invalid("the bake paint map has a value that is not a finite number");
        }
        Ok(())
    }

    pub fn resized(&self, width: u32, height: u32) -> Result<BakePaintMap, BakeError> {
        if width == 0 || height == 0 {
            return Err(BakeError::Invalid(format!("a {width} × {height} bake paint map has no texels")));
        }

        let mut values = crate::texel_buffer(width, height, 1, 0.0)?;
        for (y, row) in values.chunks_mut(width as usize).enumerate() {
            let v = (y as f32 + 0.5) / height as f32;
            for (x, value) in row.iter_mut().enumerate() {
                *value = self.sample(Vec2::new((x as f32 + 0.5) / width as f32, v));
            }
        }
        Ok(BakePaintMap { width, height, values })
    }

    pub fn paint(&mut self, points: &[Vec2], radius: f32, value: f32, hardness: f32, strength: f32) -> Result<(), BakeError> {
        let ok = radius.is_finite() && radius > 0.0 && value.is_finite() && hardness.is_finite() && strength.is_finite();
        if !ok || points.iter().any(|p| !p.is_finite()) {
            return Err(BakeError::Invalid("the bake brush needs finite numbers and a radius above 0".into()));
        }
        self.validate()?;
        let (value, hardness, strength) = (value.clamp(0.0, 1.0), hardness.clamp(0.0, MAX_HARDNESS), strength.clamp(0.0, 1.0));
        let step = (radius * DAB_SPACING_PER_RADIUS).max(MIN_DAB_SPACING);
        for (i, p) in points.iter().enumerate() {
            match i.checked_sub(1).and_then(|j| points.get(j)) {
                Some(prev) => {
                    let dabs = ((*p - *prev).length() / step).ceil().max(1.0);

                    // Only dabs that can reach the map are visited, so a stroke far off it costs nothing
                    let Some((enter, leave)) = segment_within_reach(*prev, *p, radius) else { continue };
                    let first = (f64::from(enter) * f64::from(dabs)).ceil().max(1.0) as u64;
                    let last = (f64::from(leave) * f64::from(dabs)).floor().min(f64::from(dabs)) as u64;
                    for k in first..=last {
                        self.dab(*prev + (*p - *prev) * (k as f32 / dabs), radius, value, hardness, strength);
                    }
                }
                None => self.dab(*p, radius, value, hardness, strength),
            }
        }
        Ok(())
    }

    fn dab(&mut self, c: Vec2, radius: f32, value: f32, hardness: f32, strength: f32) {
        let (w, h) = (self.width as usize, self.height as usize);
        let x0 = (((c.x - radius) * w as f32).floor().max(0.0)) as usize;
        let x1 = (((c.x + radius) * w as f32).ceil().min(w as f32)).max(0.0) as usize;
        let y0 = (((c.y - radius) * h as f32).floor().max(0.0)) as usize;
        let y1 = (((c.y + radius) * h as f32).ceil().min(h as f32)).max(0.0) as usize;
        for y in y0..y1 {
            let dv = (y as f32 + 0.5) / h as f32 - c.y;
            for x in x0..x1 {
                let du = (x as f32 + 0.5) / w as f32 - c.x;
                let t = (du * du + dv * dv).sqrt() / radius;
                if t >= 1.0 {
                    continue;
                }
                let fall = if t <= hardness {
                    1.0
                } else {
                    let k = (1.0 - t) / (1.0 - hardness);
                    k * k * (3.0 - 2.0 * k)
                };
                if let Some(v) = self.values.get_mut(y * w + x) {
                    *v += (value - *v) * fall * strength;
                }
            }
        }
    }

    pub fn sample(&self, uv: Vec2) -> f32 {
        let (w, h) = (self.width.max(1) as usize, self.height.max(1) as usize);
        if !uv.is_finite() {
            return 0.0;
        }
        let x = (uv.x.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, w as f32 - 1.0);
        let y = (uv.y.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let v = |xx: usize, yy: usize| self.values.get(yy * w + xx).copied().unwrap_or(0.0);
        let top = v(x0, y0) * (1.0 - fx) + v(x1, y0) * fx;
        let bottom = v(x0, y1) * (1.0 - fx) + v(x1, y1) * fx;
        (top * (1.0 - fy) + bottom * fy).clamp(0.0, 1.0)
    }
}

/// The part of the segment `from`..`to` (as fractions 0..=1 of its length) whose dabs of `radius` can touch the 0..1 UV square; None when none can
fn segment_within_reach(from: Vec2, to: Vec2, radius: f32) -> Option<(f32, f32)> {
    let (low, high) = (-radius, 1.0 + radius);
    let delta = to - from;
    let (mut enter, mut leave) = (0.0f32, 1.0f32);
    for (start, change) in [(from.x, delta.x), (from.y, delta.y)] {
        if change == 0.0 {
            if !(low..=high).contains(&start) {
                return None;
            }
            continue;
        }

        let (a, b) = ((low - start) / change, (high - start) / change);
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
    }
    (enter <= leave).then_some((enter, leave))
}
