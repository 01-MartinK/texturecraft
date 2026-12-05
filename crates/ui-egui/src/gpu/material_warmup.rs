use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Weak, mpsc};
use std::time::{Duration, Instant};

use texturecraft_engine::Session;
use texturecraft_engine::geom::glam::Vec2;
use texturecraft_engine::session::DISPLAY_PADDING;
use texturecraft_engine::texel::TILE;
use texturecraft_render::gpu_composite::{CompositeProgram, CompositeRegion, MATERIAL_CACHE_PAGE, MaterialCacheJob, MaterialCacheState};

use crate::viewport::MaterialPriority;

use super::LayerId;

type Page = (u32, u32);
type Extent = (u32, u32);

/// Keep one selected material's preparation and at most one submitted page.
#[derive(Default)]
pub(super) struct MaterialWarmup {
    preparation: Option<Preparation>,
    flight: Option<InFlight>,
    paused: bool,
}

struct Preparation {
    scope: WarmScope,
    memory_budget_mb: u32,
    program: WarmProgram,
    refused: bool,
    retry: RetryBackoff,
}

enum WarmProgram {
    Building(mpsc::Receiver<Option<Prepared>>),
    Prepared(Prepared),
    Unsupported,
}

struct Prepared {
    program: Arc<CompositeProgram>,
    pages: BTreeSet<Page>,
    completed: Vec<Page>,
    watch: Option<MaterialCacheJob>,
    extent: Extent,
    shift: u32,
}

struct InFlight {
    scope: WarmScope,
    program: Arc<CompositeProgram>,
    page: Page,
    job: MaterialCacheJob,
    dispatch: Arc<AtomicU8>,
}

struct WarmScope {
    identity: Weak<()>,
    ts: usize,
    shift: u32,
}

#[derive(Default)]
struct RetryBackoff {
    delay: Duration,
    deadline: Option<Instant>,
}

pub(super) struct WarmSubmission {
    pub(super) ts: usize,
    pub(super) program: Arc<CompositeProgram>,
    pub(super) job: MaterialCacheJob,
    dispatch: Arc<AtomicU8>,
}

const QUEUED: u8 = 0;
const SUBMITTED: u8 = 1;
const RETIRED: u8 = 2;

impl InFlight {
    fn submission(&self) -> WarmSubmission {
        WarmSubmission { ts: self.scope.ts, program: self.program.clone(), job: self.job.clone(), dispatch: self.dispatch.clone() }
    }

    fn retire(&self) {
        self.dispatch.store(RETIRED, Ordering::Release);
    }
}

impl WarmSubmission {
    pub(super) fn begin(&self) -> bool {
        self.dispatch.compare_exchange(QUEUED, SUBMITTED, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }
}

impl WarmScope {
    fn of(selection: WarmSelection<'_>) -> Self {
        Self { identity: Arc::downgrade(selection.identity), ts: selection.ts, shift: selection.shift }
    }

    fn matches(&self, other: &Self) -> bool {
        self.ts == other.ts && self.shift == other.shift && self.identity.ptr_eq(&other.identity)
    }
}

impl RetryBackoff {
    fn failed(&mut self, now: Instant) {
        // A busy device can recover after another renderer releases its allocations.
        // Let it settle before trying again, even if a camera movement wakes the UI.
        self.delay = (self.delay * 2).clamp(Duration::from_millis(100), Duration::from_secs(2));
        self.deadline = Some(now + self.delay);
    }

    fn remaining(&self, now: Instant) -> Duration {
        self.deadline.map_or(Duration::ZERO, |deadline| deadline.saturating_duration_since(now))
    }
}

impl Prepared {
    fn evicted(&self) -> bool {
        self.watch.as_ref().is_some_and(|job| matches!(job.state(), MaterialCacheState::Retry))
    }
}

impl MaterialWarmup {
    pub(super) fn pending(&self) -> bool {
        !self.paused
            && self.preparation.as_ref().is_some_and(|preparation| {
                !preparation.refused
                    && match &preparation.program {
                        WarmProgram::Building(_) => true,
                        WarmProgram::Prepared(prepared) => !prepared.pages.is_empty() || self.flight.is_some() || prepared.evicted(),
                        WarmProgram::Unsupported => false,
                    }
            })
    }

    pub(super) fn poll_after(&self) -> Option<Duration> {
        let preparation = self.preparation.as_ref()?;
        self.pending().then(|| preparation.retry.remaining(Instant::now()).max(Duration::from_millis(16)))
    }

    pub(super) fn wants_priority(&self, identity: Option<&Arc<()>>, memory_budget_mb: u32) -> bool {
        let Some(identity) = identity else { return true };
        let same_generation = self
            .preparation
            .as_ref()
            .is_some_and(|preparation| preparation.scope.identity.as_ptr() == Arc::as_ptr(identity) && preparation.memory_budget_mb == memory_budget_mb);
        !same_generation || self.pending()
    }

    fn keep_scope(&mut self, scope: Option<&WarmScope>) {
        if self.flight.as_ref().is_some_and(|flight| scope.is_none_or(|scope| !flight.scope.matches(scope)))
            && let Some(flight) = self.flight.take()
        {
            flight.retire();
        }
        if self.preparation.as_ref().is_some_and(|preparation| scope.is_none_or(|scope| !preparation.scope.matches(scope))) {
            self.preparation = None;
        }
    }

    fn finish_page(&mut self, now: Instant) {
        let Some(flight) = &self.flight else { return };
        let state = flight.job.state();
        let dropped = flight.dispatch.load(Ordering::Acquire) == QUEUED && Arc::strong_count(&flight.dispatch) == 1;
        if matches!(state, MaterialCacheState::Pending) && !dropped {
            return;
        }
        let Some(flight) = self.flight.take() else { return };
        let Some(preparation) = self.preparation.as_mut().filter(|preparation| preparation.scope.matches(&flight.scope)) else { return };
        let WarmProgram::Prepared(prepared) = &mut preparation.program else { return };
        match state {
            MaterialCacheState::Retry => {
                prepared.pages.insert(flight.page);
                preparation.retry.failed(now);
            }
            MaterialCacheState::Pending => {
                prepared.pages.insert(flight.page);
            }
            MaterialCacheState::Ready => {
                prepared.completed.push(flight.page);
                prepared.watch.get_or_insert(flight.job);
                preparation.retry = RetryBackoff::default();
            }
            MaterialCacheState::Refused => {
                prepared.pages.insert(flight.page);
                preparation.refused = true;
            }
        }
    }

    pub(super) fn plan(&mut self, session: &Session, selection: Option<WarmSelection<'_>>, demand: WarmDemand<'_>) -> Option<WarmSubmission> {
        let now = Instant::now();
        let scope = selection.map(WarmScope::of);
        self.keep_scope(scope.as_ref());
        self.finish_page(now);
        self.paused = session.stroke_active() || demand.paused || selection.is_none();
        let (selection, scope) = selection.zip(scope)?;
        if self.paused {
            return None;
        }

        if self.preparation.is_none() {
            self.preparation = Some(Preparation {
                scope: WarmScope::of(selection),
                memory_budget_mb: selection.memory_budget_mb,
                program: prepare_on_worker(session, selection).map_or(WarmProgram::Unsupported, WarmProgram::Building),
                refused: false,
                retry: RetryBackoff::default(),
            });
        }

        if !demand.can_submit {
            return None;
        }
        if let Some(flight) = &mut self.flight {
            if flight.dispatch.load(Ordering::Acquire) != SUBMITTED {
                return None;
            }
            flight.dispatch = Arc::default();
            return Some(flight.submission());
        }
        let preparation = self.preparation.as_mut()?;
        if preparation.memory_budget_mb != selection.memory_budget_mb {
            preparation.memory_budget_mb = selection.memory_budget_mb;
            preparation.refused = false;
            preparation.retry = RetryBackoff::default();
        }
        if preparation.refused || !preparation.retry.remaining(now).is_zero() {
            return None;
        }
        if let WarmProgram::Building(worker) = &preparation.program {
            match worker.try_recv() {
                Ok(prepared) => preparation.program = prepared.map_or(WarmProgram::Unsupported, WarmProgram::Prepared),
                Err(mpsc::TryRecvError::Disconnected) => preparation.program = WarmProgram::Unsupported,
                Err(mpsc::TryRecvError::Empty) => return None,
            }
        }
        let WarmProgram::Prepared(prepared) = &mut preparation.program else { return None };
        if prepared.evicted() {
            prepared.pages.extend(prepared.completed.drain(..));
            prepared.watch = None;
        }
        let page = take_page(&mut prepared.pages, prepared.extent, demand.priority, demand.visible_uv)?;
        let (width, height) = prepared.extent;
        let (left, top) = (page.0 * MATERIAL_CACHE_PAGE, page.1 * MATERIAL_CACHE_PAGE);
        let shift = prepared.shift;
        let region = CompositeRegion::from_pixels(
            [left << shift, top << shift],
            [(left + MATERIAL_CACHE_PAGE).min(width) << shift, (top + MATERIAL_CACHE_PAGE).min(height) << shift],
        );
        let job = MaterialCacheJob::new(region);
        let flight = self.flight.insert(InFlight { scope, page, program: prepared.program.clone(), job, dispatch: Arc::default() });
        Some(flight.submission())
    }
}

#[derive(Clone, Copy)]
pub(super) struct WarmSelection<'a> {
    pub(super) ts: usize,
    pub(super) layer: LayerId,
    pub(super) identity: &'a Arc<()>,
    pub(super) shift: u32,
    pub(super) memory_budget_mb: u32,
}

pub(super) struct WarmDemand<'a> {
    pub(super) priority: &'a MaterialPriority,
    pub(super) visible_uv: Option<[Vec2; 2]>,
    pub(super) can_submit: bool,
    pub(super) paused: bool,
}

fn prepare_on_worker(session: &Session, selection: WarmSelection<'_>) -> Option<mpsc::Receiver<Option<Prepared>>> {
    let WarmSelection { ts, layer, identity, shift, .. } = selection;
    let cache = session.caches.get(ts)?;
    let mut project = session.doc.project.clone();
    let stack = &mut project.texture_sets.get_mut(ts)?.stack;
    let boundary = stack.iter().position(|&id| id == layer)?;
    stack.truncate(boundary + 1);
    // Keep an empty draw at the selected root boundary. Its live paint and every higher
    // effect belong to the foreground program only.
    project.layers.get_mut(&layer)?.visible = false;
    let pixels = session.doc.pixels.clone();
    let mesh = session.mesh.clone();
    let baked = session.doc.baked.get(&ts).cloned();
    let images = session.images.clone();
    let identity = identity.clone();
    let gbuf = cache.gbuf.clone();
    let padding = cache.dilation.mixed_coverage();
    let covered = cache.covered_tiles.clone();
    let source = cache.size;
    let extent = ((source.0 >> shift).max(1), (source.1 >> shift).max(1));
    let (send, receive) = mpsc::sync_channel(1);
    rayon::spawn(move || {
        let prepare = || {
            let mut program = CompositeProgram::try_compile_region(&project, &pixels, ts, None).ok()?;
            program.cache_material_below(layer, identity, shift, None);
            if !program.has_material_below() {
                return None;
            }
            let margin = if let Some(padding) = padding {
                program.set_coverage(padding, DISPLAY_PADDING);
                DISPLAY_PADDING
            } else {
                0
            };
            program.set_surface_inputs(&mesh, &gbuf, baked.as_ref()).ok()?;
            program.set_tile_images(&images);
            let pages = occupied_pages(&covered, source, extent, shift, margin);
            Some(Prepared { program: Arc::new(program), pages, completed: Vec::new(), watch: None, extent, shift })
        };
        let _ = send.send(prepare());
    });
    Some(receive)
}

fn occupied_pages(tiles: &[Page], source: Extent, extent: Extent, shift: u32, padding: u32) -> BTreeSet<Page> {
    let step = 1 << shift;
    let bounds = |tile: u32, source: u32, extent: u32| {
        let begin = (tile * TILE).saturating_sub(padding) >> shift;
        let end = ((tile + 1) * TILE).saturating_add(padding).min(source).div_ceil(step).min(extent);
        (begin / MATERIAL_CACHE_PAGE)..end.div_ceil(MATERIAL_CACHE_PAGE)
    };
    let mut pages = BTreeSet::new();
    for &(x, y) in tiles {
        let rows = bounds(y, source.1, extent.1);
        for column in bounds(x, source.0, extent.0) {
            pages.extend(rows.clone().map(|row| (column, row)));
        }
    }
    pages
}

fn take_page(pages: &mut BTreeSet<Page>, extent: Extent, priority: &MaterialPriority, visible_uv: Option<[Vec2; 2]>) -> Option<Page> {
    let page_at = |uv: Vec2| {
        let x = (uv.x * extent.0 as f32) as u32;
        let y = (uv.y * extent.1 as f32) as u32;
        (x.min(extent.0 - 1) / MATERIAL_CACHE_PAGE, y.min(extent.1 - 1) / MATERIAL_CACHE_PAGE)
    };
    if let Some(hover) = priority.hover_uv.filter(|uv| uv.is_finite() && uv.cmpge(Vec2::ZERO).all() && uv.cmple(Vec2::ONE).all()) {
        let (x, y) = page_at(hover);
        if pages.remove(&(x, y)) {
            return Some((x, y));
        }
        for column in x.saturating_sub(1)..=x + 1 {
            for row in y.saturating_sub(1)..=y + 1 {
                if pages.remove(&(column, row)) {
                    return Some((column, row));
                }
            }
        }
    }
    if let Some(page) = priority.camera_tiles.iter().find(|tile| pages.contains(*tile)).copied() {
        pages.remove(&page);
        return Some(page);
    }
    let visible_uv = visible_uv.filter(|[low, high]| low.is_finite() && high.is_finite()).map(|[low, high]| [low.max(Vec2::ZERO), high.min(Vec2::ONE)]);
    if let Some([low, high]) = visible_uv.filter(|[low, high]| low.cmplt(*high).all()) {
        let (min_x, min_y) = page_at(low);
        let (max_x, max_y) = page_at(high);
        for x in min_x..=max_x {
            if let Some(&page) = pages.range((x, min_y)..=(x, max_y)).next() {
                pages.remove(&page);
                return Some(page);
            }
        }
    }
    if priority.camera_pending { None } else { pages.pop_first() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use texturecraft_engine::geom::primitives;

    #[test]
    fn warmup_prioritizes_hover_and_reprioritizes_after_the_camera_moves() {
        let mut pages = BTreeSet::from([(0, 0), (3, 0), (6, 0), (9, 0)]);
        let extent = (10 * MATERIAL_CACHE_PAGE, MATERIAL_CACHE_PAGE);
        let first_view = MaterialPriority { hover_uv: Some(Vec2::new(0.65, 0.5)), camera_tiles: Arc::new(BTreeSet::from([(3, 0)])), camera_pending: false };
        assert_eq!(take_page(&mut pages, extent, &first_view, None), Some((6, 0)));
        let turned = MaterialPriority { hover_uv: None, camera_tiles: Arc::new(BTreeSet::from([(6, 0), (9, 0)])), camera_pending: false };
        assert_eq!(take_page(&mut pages, extent, &turned, None), Some((9, 0)));
        assert_eq!(take_page(&mut pages, extent, &turned, Some([Vec2::new(0.3, 0.0), Vec2::new(0.39, 1.0)])), Some((3, 0)));
        assert_eq!(take_page(&mut pages, extent, &turned, None), Some((0, 0)));
    }

    #[test]
    fn warmup_includes_padding_but_skips_gaps_between_uv_islands() {
        let extent = (8 * MATERIAL_CACHE_PAGE, MATERIAL_CACHE_PAGE);
        let covered = [(MATERIAL_CACHE_PAGE / TILE - 1, 0), (7 * MATERIAL_CACHE_PAGE / TILE, 0)];
        assert_eq!(occupied_pages(&covered, extent, extent, 0, DISPLAY_PADDING), BTreeSet::from([(0, 0), (1, 0), (6, 0), (7, 0)]));
    }

    #[test]
    fn warmup_keeps_the_same_view_paused_and_retires_stale_submissions() {
        let session = Session::new_project("Preparing lower material", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        let program = Arc::new(CompositeProgram::try_compile_region(&session.doc.project, &session.doc.pixels, 0, None).unwrap());
        let selection = WarmSelection { ts: 0, layer: LayerId(0), identity: &Arc::new(()), shift: 0, memory_budget_mb: 0 };
        let changed_identity = WarmSelection { identity: &Arc::new(()), ..selection };
        let priority = MaterialPriority::default();
        let paused = || WarmDemand { priority: &priority, visible_uv: None, can_submit: true, paused: true };
        for replacement in [WarmSelection { ts: 1, ..selection }, changed_identity] {
            let job = MaterialCacheJob::new(CompositeRegion::from_pixels([0, 0], [128, 128]));
            let flight = InFlight { scope: WarmScope::of(selection), program: program.clone(), page: (0, 0), job, dispatch: Arc::default() };
            let queued = flight.submission();
            let mut warmup = MaterialWarmup {
                preparation: Some(Preparation {
                    scope: WarmScope::of(selection),
                    memory_budget_mb: 0,
                    program: WarmProgram::Unsupported,
                    refused: false,
                    retry: RetryBackoff::default(),
                }),
                flight: Some(flight),
                paused: false,
            };
            assert!(warmup.plan(&session, Some(selection), paused()).is_none());
            assert!(warmup.preparation.is_some() && warmup.flight.is_some(), "a temporary view leaves the current generation intact");
            assert!(warmup.plan(&session, Some(replacement), paused()).is_none());
            assert!(warmup.preparation.is_none() && warmup.flight.is_none());
            assert!(!queued.begin(), "a callback can arrive after the preparation was retired");
        }
    }

    #[test]
    fn warmup_waits_longer_after_repeat_allocation_failures_with_a_bounded_delay() {
        let now = Instant::now();
        let mut retry = RetryBackoff::default();
        retry.failed(now);
        let first = retry.remaining(now);
        retry.failed(now);
        assert!(retry.remaining(now) > first);
        for _ in 0..20 {
            retry.failed(now);
        }
        let longest = retry.remaining(now);
        retry.failed(now);
        assert_eq!(retry.remaining(now), longest);
        assert!(retry.remaining(now + longest).is_zero());
    }
}
