use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Weak, mpsc};
use std::time::{Duration, Instant};

use texturecraft_engine::Session;
use texturecraft_engine::geom::glam::Vec2;
use texturecraft_engine::session::DISPLAY_PADDING;
use texturecraft_engine::texel::TILE;
use texturecraft_render::gpu_composite::{CompositeProgram, CompositeRegion, MATERIAL_CACHE_BATCH, MATERIAL_CACHE_PAGE, MaterialCacheJob, MaterialCacheState};
use texturecraft_render::wgpu;

use crate::viewport::MaterialPriority;

use super::LayerId;

type Page = (u32, u32);
type Extent = (u32, u32);

// Adjacent pages can share the expensive input halo. Keep the hover block smaller
// so the brush's first page is ready sooner and general work still has room to batch.
const HOVER_BATCH: [u32; 2] = [4, 4];
const BACKGROUND_BATCH: [u32; 2] = MATERIAL_CACHE_BATCH;
const IDLE_FRAME_GRACE: Duration = Duration::from_millis(75);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageBlock {
    first: [u32; 2],
    last: [u32; 2],
}

impl PageBlock {
    fn new((x, y): Page) -> Self {
        Self { first: [x, y], last: [x, y] }
    }

    fn aligned((x, y): Page, limits: [u32; 2]) -> Self {
        let first = [x / limits[0] * limits[0], y / limits[1] * limits[1]];
        Self { first, last: [first[0] + limits[0] - 1, first[1] + limits[1] - 1] }
    }

    fn contains(self, (x, y): Page) -> bool {
        (self.first[0]..=self.last[0]).contains(&x) && (self.first[1]..=self.last[1]).contains(&y)
    }

    fn pages(self) -> impl Iterator<Item = Page> {
        (self.first[1]..=self.last[1]).flat_map(move |y| (self.first[0]..=self.last[0]).map(move |x| (x, y)))
    }

    fn smaller(self) -> Option<[u32; 2]> {
        let mut size = [self.last[0] - self.first[0] + 1, self.last[1] - self.first[1] + 1];
        let axis = usize::from(size[1] > size[0]);
        if size[axis] == 1 {
            return None;
        }
        size[axis] = size[axis].div_ceil(2);
        Some(size)
    }

    fn region(self, (width, height): Extent, shift: u32) -> CompositeRegion {
        CompositeRegion::from_pixels(
            self.first.map(|page| (page * MATERIAL_CACHE_PAGE) << shift),
            [(((self.last[0] + 1) * MATERIAL_CACHE_PAGE).min(width)) << shift, (((self.last[1] + 1) * MATERIAL_CACHE_PAGE).min(height)) << shift],
        )
    }
}

/// Keep one selected material's preparation and at most one submitted block.
#[derive(Default)]
pub(super) struct MaterialWarmup {
    preparation: Option<Preparation>,
    worker: Weak<AtomicBool>,
    flight: Option<InFlight>,
    gpu_busy: Arc<AtomicBool>,
    paused: bool,
    idle_deadline: Option<Instant>,
    generation: u64,
    retries: u64,
    evictions: u64,
    max_block_ms: f64,
}

struct Preparation {
    scope: WarmScope,
    memory_budget_mb: u32,
    program: WarmProgram,
    refused: bool,
    retry: RetryBackoff,
    batch_limits: [u32; 2],
}

enum WarmProgram {
    Queued,
    Building(mpsc::Receiver<Option<Prepared>>),
    Prepared(Prepared),
    Unsupported,
}

struct Prepared {
    program: Arc<CompositeProgram>,
    occupied: Arc<BTreeSet<Page>>,
    pages: BTreeSet<Page>,
    completed: Vec<Page>,
    watch: Option<MaterialCacheJob>,
    extent: Extent,
    shift: u32,
}

struct InFlight {
    scope: WarmScope,
    program: Arc<CompositeProgram>,
    block: PageBlock,
    job: MaterialCacheJob,
    dispatch: Arc<AtomicU8>,
    started: Instant,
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
    /// The end of the frame's time: the step may prepare further windows until then
    pub(super) deadline: Instant,
    dispatch: Arc<AtomicU8>,
    gpu_busy: Arc<AtomicBool>,
}

const QUEUED: u8 = 0;
const SUBMITTED: u8 = 1;
const RETIRED: u8 = 2;

impl InFlight {
    fn submission(&self, gpu_busy: &Arc<AtomicBool>, deadline: Instant) -> WarmSubmission {
        WarmSubmission {
            ts: self.scope.ts,
            program: self.program.clone(),
            job: self.job.clone(),
            deadline,
            dispatch: self.dispatch.clone(),
            gpu_busy: gpu_busy.clone(),
        }
    }

    fn retire(&self) {
        self.dispatch.store(RETIRED, Ordering::Release);
    }
}

impl WarmSubmission {
    /// Reserve the slot before the renderer can publish a ready job. The slot is shared
    /// across material selections because retiring a job cannot cancel queued GPU work.
    pub(super) fn begin(&self) -> bool {
        if self.gpu_busy.swap(true, Ordering::AcqRel) {
            return false;
        }
        let current = self.dispatch.compare_exchange(QUEUED, SUBMITTED, Ordering::AcqRel, Ordering::Acquire).is_ok();
        if !current {
            self.gpu_busy.store(false, Ordering::Release);
        }
        current
    }

    /// Let the next cache block wait for the queue without blocking foreground painting.
    pub(super) fn submitted(&self, queue: &wgpu::Queue, ctx: Option<&egui::Context>) {
        if !matches!(self.job.state(), MaterialCacheState::Pending) {
            let (busy, ctx) = (self.gpu_busy.clone(), ctx.cloned());
            queue.on_submitted_work_done(move || {
                busy.store(false, Ordering::Release);
                if let Some(ctx) = ctx {
                    ctx.request_repaint();
                }
            });
        } else {
            self.gpu_busy.store(false, Ordering::Release);
        }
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
    pub(super) fn diagnostics(&mut self) -> String {
        let max_block_ms = std::mem::take(&mut self.max_block_ms);
        let Some(preparation) = &self.preparation else { return "cache=inactive".into() };
        let (phase, ready, queued) = match &preparation.program {
            WarmProgram::Queued | WarmProgram::Building(_) => ("planning", 0, 0),
            WarmProgram::Unsupported => ("unsupported", 0, 0),
            WarmProgram::Prepared(prepared) if prepared.evicted() => ("evicted", 0, prepared.pages.len() + prepared.completed.len()),
            WarmProgram::Prepared(prepared) => {
                let phase = if preparation.refused {
                    "refused"
                } else if self.paused {
                    "paused"
                } else if self.flight.is_some() {
                    "in-flight"
                } else if prepared.pages.is_empty() {
                    "ready"
                } else if preparation.retry.remaining(Instant::now()) > Duration::ZERO {
                    "retry"
                } else {
                    "queued"
                };
                (phase, prepared.completed.len(), prepared.pages.len())
            }
        };
        let flying = self.flight.as_ref().map_or(0, |flight| flight.block.pages().count());
        format!(
            "cache={phase} cache_set={} generation={} pages_ready={ready} pages_queued={queued} pages_in_flight={flying} retries={} evictions={} block_max_wall_ms={max_block_ms:.1}",
            preparation.scope.ts + 1,
            self.generation,
            self.retries,
            self.evictions,
        )
    }

    pub(super) fn pending(&self) -> bool {
        !self.paused
            && self.preparation.as_ref().is_some_and(|preparation| {
                !preparation.refused
                    && match &preparation.program {
                        WarmProgram::Queued | WarmProgram::Building(_) => true,
                        WarmProgram::Prepared(prepared) => !prepared.pages.is_empty() || self.flight.is_some() || prepared.evicted(),
                        WarmProgram::Unsupported => false,
                    }
            })
    }

    pub(super) fn poll_after(&self) -> Option<Duration> {
        let preparation = self.preparation.as_ref()?;
        self.pending().then(|| {
            let now = Instant::now();
            let deferred = self.idle_deadline.map_or(Duration::ZERO, |deadline| deadline.saturating_duration_since(now));
            preparation.retry.remaining(now).max(deferred).max(Duration::from_millis(16))
        })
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
            if let Some(cancelled) = self.worker.upgrade() {
                cancelled.store(true, Ordering::Release);
            }
            self.preparation = None;
            self.idle_deadline = None;
        }
    }

    fn finish_block(&mut self, now: Instant) {
        let Some(flight) = &self.flight else { return };
        let state = flight.job.state();
        let dropped = flight.dispatch.load(Ordering::Acquire) == QUEUED && Arc::strong_count(&flight.dispatch) == 1;
        if self.gpu_busy.load(Ordering::Acquire) || matches!(state, MaterialCacheState::Pending) && !dropped {
            return;
        }
        let Some(flight) = self.flight.take() else { return };
        let Some(preparation) = self.preparation.as_mut().filter(|preparation| preparation.scope.matches(&flight.scope)) else { return };
        let WarmProgram::Prepared(prepared) = &mut preparation.program else { return };
        self.max_block_ms = self.max_block_ms.max(now.saturating_duration_since(flight.started).as_secs_f64() * 1000.0);
        match state {
            MaterialCacheState::Retry => {
                self.retries += 1;
                prepared.pages.extend(flight.block.pages());
                if let Some(limits) = flight.block.smaller() {
                    preparation.batch_limits = limits;
                }
                preparation.retry.failed(now);
            }
            MaterialCacheState::Pending => {
                prepared.pages.extend(flight.block.pages());
            }
            MaterialCacheState::Ready => {
                prepared.completed.extend(flight.block.pages());
                prepared.watch.get_or_insert(flight.job);
                preparation.retry = RetryBackoff::default();
                if prepared.pages.is_empty() {
                    log::info!("GPU paint cache prepared {} pages for texture set {}", prepared.completed.len(), flight.scope.ts + 1);
                }
            }
            MaterialCacheState::Refused => {
                self.retries += 1;
                prepared.pages.extend(flight.block.pages());
                if let Some(limits) = flight.block.smaller() {
                    preparation.batch_limits = limits;
                    preparation.retry.failed(now);
                } else {
                    preparation.refused = true;
                }
            }
        }
    }

    pub(super) fn plan(&mut self, session: &Session, selection: Option<WarmSelection<'_>>, demand: WarmDemand<'_>) -> Option<WarmSubmission> {
        let now = Instant::now();
        let scope = selection.map(WarmScope::of);
        self.keep_scope(scope.as_ref());
        self.finish_block(now);
        self.paused = session.stroke_active() || demand.paused || selection.is_none();
        if self.paused || !demand.foreground_idle {
            self.idle_deadline = None;
        }
        let (selection, scope) = selection.zip(scope)?;
        if self.paused {
            return None;
        }

        if self.preparation.is_none() {
            self.generation += 1;
            self.preparation = Some(Preparation {
                scope: WarmScope::of(selection),
                memory_budget_mb: selection.memory_budget_mb,
                program: WarmProgram::Queued,
                refused: false,
                retry: RetryBackoff::default(),
                batch_limits: BACKGROUND_BATCH,
            });
        }

        if !demand.foreground_idle || self.gpu_busy.load(Ordering::Acquire) {
            return None;
        }
        if let Some(flight) = &mut self.flight {
            if flight.dispatch.load(Ordering::Acquire) != SUBMITTED {
                return None;
            }
            flight.dispatch = Arc::default();
            return Some(flight.submission(&self.gpu_busy, now + demand.time_left));
        }
        let preparation = self.preparation.as_mut()?;
        if preparation.memory_budget_mb != selection.memory_budget_mb {
            preparation.memory_budget_mb = selection.memory_budget_mb;
            preparation.refused = false;
            preparation.retry = RetryBackoff::default();
            preparation.batch_limits = BACKGROUND_BATCH;
        }
        if preparation.refused || !preparation.retry.remaining(now).is_zero() {
            return None;
        }
        if matches!(preparation.program, WarmProgram::Queued) {
            if self.worker.upgrade().is_some() {
                return None;
            }
            let cancelled = Arc::new(AtomicBool::new(false));
            self.worker = Arc::downgrade(&cancelled);
            preparation.program = prepare_on_worker(session, selection, cancelled).map_or(WarmProgram::Unsupported, WarmProgram::Building);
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
            self.evictions += 1;
            prepared.pages.extend(prepared.completed.drain(..));
            prepared.watch = None;
        }
        if prepared.pages.is_empty() {
            return None;
        }
        // A busy CPU frame can consume its budget on every repaint. Once the foreground
        // has been idle for the grace period, let one bounded block make progress.
        if !demand.frame_has_time && now < *self.idle_deadline.get_or_insert(now + IDLE_FRAME_GRACE) {
            return None;
        }
        let block = take_block(&mut prepared.pages, prepared.extent, demand.priority, demand.visible_uv, preparation.batch_limits)?;
        self.idle_deadline = None;
        let job = MaterialCacheJob::new(block.region(prepared.extent, prepared.shift)).with_occupied_pages(prepared.occupied.clone());
        let flight = self.flight.insert(InFlight { scope, block, program: prepared.program.clone(), job, dispatch: Arc::default(), started: now });
        Some(flight.submission(&self.gpu_busy, now + demand.time_left))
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
    pub(super) foreground_idle: bool,
    pub(super) frame_has_time: bool,
    /// What the frame's time budget has left
    pub(super) time_left: Duration,
    pub(super) paused: bool,
}

fn prepare_on_worker(session: &Session, selection: WarmSelection<'_>, cancelled: Arc<AtomicBool>) -> Option<mpsc::Receiver<Option<Prepared>>> {
    let WarmSelection { ts, layer, identity, shift, .. } = selection;
    let cache = session.caches.get(ts)?;
    let mut project = session.doc.project.clone();
    let boundary = super::set_compositor::LowerBoundary::for_layer(&project, ts, layer)?;
    let layer = boundary.layer;
    let stack = &mut project.texture_sets.get_mut(ts)?.stack;
    if let Some(expanded) = boundary.expanded {
        *stack = expanded;
    }
    stack.truncate(boundary.first + 1);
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
            if cancelled.load(Ordering::Acquire) {
                return None;
            }
            let mut program = CompositeProgram::try_compile_region(&project, &pixels, ts, None).ok()?;
            program.cache_material_below(layer, identity, shift, None);
            if cancelled.load(Ordering::Acquire) || !program.has_material_below() {
                return None;
            }
            let margin = if let Some(padding) = padding {
                program.set_coverage(padding, DISPLAY_PADDING);
                DISPLAY_PADDING
            } else {
                0
            };
            program.set_surface_inputs(&mesh, &gbuf, baked.as_ref()).ok()?;
            if cancelled.load(Ordering::Acquire) {
                return None;
            }
            program.set_tile_images(&images);
            let pages = occupied_pages(&covered, source, extent, shift, margin);
            Some(Prepared { program: Arc::new(program), occupied: Arc::new(pages.clone()), pages, completed: Vec::new(), watch: None, extent, shift })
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

fn collect_block(pages: &mut BTreeSet<Page>, seed: Page, limits: [u32; 2], bounds: PageBlock) -> PageBlock {
    let mut block = PageBlock::new(seed);
    for (axis, limit) in limits.into_iter().enumerate() {
        for _ in 1..limit {
            let mut edge = block;
            edge.first[axis] = block.last[axis] + 1;
            edge.last[axis] = edge.first[axis];
            if edge.pages().all(|page| bounds.contains(page) && pages.contains(&page)) {
                block.last[axis] = edge.last[axis];
                continue;
            }
            let Some(before) = block.first[axis].checked_sub(1) else { break };
            edge.first[axis] = before;
            edge.last[axis] = before;
            if !edge.pages().all(|page| bounds.contains(page) && pages.contains(&page)) {
                break;
            }
            block.first[axis] = before;
        }
    }
    for page in block.pages() {
        pages.remove(&page);
    }
    block
}

fn take_block(pages: &mut BTreeSet<Page>, extent: Extent, priority: &MaterialPriority, visible_uv: Option<[Vec2; 2]>, limits: [u32; 2]) -> Option<PageBlock> {
    let page_at = |uv: Vec2| {
        let x = (uv.x * extent.0 as f32) as u32;
        let y = (uv.y * extent.1 as f32) as u32;
        (x.min(extent.0 - 1) / MATERIAL_CACHE_PAGE, y.min(extent.1 - 1) / MATERIAL_CACHE_PAGE)
    };
    if let Some(hover) = priority.hover_uv.filter(|uv| uv.is_finite() && uv.cmpge(Vec2::ZERO).all() && uv.cmple(Vec2::ONE).all()) {
        let (x, y) = page_at(hover);
        let nearby = PageBlock { first: [x.saturating_sub(1), y.saturating_sub(1)], last: [x + 2, y + 2] };
        let seed = if pages.contains(&(x, y)) { Some((x, y)) } else { nearby.pages().find(|page| pages.contains(page)) };
        if let Some(seed) = seed {
            let hover_limits = [limits[0].min(HOVER_BATCH[0]), limits[1].min(HOVER_BATCH[1])];
            return Some(collect_block(pages, seed, hover_limits, nearby));
        }
    }
    if let Some(page) = priority.camera_tiles.iter().find(|tile| pages.contains(*tile)).copied() {
        return Some(collect_block(pages, page, limits, PageBlock::aligned(page, limits)));
    }
    let visible_uv = visible_uv.filter(|[low, high]| low.is_finite() && high.is_finite()).map(|[low, high]| [low.max(Vec2::ZERO), high.min(Vec2::ONE)]);
    if let Some([low, high]) = visible_uv.filter(|[low, high]| low.cmplt(*high).all()) {
        let (min_x, min_y) = page_at(low);
        let (max_x, max_y) = page_at(high);
        for x in min_x..=max_x {
            if let Some(&page) = pages.range((x, min_y)..=(x, max_y)).next() {
                return Some(collect_block(pages, page, limits, PageBlock::aligned(page, limits)));
            }
        }
    }
    // The next camera result can reprioritize the following block. The current view's
    // unfinished sampling need not leave the cache idle.
    let page = pages.first().copied()?;
    Some(collect_block(pages, page, limits, PageBlock::aligned(page, limits)))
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
        assert_eq!(take_block(&mut pages, extent, &first_view, None, BACKGROUND_BATCH), Some(PageBlock::new((6, 0))));
        let turned = MaterialPriority { hover_uv: None, camera_tiles: Arc::new(BTreeSet::from([(6, 0), (9, 0)])), camera_pending: false };
        assert_eq!(take_block(&mut pages, extent, &turned, None, BACKGROUND_BATCH), Some(PageBlock::new((9, 0))));
        assert_eq!(take_block(&mut pages, extent, &turned, Some([Vec2::new(0.3, 0.0), Vec2::new(0.39, 1.0)]), BACKGROUND_BATCH), Some(PageBlock::new((3, 0))));
        assert_eq!(take_block(&mut pages, extent, &turned, None, BACKGROUND_BATCH), Some(PageBlock::new((0, 0))));
    }

    #[test]
    fn warmup_expands_sparse_camera_samples_without_crossing_a_gap() {
        let [columns, rows] = BACKGROUND_BATCH;
        let near = PageBlock { first: [0, 0], last: [columns - 3, rows - 1] };
        let far = PageBlock { first: [columns, 0], last: [2 * columns - 1, rows - 1] };
        let mut pages: BTreeSet<_> = near.pages().chain(far.pages()).collect();
        let remainder = (2 * columns, 0);
        pages.insert(remainder);
        let extent = ((remainder.0 + 1) * MATERIAL_CACHE_PAGE, rows * MATERIAL_CACHE_PAGE);
        let far_sample = (columns + columns / 2, rows / 2);
        let first_view = MaterialPriority { camera_tiles: Arc::new(BTreeSet::from([far_sample])), ..Default::default() };
        let first = take_block(&mut pages, extent, &first_view, None, BACKGROUND_BATCH).unwrap();
        assert_eq!(first, far);

        let turning = MaterialPriority { camera_pending: true, ..Default::default() };
        assert_eq!(take_block(&mut pages, extent, &turning, None, BACKGROUND_BATCH), Some(near));
        assert_eq!(pages, BTreeSet::from([remainder]), "the job leaves unrelated areas queued");
    }

    #[test]
    fn warmup_hover_block_keeps_other_regions_and_prepared_pages_out_of_the_job() {
        let all = PageBlock { first: [0, 0], last: [7, 7] };
        let mut pages: BTreeSet<_> = all.pages().collect();
        pages.remove(&(5, 1));
        let extent = (8 * MATERIAL_CACHE_PAGE, 8 * MATERIAL_CACHE_PAGE);
        let hover = MaterialPriority { hover_uv: Some(Vec2::new(3.5 / 8.0, 1.5 / 8.0)), ..Default::default() };
        let first = take_block(&mut pages, extent, &hover, None, BACKGROUND_BATCH).unwrap();
        assert!(first.contains((3, 1)) && !first.contains((5, 1)));
        assert_eq!(first.pages().count(), 12, "one missing neighbor limits the rectangle without forcing a single page");
        assert!(pages.contains(&(5, 0)) && pages.contains(&(7, 7)), "surrounding pages are still eligible for later work");
    }

    #[test]
    fn warmup_admits_an_idle_block_when_host_frames_consistently_use_their_budget() {
        let session = Session::new_project("Preparing lower material", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        let program = Arc::new(CompositeProgram::try_compile_region(&session.doc.project, &session.doc.pixels, 0, None).unwrap());
        let selection = WarmSelection { ts: 0, layer: LayerId(0), identity: &Arc::new(()), shift: 0, memory_budget_mb: 0 };
        let priority = MaterialPriority::default();
        let demand = |foreground_idle| WarmDemand {
            priority: &priority,
            visible_uv: None,
            foreground_idle,
            frame_has_time: false,
            time_left: Duration::ZERO,
            paused: false,
        };
        let original_pages = BTreeSet::from([(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut warmup = MaterialWarmup {
            preparation: Some(Preparation {
                scope: WarmScope::of(selection),
                memory_budget_mb: 0,
                program: WarmProgram::Prepared(Prepared {
                    program,
                    occupied: Arc::new(original_pages.clone()),
                    pages: original_pages.clone(),
                    completed: Vec::new(),
                    watch: None,
                    extent: (2 * MATERIAL_CACHE_PAGE, 2 * MATERIAL_CACHE_PAGE),
                    shift: 0,
                }),
                refused: false,
                retry: RetryBackoff::default(),
                batch_limits: BACKGROUND_BATCH,
            }),
            ..Default::default()
        };
        assert!(warmup.plan(&session, Some(selection), demand(true)).is_none());
        assert!(warmup.idle_deadline.is_some());

        warmup.idle_deadline = Some(Instant::now());
        assert!(warmup.plan(&session, Some(selection), demand(false)).is_none(), "foreground work takes precedence over an expired deadline");
        assert!(warmup.idle_deadline.is_none());

        assert!(warmup.plan(&session, Some(selection), demand(true)).is_none());
        warmup.idle_deadline = Some(Instant::now());
        warmup.gpu_busy.store(true, Ordering::Release);
        assert!(warmup.plan(&session, Some(selection), demand(true)).is_none(), "earlier GPU work already occupies the background slot");
        warmup.gpu_busy.store(false, Ordering::Release);
        let queued = warmup.plan(&session, Some(selection), demand(true)).expect("an idle frame must eventually admit a batch");
        assert_eq!(warmup.flight.as_ref().unwrap().block.pages().count(), original_pages.len());
        assert!(warmup.idle_deadline.is_none());

        drop(queued);
        assert!(warmup.plan(&session, Some(selection), demand(false)).is_none());
        let preparation = warmup.preparation.as_ref().unwrap();
        let WarmProgram::Prepared(prepared) = &preparation.program else { panic!("preparation disappeared while the display was busy") };
        assert_eq!(prepared.pages, original_pages, "a dropped callback requeues every page in its block");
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
        let paused =
            || WarmDemand { priority: &priority, visible_uv: None, foreground_idle: true, frame_has_time: true, time_left: Duration::ZERO, paused: true };
        for replacement in [WarmSelection { ts: 1, ..selection }, changed_identity] {
            let job = MaterialCacheJob::new(CompositeRegion::from_pixels([0, 0], [128, 128]));
            let flight = InFlight {
                scope: WarmScope::of(selection),
                program: program.clone(),
                block: PageBlock::new((0, 0)),
                job,
                dispatch: Arc::default(),
                started: Instant::now(),
            };
            let gpu_busy = Arc::default();
            let queued = flight.submission(&gpu_busy, Instant::now());
            let mut warmup = MaterialWarmup {
                preparation: Some(Preparation {
                    scope: WarmScope::of(selection),
                    memory_budget_mb: 0,
                    program: WarmProgram::Unsupported,
                    refused: false,
                    retry: RetryBackoff::default(),
                    batch_limits: BACKGROUND_BATCH,
                }),
                flight: Some(flight),
                gpu_busy,
                ..Default::default()
            };
            assert!(warmup.plan(&session, Some(selection), paused()).is_none());
            assert!(warmup.preparation.is_some() && warmup.flight.is_some(), "a temporary view leaves the current generation intact");
            assert!(warmup.plan(&session, Some(replacement), paused()).is_none());
            assert!(warmup.preparation.is_none() && warmup.flight.is_none());
            assert!(!queued.begin(), "a callback can arrive after the preparation was retired");
        }
    }

    #[test]
    fn rapid_selection_changes_keep_only_the_latest_preparation() {
        let session = Session::new_project("Changing selection", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        let active = Arc::new(AtomicBool::new(false));
        let mut warmup = MaterialWarmup { worker: Arc::downgrade(&active), ..Default::default() };
        let priority = MaterialPriority::default();
        let selection = WarmSelection { ts: 0, layer: LayerId(0), identity: &Arc::new(()), shift: 0, memory_budget_mb: 0 };
        let second = WarmSelection { identity: &Arc::new(()), ..selection };
        let demand =
            || WarmDemand { priority: &priority, visible_uv: None, foreground_idle: true, frame_has_time: true, time_left: Duration::ZERO, paused: false };
        warmup.plan(&session, Some(selection), demand());
        warmup.plan(&session, Some(second), demand());
        assert!(active.load(Ordering::Acquire));
        let current = warmup.preparation.as_ref().unwrap();
        assert!(current.scope.matches(&WarmScope::of(second)));
        assert!(matches!(current.program, WarmProgram::Queued));
        drop(active);
        warmup.plan(&session, Some(second), demand());
        assert!(!matches!(warmup.preparation.unwrap().program, WarmProgram::Queued));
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
