//! Reading the entries of a project file on several threads.
//!
//! Decompressing the baked maps and paint layers dominates opening a large project, and every
//! entry decodes on its own. On native targets each worker opens its own view of the archive and
//! decodes whole entries, largest first; the caller then applies the results in archive order, so
//! the project, its warnings and the error it reports are the same as with one thread. A worker
//! that hits an error makes the others skip entries after it, as a one-pass read stops there.
//! Once the decoded entries use up the project open limit, workers start no more entries; the
//! caller reads any entry left over itself, so a load never holds much more than the limit.

use std::io::{Read, Seek};

use zip::ZipArchive;

use super::{Charged, Payload};
use crate::Result;

/// Opens another view of the archive being loaded, for one worker.
pub(super) type Open<'a, O> = dyn Fn() -> Result<ZipArchive<craft_zip::MetadataReader<O>>> + Sync + 'a;

/// Threads a load of `entries` entries uses: the cores file work may take (Settings › Resources ›
/// Cores kept for the UI), at least one. The web reads on one thread.
pub(super) fn workers(entries: usize) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        cores.saturating_sub(super::reserved_cores()).max(1).min(entries)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = entries;
        1
    }
}

/// Decode every entry of `zip` on `workers` threads, in archive order. `None` for one worker
/// (and on the web): the caller then reads the entries itself.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn decode_all<R: Read + Seek, O: Read + Seek>(
    zip: &ZipArchive<R>,
    open: &Open<'_, O>,
    workers: usize,
    limit_bytes: u64,
    decode: impl Fn(&mut ZipArchive<craft_zip::MetadataReader<O>>, usize) -> Charged<Payload> + Sync,
) -> Option<Vec<Option<Charged<Payload>>>> {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    let workers = workers.min(zip.len());
    if workers <= 1 {
        return None;
    }

    // Largest first, so the biggest map does not start last and leave the other workers idle
    let mut order: Vec<usize> = (0..zip.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(zip.by_index_data(index).map_or(0, |entry| entry.compressed_size())));

    let next = AtomicUsize::new(0);
    // Lowest index of an entry that failed: later entries are never applied
    let first_error = AtomicUsize::new(usize::MAX);
    // Bytes the decoded entries charge; past the limit, the in-order pass reads what is left
    let charged = AtomicU64::new(0);
    let over_limit = AtomicBool::new(false);
    let results: Vec<Mutex<Option<Charged<Payload>>>> = (0..zip.len()).map(|_| Mutex::new(None)).collect();
    let store = |index: usize, result: Charged<Payload>| {
        if result.1.is_err() {
            first_error.fetch_min(index, Ordering::Relaxed);
        }
        if charged.fetch_add(result.0, Ordering::Relaxed).saturating_add(result.0) > limit_bytes {
            over_limit.store(true, Ordering::Relaxed);
        }
        if let Some(slot) = results.get(index) {
            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(result);
        }
    };

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut archive = None;
                while let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if over_limit.load(Ordering::Relaxed) {
                        return;
                    }
                    if index > first_error.load(Ordering::Relaxed) {
                        continue;
                    }

                    if archive.is_none() {
                        match open() {
                            Ok(opened) => archive = Some(opened),
                            Err(error) => {
                                store(index, (0, Err(error)));
                                continue;
                            }
                        }
                    }
                    let Some(zip) = archive.as_mut() else { continue };

                    let result = catch_unwind(AssertUnwindSafe(|| decode(zip, index)))
                        .unwrap_or_else(|_| (0, Err(crate::malformed(super::KIND, "the parser failed on this file"))));
                    store(index, result);
                }
            });
        }
    });

    Some(results.into_iter().map(|slot| slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner)).collect())
}

#[cfg(target_arch = "wasm32")]
pub(super) fn decode_all<R: Read + Seek, O: Read + Seek>(
    _zip: &ZipArchive<R>,
    _open: &Open<'_, O>,
    _workers: usize,
    _limit_bytes: u64,
    _decode: impl Fn(&mut ZipArchive<craft_zip::MetadataReader<O>>, usize) -> Charged<Payload> + Sync,
) -> Option<Vec<Option<Charged<Payload>>>> {
    None
}

/// One open file that several readers share, each with its own position: reads go to an offset,
/// so the workers of one load never move each other's position or see another file at the path.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(super) struct SharedFile {
    file: std::sync::Arc<std::fs::File>,
    len: u64,
    position: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl SharedFile {
    pub(super) fn new(file: std::fs::File) -> std::io::Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self { file: std::sync::Arc::new(file), len, position: 0 })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Read for SharedFile {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(&*self.file, bytes, self.position)?;
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(&*self.file, bytes, self.position)?;
        self.position += read as u64;
        Ok(read)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Seek for SharedFile {
    fn seek(&mut self, from: std::io::SeekFrom) -> std::io::Result<u64> {
        let position = match from {
            std::io::SeekFrom::Start(offset) => Some(offset),
            std::io::SeekFrom::End(offset) => self.len.checked_add_signed(offset),
            std::io::SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        };
        let Some(position) = position else {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek before the start of the file"));
        };
        self.position = position;
        Ok(position)
    }
}
