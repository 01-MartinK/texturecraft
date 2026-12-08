//! Reading the entries of a project file on several threads.
//!
//! Decompressing the baked maps and paint layers dominates opening a large project, and every
//! entry decodes on its own. On native targets each worker opens its own view of the archive and
//! decodes whole entries, largest first; the caller then applies the results in archive order, so
//! the project, its warnings and the error it reports are the same as with one thread. A worker
//! that hits an error makes the others skip entries after it, as a one-pass read stops there.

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

/// Decode entries of `zip` on up to `workers` threads and return the results in archive order.
/// The caller reads entries without a result, including when no background worker can start.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn decode_all<R: Read + Seek, O: Read + Seek>(
    zip: &ZipArchive<R>,
    open: &Open<'_, O>,
    workers: usize,
    decode: impl Fn(&mut ZipArchive<craft_zip::MetadataReader<O>>, usize) -> Charged<Payload> + Sync,
) -> Option<Vec<Option<Charged<Payload>>>> {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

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
    let results: Vec<Mutex<Option<Charged<Payload>>>> = (0..zip.len()).map(|_| Mutex::new(None)).collect();
    let store = |index: usize, result: Charged<Payload>| {
        if result.1.is_err() {
            first_error.fetch_min(index, Ordering::Relaxed);
        }
        if let Some(slot) = results.get(index) {
            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(result);
        }
    };

    let started = std::thread::scope(|scope| {
        let mut started = false;
        for _ in 0..workers {
            let worker = std::thread::Builder::new().spawn_scoped(scope, || {
                let mut archive = None;
                while let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if index > first_error.load(Ordering::Relaxed) {
                        continue;
                    }

                    if archive.is_none() {
                        // The caller can still read this entry from the original view
                        let Ok(opened) = open() else { return };
                        archive = Some(opened);
                    }

                    let Some(zip) = archive.as_mut() else { continue };

                    let result = catch_unwind(AssertUnwindSafe(|| decode(zip, index)))
                        .unwrap_or_else(|_| (0, Err(crate::malformed(super::KIND, "the parser failed on this file"))));
                    store(index, result);
                }
            });
            if worker.is_err() {
                break;
            }

            started = true;
        }

        started
    });

    started.then(|| results.into_iter().map(|slot| slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner)).collect())
}

#[cfg(target_arch = "wasm32")]
pub(super) fn decode_all<R: Read + Seek, O: Read + Seek>(
    _zip: &ZipArchive<R>,
    _open: &Open<'_, O>,
    _workers: usize,
    _decode: impl Fn(&mut ZipArchive<craft_zip::MetadataReader<O>>, usize) -> Charged<Payload> + Sync,
) -> Option<Vec<Option<Charged<Payload>>>> {
    None
}

/// Each reader keeps its own logical position in the file originally opened by the caller.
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

    /// Size of the file when it was opened, the one end-relative seeks use.
    pub(super) fn len(&self) -> u64 {
        self.len
    }

    /// Size of the file now, to notice a file that changes while it is read.
    pub(super) fn current_len(&self) -> std::io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    #[cfg(windows)]
    fn reopen_for_worker(&self) -> std::io::Result<Self> {
        // Independent handles let Windows overlap reads while keeping the original file identity
        let file = cap_primitives::fs::reopen(&self.file, cap_primitives::fs::OpenOptions::new().read(true))?;
        Ok(Self { file: std::sync::Arc::new(file), len: self.len, position: 0 })
    }

    pub(super) fn open_worker_archive(&self) -> Result<ZipArchive<craft_zip::MetadataReader<std::io::BufReader<Self>>>> {
        #[cfg(windows)]
        let file = self.reopen_for_worker()?;
        #[cfg(unix)]
        let file = self.clone();
        super::open_archive(std::io::BufReader::new(file), super::MAX_ZIP_METADATA_BYTES)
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

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn a_worker_can_read_without_moving_the_original_windows_handle() {
        use std::io::SeekFrom;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("archive");
        std::fs::write(&path, b"archive").unwrap();
        let original = SharedFile::new(std::fs::File::open(&path).unwrap()).unwrap();
        let mut original_handle = &*original.file;
        original_handle.seek(SeekFrom::Start(1)).unwrap();

        let mut worker = original.reopen_for_worker().unwrap();
        worker.seek(SeekFrom::Start(2)).unwrap();
        let mut sample = [0; 2];
        worker.read_exact(&mut sample).unwrap();

        assert_eq!(&sample, b"ch");
        assert_eq!(original_handle.stream_position().unwrap(), 1);
    }
}
