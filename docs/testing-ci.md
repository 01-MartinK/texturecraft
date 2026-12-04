# Integration tests and CI

The engine and UI integration tests share one `it` executable per crate. This
avoids compiling and linking the same crate dependencies into a separate
executable for every feature. Feature modules keep their own helpers and tests.
When adding a file under `tests/it/`, register it with `mod name;` in that
folder's `main.rs` so Cargo runs it.

Run a feature module with a test-name filter, for example:

```sh
cargo test -p texturecraft-engine --test it bake::
```

For faster optimized local verification, run the same workspace tests and doctests
with the `verify` profile:

```sh
cargo test --workspace --profile verify
```

`verify` inherits the release profile's optimization level and runtime checks, but
uses 16 codegen units and `lto = false`. Cargo retains thin LTO within each crate
without repeating cross-crate LTO for every test executable. The existing test
selection and ignore attributes still apply. Keep the target directory between
runs so Cargo can reuse unchanged build artifacts.

To compile the normal application binaries alongside the test binaries before
running them:

```sh
cargo build --workspace --bins --tests --profile verify
cargo test --workspace --profile verify
```

This profile is for local verification. Use `--release` for release validation and
performance measurements; its compiler settings remain unchanged. The regular
debug test profile and CI gates also remain unchanged.

The standalone engine `session` target and UI `ui_snapshots` target remain
available for the commands in `AGENTS.md`. Existing ignore attributes are
unchanged. Tests in the shared executable can run concurrently across modules;
keep temporary paths unique and avoid changing process-wide state.

CI continues to use the shared gate workflow and `cargo xtask ci` on Ubuntu and
Windows: formatting, Clippy, workspace tests (including doctests), layering and
isolated per-package WebAssembly checks. The caller disables the shared
workflow's optional tool installation because this gate uses `cargo test` and
does not use nextest.

## Targeted verification

Start at the entry point people use and follow the changed result to its next
consumer. What could appear to succeed there while producing the wrong result?
Choose a check that distinguishes that failure from success. In the PR, record
the workload, which path ran, what you observed and any coverage gaps.

### GPU routing and hot paths

For a viewport compositor change, trace live preview and commit through GPU
eligibility and CPU fallback. The viewport compositor status shows the active
route and gives a reason for fallback. Compare the affected output with the
CPU reference and exercise any fallback the change relies on.

The [GPU parity script](../.github/scripts/gpu-parity.sh) checks that its named
cases actually exercise GPU assertions. Run `bash .github/scripts/gpu-parity.sh`
on Linux with Mesa's Lavapipe installed. On Windows, pass `--dx12-fxc` to run
the folder parity case on the Microsoft Basic Render Driver. For a GPU speed
claim, measure on physical hardware and record the adapter and backend.

For a hot-path change, compare base and branch in `--release` on the same
scene, resolution and device. Compare like-for-like cold or warm runs and
include relevant work such as tiles recomposited or bytes uploaded when those
counts are available. This filter benchmark prints GPU and CPU times at 2K
and 4K. Look for its `BENCH` output to confirm the measurements were collected.

```sh
cargo test -p texturecraft-render --release --lib bench_gather_filters -- --ignored --nocapture --test-threads=1
```

The [headless benchmarks](../crates/automation/tests/perf.rs) cover bake and
composite stages used by the CLI and MCP.

### Resource lifetime

For cached or pending data, identify its owner and what makes it current.
Replace the source with distinguishable content that reuses its name, ID or
storage. Check what the next consumer receives. If installing a replacement
can fail, start with a working result, force that failure, then try to use the
last valid result through the same caller.

Trace which allocations are still owned when a retry or replacement begins.
Measure peak use during the handoff and what remains after repeated operations
and cleanup. On GPU paths, let submitted work finish before taking the
post-cleanup measurement.

The Linux preview soak checks that canceled previews release their tile
buffers and leave undo history intact. It also logs sampled process resident
memory throughout the run.

```sh
cargo test -p texturecraft-engine --release --test it -- --ignored --exact path_perf::path_preview_memory_soak --nocapture
```

### User data and state transitions

For a rejected operation, give it an observable side effect and inspect the
document or filesystem after the error. For state carried across calls, compare
editing the original target with replacing it before the next use. Complete
the operation and inspect which object received the result, including on a
retry.

For an undo or redo fix, perform the next edit and check its target. For
persistence, save distinctive data and reopen it in a fresh session. Where
GUI and automation promise the same result, compare their observable outputs.

These tests cover rejection before a write, late resize after project
replacement, and preservation of a saved UV layout, respectively.

```sh
cargo test -p texturecraft-cli --test cli -- --exact batch_rejects_non_string_paths
cargo test -p texturecraft-engine --test session -- --exact a_pending_resize_cannot_change_a_replacement_project
cargo test -p texturecraft-engine --test it -- --exact \
  rebuilt_uv_layout::a_rebuilt_project_reopens_with_its_saved_uv_layout_not_a_new_unwrap
```
