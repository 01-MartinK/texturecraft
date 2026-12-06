# Integration tests and CI

The CLI, compositor, engine and UI group their ordinary integration tests in
one `it` executable per crate. Each feature keeps its own helpers and tests,
and a crate’s dependencies link once for the group.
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

The opt-in route probe compares CPU and GPU paths in a release build across workload sizes and device states. The refactor reports document the measured crossovers for each adapter and CPU worker count. [Review the optimization refactor](optimization-refactor/README.md) · [Calibration method](optimization-refactor/performance-routing.md)

The engine `session`, UI `ui_snapshots` and automation `perf` targets have
documented commands. The UI autosave, resource-limit and persistence suites
also need their own processes because they change global paths or limits.
Tests in the shared executable can run concurrently across modules. Give each
test its own temporary paths and keep process-wide settings out of that group.

CI uses the shared gate workflow and `cargo xtask ci` on Ubuntu and Windows
for formatting, layering, Clippy and workspace tests including doctests.
The Ubuntu gate also runs the isolated per-package WebAssembly checks.
Run `cargo xtask wasm` explicitly for that coverage on Windows. The caller disables the shared
workflow's optional tool installation because this gate uses `cargo test` and
does not use nextest.

## Targeted verification

Trace the changed operation across complete functions, including branches
the diff still relies on. Start with public operations that replace live
state or split work across calls. Check the contract at that boundary and
then trace its callers. A GUI may cancel work that an engine or automation
caller can still deliver. Classify a defect already present on the base
when the proposed feature depends on it.

Before ranking findings, check the cost of hot paths and the lifetime of
resources the changed operation owns, where applicable.
Give priority to writes into the wrong document, loss of a working resource
and overlapping document-sized allocations. For a regression test, run
each distinct input path independently against the old behavior and the
fix. One failing assertion can hide a later case that passes on both.
Check the actual platform and entry point behind each claim. Review changed
code against the repository style guide. In the PR, identify the workload,
path exercised, observed result and remaining gaps.

### CPU and GPU performance

For a hot-path change, compare base and branch in `--release` on the same
workload and hardware. Match the cache state (cold or warm) and confirm
the outputs agree.

When a feature would force an accelerated operation back to the CPU, or
profiling shows a CPU bottleneck with work that can run in parallel,
prototype a GPU path. Compare the full operation with the CPU path,
including uploads, dispatch, synchronization and readback. Keep the GPU
path when it reduces end-to-end time on representative inputs and matches
the CPU reference. Exercise the CPU fallback with acceleration unavailable.

For CPU work, use a profile or stage timings to find the expensive step.
Keep the thread count fixed when comparing parallel workloads. For work
repeated on each update, trace what happens when distinct inputs resolve to
the same work. Count costly calls and copies. The [CPU paint benchmark](../crates/paint/src/raster.rs)
checks brush coverage and reports median rasterization time.

```sh
cargo test --locked -p texturecraft-paint --release --lib -- --ignored --exact raster::tests::benchmark_silhouette_stamps --nocapture
```

For a viewport compositor change, trace live preview and commit through GPU
eligibility and CPU fallback. The viewport compositor status shows the active
route and gives a reason for fallback. Compare the affected output with the
CPU reference and exercise any fallback the change relies on.

The [GPU parity script](../.github/scripts/gpu-parity.sh) checks that its named
cases actually exercise GPU assertions. Run `bash .github/scripts/gpu-parity.sh`
on Linux with Mesa's Lavapipe installed. The Linux run exits before testing
unless exactly one manifest matches `/usr/share/vulkan/icd.d/lvp_icd*.json`.
On Windows, pass `--dx12-fxc` to run the folder parity case on the Microsoft
Basic Render Driver. For a GPU speed claim, measure on physical hardware and
record the adapter and backend.

For changes to rendering, record relevant work such as tiles recomposited
or bytes uploaded when those counts are available. This filter benchmark
prints GPU and CPU times at 2K and 4K. Look for its `BENCH` output to
confirm the measurements were collected.

```sh
cargo test -p texturecraft-render --release --lib bench_gather_filters -- --ignored --nocapture --test-threads=1
```

The [headless benchmarks](../crates/automation/tests/perf.rs) cover bake and
composite stages used by the CLI and MCP.

### Memory optimization and leak detection

When a change allocates on a hot path, handles large buffers or changes
resource ownership, compare the same workload on base and branch. Measure
peak live memory during the operation and what stays live after cleanup.
For repeated work, count allocations per update. Check the ordinary success
path even for a small edit inside a larger operation. Follow each large
intermediate to its last use and check whether it can be released before
the next stage allocates. Verify that the optimized path produces the same
result.

To check for leaks, repeat the operation and its cleanup. Use a weak
reference, drop probe or live allocation counter to verify that resources
are released when their owner is done with them. For GPU resources, wait
for submitted work to finish before checking device allocations.

For each changed path that installs, caches or replaces a result, check
the boundaries it crosses.

- **Fallible replacement.** Start with a working resource. Find a normal
  input that the replacement must reject, such as an unsupported size or
  option. Submit it, then use the previous resource again through its
  caller. Check its contents, bindings and ability to keep working.
  Trace each early return against the first mutation of live state. This
  check also applies when the requested change is a performance improvement.
- **Cache identity.** Show what keeps the key unique until eviction. Drop
  the last external owner and look up distinguishable replacement data with
  the same visible identity. An address, slot or local ID can be reused.
  Exercise the cache lookup itself so another invalidation cannot mask a
  false hit. When live clients share a cache, interleave work from a second
  client while the first still needs its entry. Check that advancing or
  releasing one leaves the other's result intact. A reference-lifetime
  probe can demonstrate the risk when reuse is nondeterministic.
- **Work completed later.** Start work through its public producer and keep
  its result. First edit the same owner and deliver the result. Then repeat
  with a fresh owner using the same local key, and deliver the old result
  through the public consumer. Give the owners distinguishable data and
  inspect both outcomes, including any retry. A revision tells whether one
  owner changed. Identify what proves it is still the owner that started
  the work.
- **Peak during replacement or retry.** At the call that builds the next
  result, account for every large input, discarded output and cache from
  the first attempt. Follow their actual release points. In Rust, the
  returned expression runs before still-owned arguments and locals drop.
  Exercise a stale result and observe live allocations or use a drop probe
  at the next build.

The Linux preview soak tracks tile buffers with weak references and checks
undo history after each cancellation. It also logs process resident memory.
Allocators can retain pages after buffers are freed.

```sh
cargo test -p texturecraft-engine --release --test it -- --ignored --exact path_perf::path_preview_memory_soak --nocapture
```

### User data and state transitions

Give a rejected operation an observable side effect. Check that a valid
control produces it and that the rejected call leaves the original document
or file intact.

For state kept by a view, trace cleanup through model changes made while the
view is absent. Hold an uncommitted edit, remove its target through another
entry point, restore it through history, then show the view and perform the
next action. Observe the restored value and undo history. Repeat across
document replacement when identifiers are local to a document.

For saved data, reopen distinctive content in a fresh session. Where GUI and
automation promise the same result, compare their observable outputs.
The [CLI integration tests](../apps/texturecraft-cli/tests/it/process.rs),
[engine session tests](../crates/engine/tests/session.rs) and
[UI integration tests](../crates/ui-egui/tests/it) exercise the normal entry
points.
