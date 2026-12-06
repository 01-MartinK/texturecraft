# Reviewing the TextureCraft optimization refactor

The refactor was developed on `perf/optimization-refactor` from `40f898b2438bb3560edc77484cedc5c46c346d3f`. The first report measures changes against that commit. Later reports compare successive working-tree versions. The tables record Linux measurements and identify the hardware, workload and timing boundary. The raw runs and scratch tools live in the author’s gitignored `plans/` notebook.

## Prompt for a reviewer

> Review the TextureCraft optimization refactor in this checkout. Start with `docs/optimization-refactor/README.md`. Compare the implementation, including new source files, with `40f898b2438bb3560edc77484cedc5c46c346d3f`. Use the linked reports to check the performance claims.
>
> Look for regressions in painting, undo, baking, rendering and project round trips. Check CPU fallback, GPU startup and transfer costs, peak memory, and which routing thresholds actually run in the application. Review duplicate-code removal, `CODE_STYLE.md` and the behavior covered by the tests. Check that the refactor kept the existing UI framework and craft-libs revision, and flag any added dependency.
>
> Report findings in severity order with a file and line, the user-visible or performance impact, and the evidence. Identify claims that still need a Windows measurement. Keep this a read-only review of the code and recorded results.

## Reading order

| Review question | Documents |
| --- | --- |
| What was the intended scope, and which behavior had to survive? | [Plan](optimization-refactor.md) · [Workstreams](optimization-workstreams.md) · [Verification criteria](optimization-verification.md) |
| What changed against the original baseline? | [Implementation, benchmark tables and regressions](optimization-results.md) |
| How did the authors account for GPU startup, scene residency and CPU fallback? | [Initial crossover measurements](routing-results.md) · [Routing method](performance-routing.md) · [Follow-through on actual interactions](optimization-followthrough.md) |
| What did the style and test audit cover? | [Audit and remaining work](optimization-style-audit.md) · [Code style](../../CODE_STYLE.md) · [Repository test rules](../../AGENTS.md#tests) |
| Which targets improved, and what became slower? | [Final interactive results](optimization-performance-targets.md) · [Windows review notes](windows.md) |
| Which proposals belong in craft-libs? | [Ownership and upstream candidates](craft-libs-optimization.md) |

On the RTX 3070, the median longest browser WebGL frame during open fell from 6.30 to 0.35 seconds, while the last full-detail upload moved from 7.19 to 8.95 seconds. Brush crossover depended on stroke length and an already-active GPU compositor. The corrected full seven-map CPU bake still took 45.84 seconds against the earlier 43.86 seconds. [Interactive measurements](optimization-performance-targets.md) · [Bake fidelity](optimization-results.md#full-resolution-bake-fidelity)
