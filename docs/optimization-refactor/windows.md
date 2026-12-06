# What still needs Windows evidence

The measurements in these reports came from Linux. A reviewer can inspect the code and the reported trade-offs from any checkout. The following questions remain for a contributor who later measures the Windows application.

| Area | Question for a Windows run |
| --- | --- |
| CPU and GPU routing | At what workload sizes does the physical adapter win on DX12 or Vulkan once device setup, upload, synchronization and readback are included? Record the adapter, driver, worker count and whether the scene was resident. [Routing method](performance-routing.md) |
| Brush feedback | Compare first visible feedback, drag P95 and commit for CPU brush, CPU brush with GPU display, and GPU brush. Verify the final painted pixels on the same workload. [Clone and smudge results](optimization-performance-targets.md#clone-and-smudge) |
| Browser project open | Measure input responsiveness and time to full detail separately. Identify the actual WebGPU or WebGL adapter, check for context loss and verify that the saved Material Ball project reopens with the same payloads. [Browser results](optimization-performance-targets.md#browser-project-opening) |
| Memory and fidelity | Compare peak process working set and GPU residency within the same Windows configuration. Check archive payloads, decoded PNG pixels and baked maps before attributing a timing change to the refactor. [Large-input results](optimization-performance-targets.md#larger-inputs-and-shared-code) · [Map fidelity](optimization-results.md#full-resolution-bake-fidelity) |

The repository’s DX12/FXC parity check uses the Microsoft Basic Render Driver. It can verify shader output on a software adapter. A hardware crossover claim needs paired timings on the named physical adapter. [Parity check](../../.github/scripts/gpu-parity.sh) · [Repository checks](../testing-ci.md)
