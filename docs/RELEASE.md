# AstraRT 1.0.0

## Release plan · 2026-12-15

The v1–v5 labels describe development milestones. The first installable
distribution starts at 1.0.0. The repository currently requires a source
checkout and manual PYTHONPATH setup. The research measurements also need
a common comparison workload and repeatable regression checks.

1. Build source and wheel distributions using scikit-build-core. Bundle
   both extensions, Python interfaces, CLI tools and the optional exporter.
   Test the wheel away from the source tree with a clean environment.
2. Add one-command comparison runs with fixed inputs, correctness gates,
   raw samples and host metadata. Use matched FP32 workloads for PyTorch,
   Eigen, ONNX Runtime and llama.cpp. Keep comparison dependencies optional.
3. Check performance in CI with same-run controls and uploaded evidence.
4. Publish measurements and a technical assessment of the roofline limits.
   Document API scope, compatibility, reproduction and release verification.

Reuse the existing CMake targets, graph exporter and test fixtures. No
changes to frozen graph or weight formats. Linux x86-64 is the release
target. No GPU backend or training work is required.
