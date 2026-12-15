# Engineering log

## 2026-12-15 · M1
Inspection found a preliminary owning tensor and two-slot session. These conflict
with D7 and D9. Retire them in favor of non-owning views and planned offsets.
The public specification omits the personal owner line. Build with GCC, CMake,
Ninja and GoogleTest. Establish CI, test core contracts, characterize the host,
freeze methodology, implement allocators and reference ops, then measure V1/V2.

## 2026-12-15 · M2
Inspected V1/V2 and hw.json. GCC supports per-file AVX2/FMA, NumPy includes
OpenBLAS. Add bounded blocking, packed panels, a dispatched microkernel and
a cache-driven sweep. R1 forbids reading partial sums back from C. Keep a
private accumulator tile across K panels, which moves the ic loop outside pc.
Report register and stack tile limits separately from heap scratch.
