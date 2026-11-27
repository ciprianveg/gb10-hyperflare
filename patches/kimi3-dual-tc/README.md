# Kimi dual-output BF16 GEMV provider overlay

This overlay adds the optional `b12x.gemm.bf16_gemv._dual_tc` module used by
Kimi's remote decode route. It fuses the row-sharded latent projection (BF16
output) and router projection (FP32 output) over one BF16 input. The serving
recipe retains its separate projections whenever the module, device, layout, or
shape contract is unavailable.

## Files and provenance

- `gemm/bf16_gemv/_dual_tc.py` is the provider implementation from
  `/home/ciprian/models/models11/k31-pinbump-20261124-01/provider-b12x/gemm/bf16_gemv/_dual_tc.py`.
  Its only source edit redirects the helper import to `_dual_tc_memory.py`.
- `gemm/bf16_gemv/_dual_tc_memory.py` carries the four vector-memory/atomic
  intrinsics plus `_flat` and `_LANES` needed by that implementation. It does
  not replace or modify the provider's existing `_tensor_core.py`.

The two files must be published together. No package `__init__.py` change is
needed because the recipe imports the private module directly.

## Publication contract

Copy both files into the same relative paths in a **separate candidate provider
facade**, then point that candidate's `runtime-provider/b12x` binding at the
facade as part of the normal candidate publication process. For the qualified
facade layout, the destinations are:

```text
<facade>/gemm/bf16_gemv/_dual_tc.py
<facade>/gemm/bf16_gemv/_dual_tc_memory.py
```

Do not edit the shared provider at
`/home/ciprian/models/models11/k31-pinbump-20261124-01/provider-b12x/` in place,
and do not copy this overlay over the installed FlashInfer package. Publication
also requires refreshing the candidate provider manifest with both file hashes.
The recipe's import gate leaves model preparation on the existing projections
when the overlay is absent, so provider publication and recipe integration can
be validated independently.

## Qualification boundary

CPU tests cover source identity, gating, scratch sizing, persistent owners, and
fallback plumbing. They do not compile or launch the kernel. Before enabling a
published candidate for serving, run component GPU gates for BF16/FP32 numerical
agreement across row counts 1–16, output-width tails, every selected split-K,
repeated eager and captured launches, flag return to zero, stable output and
scratch addresses, and AOT/native program inclusion. Then validate the complete
remote-route graph and its previous-core loading/execution ABI. No numerical,
performance, fleet, or service qualification is claimed by this overlay alone.
