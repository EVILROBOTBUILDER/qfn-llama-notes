# Upstream-quality fix and rebase notes for PR #25294

Published 2026-11-27 as issue #1 in this repo and in the fork branch; the fleet token cannot comment on `ggml-org/llama.cpp`, so no upstream comment/PR was opened.

## 1. Bug: the auto expert-cache default is below the waved-prefill minimum

**Affected:** `src/llama-model.cpp`, `llama_moe_stream_resolve_slots()`, both the auto default and
the byte-budget floor. Present in the PR head `1248fd8fa`.

**Problem.** `--moe-stream` without an explicit `--moe-stream-cache` sizes the per-layer cache as
`2 * n_expert_used` (clamped to 16). The waved-prefill path in `build_moe_ffn` asserts a cache of
at least `3 * n_expert_used` slots (wave + next-wave preload + parking). For any model with
`n_expert_used >= 6` the default is below the minimum, and the first ubatch that touches more
distinct experts than the cache holds aborts the process:

```
MoE expert streaming: multi-pass expert GEMMs need an expert cache of at least
3*n_expert_used slots (have 20, need 30); increase --moe-stream-cache or reduce -ub
```

QFN has `n_expert_used = 10`, so plain `--moe-stream` dies at the first multi-token prompt. A
single-token decode works (10 <= 20), which makes it look like a prefill bug. qwen3-coder-30b
(`used = 8`) hits the same wall; independently reported in the PR thread by darksideX1
(2026-08-28: "have 16, need 24").

**Fix (two lines + comments).**

```diff
--- a/src/llama-model.cpp
+++ b/src/llama-model.cpp
@@ -1866,7 +1866,9 @@ static uint32_t llama_moe_stream_resolve_slots(...)
         if (nb_expert_sum > 0) {
-            n_slots = std::max<uint64_t>(params.moe_stream_budget/nb_expert_sum, hparams.n_expert_used);
+            // wave capacity is (n_slots - n_expert_used)/2 and a wave must hold n_expert_used,
+            // so the cache needs at least 3*n_expert_used slots
+            n_slots = std::max<uint64_t>(params.moe_stream_budget/nb_expert_sum, 3*hparams.n_expert_used);
         }
     }
 
     if (n_slots == 0) {
-        n_slots = std::clamp<uint32_t>(2*hparams.n_expert_used, 16, hparams.n_expert);
+        n_slots = std::clamp<uint32_t>(3*hparams.n_expert_used, 16, hparams.n_expert);
     }
```

A budget-derived value below `3*n_expert_used` now silently exceeds the budget; a follow-up could
warn ("budget too small for waved prefill, using the 3*used minimum") instead. We kept the fix
minimal and the behaviour monotonic.

**Test.** QFN UD-IQ1_S, `--moe-stream --moe-stream-cache` omitted, prompt > 2 tokens:
before: `GGML_ABORT` at graph build; after: prefill succeeds. Also checked with explicit
`--moe-stream-cache 20s` that the abort message is correct and actionable.

## 2. Rebase notes (July → November master), for the PR author

The cherry-pick conflicted in 8 files. The structural ones:

1. **`llama_moe_cache` landed after the PR.** `build_moe_ffn` now has a cache lookup and a richer
   `build_experts` lambda (amax, SITU, NVFP4, per-expert scales, per-layer `n_expert_used`).
   Streaming must be mutually exclusive with it: `cache = (moe_cache == nullptr || msl) ? {} :
   build_lookup(...)`, and dispatch to the wave path when `msl` is set.
2. **`build_lora_mm_id` already separates routing ids from GEMM ids.** It takes
   `(ids, slots, cached)` and applies `w_s` with `ids`. The PR's `ids_scale` parameter is not
   needed: `build_lora_mm_id(w, cur, selected_experts, ids_gemm, false)` is exactly right.
3. **`use_mmap` became `enum llama_load_mode`.** Force `LLAMA_LOAD_MODE_NONE` (not
   `use_mmap=false`) when streaming. `TENSOR_READ_LAZY` tensors still get their own range mmap via
   `init_mappings` (`use_mmap || lazy.any()`), which is what keeps the 28.8 GB engram sparse.
4. **Tensor flag bit:** `TENSOR_STREAMED` must move to `1 << 6` (`ALLOW_RESHAPE`/`READ_LAZY` are
   4/5).
5. **Loader:** master's extra-shard/PLE path (`--ple/--shard`, `n_backbone`, partial tensor
   accounting) must be kept; add `file_paths.emplace_back(...)` at the three
   `files.emplace_back` sites.
6. **`hparams.n_expert_used` is a per-layer function now**, so the context clamp and node estimate
   need `n_expert_used(0)`. The wave commit also needs its `graph_max_nodes` addition, or the graph
   pool can run short on long prompts.

## 3. Observation, not a patch: MTP is counterproductive for a disk-bound decode

Measured on QFN at `-ngl 8`, 32 slots, 64 tokens:
- baseline 4.47 tok/s
- `--spec-type draft-mtp` 3.78 tok/s, acceptance 0.482, mean len 2.86

A verification pass with ~2.9 tokens touches up to ~2.9x more distinct experts, so on a
cache-miss-bound decode the extra I/O outweighs the saved passes. Worth a sentence in the PR docs:
MTP helps compute-bound, not I/O-bound, streaming.
