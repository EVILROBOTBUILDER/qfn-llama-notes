Upstream report for llama.cpp PR #25294 (cc @freedomljc).

Ported this onto `36d818e16` and ran **Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB)** on a single **24 GB RTX 4090 + 30 GB RAM**. It works: **15.58 tok/s decode / 27.22 tok/s prefill** at `-ngl 99`, 128-slot cache, 8K ctx; ~12.8 GB VRAM, 1.47 GB RSS. Coherent `ListNode` code and a real `get_weather` tool call. The 66 GB never loads — trunk + expert slab cache + KV stay resident, experts are demand-read with O_DIRECT.

Two findings that may help the PR:

**1. The auto cache default is below the waved-prefill minimum.** `--moe-stream` without an explicit `--moe-stream-cache` sizes the per-layer cache as `2*n_expert_used` (clamped to 16), but the wave path needs `3*n_expert_used` slots. Qwen3.8-Flash-Next has `n_expert_used=10`, so plain `--moe-stream` aborts at the first multi-token prompt:

```
MoE expert streaming: multi-pass expert GEMMs need an expert cache of at least
3*n_expert_used slots (have 20, need 30); increase --moe-stream-cache or reduce -ub
```

Single-token decode works (10 <= 20), which makes it look like a prefill bug. `qwen3-coder-30b` (`used=8`) hits the same wall; I saw darksideX1's report of "have 16, need 24" earlier in the thread. Minimal fix in `llama_moe_stream_resolve_slots()`:

```diff
-            n_slots = std::max<uint64_t>(params.moe_stream_budget/nb_expert_sum, hparams.n_expert_used);
+            // wave capacity is (n_slots - n_expert_used)/2 and a wave must hold n_expert_used
+            n_slots = std::max<uint64_t>(params.moe_stream_budget/nb_expert_sum, 3*hparams.n_expert_used);
...
-        n_slots = std::clamp<uint32_t>(2*hparams.n_expert_used, 16, hparams.n_expert);
+        n_slots = std::clamp<uint32_t>(3*hparams.n_expert_used, 16, hparams.n_expert);
```

A budget-derived value below `3*n_expert_used` now silently exceeds the budget; a warning would be nicer, but the two-line fix is monotonic and makes plain `--moe-stream` work.

**2. MTP is counterproductive on a disk-bound decode.** At `-ngl 8`, 32 slots, 64 tokens: baseline 4.47 tok/s; `--spec-type draft-mtp` 3.78 tok/s, acceptance 0.482, mean len 2.86. Each verification pass touches ~2.9x more distinct experts, so the extra I/O outweighs the saved passes. Worth a sentence in the docs: MTP helps compute-bound, not I/O-bound, streaming.

Port branch (master `36d818e16` + this PR, 8 conflicted files resolved, `llama_moe_cache` kept for non-streamed layers):
https://github.com/EVILROBOTBUILDER/llama.cpp/tree/qfn-disk-moe-work
commit: https://github.com/EVILROBOTBUILDER/llama.cpp/commit/17979a712bef6da42875e08f8309c4583611c11e

Full lab notes, measured shapes and the upstream diff:
https://github.com/EVILROBOTBUILDER/qfn-llama-notes

Happy to test a rebased branch or send the rebase as a PR if useful. Thanks for the streaming work — it makes a 66 GB model usable on a 24 GB card.


---
Published from the QFN lab notes repo because the fleet GitHub token cannot comment on `ggml-org/llama.cpp` directly.
