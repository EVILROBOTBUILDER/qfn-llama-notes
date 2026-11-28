# QFN on llama.cpp — Qwen3.8-Flash-Next (66.4 GB) on a 24 GB RTX 4090

This is the lab record of porting **llama.cpp PR #25294** ("stream MoE routed experts from disk")
onto master `36d818e16` and running **Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB)** on a single
24 GB RTX 4090 with 30 GB host RAM — no Strata.

## Headline result

| shape | decode | prefill | VRAM (process) | host RSS |
|---|---:|---:|---:|---:|
| `-ngl 99`, 192 slots, 1K ctx | **22.33 tok/s** | **33.90 tok/s** | ~16.6 GB | 1.62 GB |
| `-ngl 99`, 128 slots, 8K ctx | **15.58 tok/s** | **27.22 tok/s** | ~12.8 GB | 1.47 GB |
| `-ngl 99`, 48 slots, 8K ctx | 11.8 tok/s | 16.9 tok/s | ~8.1 GB | 1.0 GB |
| `-ngl 24`, 32 slots, 8K ctx | 4.39 tok/s | 2.14 tok/s | ~3.9 GB | 3.26 GB |
| `-ngl 8`, 32 slots, 8K ctx | 4.47 tok/s | 2.37 tok/s | ~3.3 GB | 6.59 GB |

The 66 GB never loads: the trunk, an expert-slab cache and KV stay resident; routed experts are
demand-read with O_DIRECT. Best point: 192-slot cache, 8–16 I/O threads, 0 swap. The cache sweep
runs 9.2 → 19.9 tok/s decode as slots go 48 → 192 (disk read 27.7 → 14.5 GB per request).
Vision works at 256×192 (`--image-min-tokens 256`): 64 tok/s prefill, 17.9 tok/s decode.

## Upstream report

- Public issue with the repro, measured shapes and the two-line cache-default fix:
  https://github.com/EVILROBOTBUILDER/qfn-llama-notes/issues/1
- The fleet GitHub token cannot comment on `ggml-org/llama.cpp`; the issue @-mentions the PR author.

## Branch

- Fork: https://github.com/EVILROBOTBUILDER/llama.cpp
- Branch: `qfn-disk-moe-work`
- Commit: `17979a712bef6da42875e08f8309c4583611c11e`
- Base: `36d818e16` (master at the time) + a hand-port of PR #25294 (8 conflicted files).

## Upstream fix

The PR's auto expert-cache default is `2*n_expert_used`, but the waved-prefill path needs
`3*n_expert_used` slots. QFN has `n_expert_used = 10`, so plain `--moe-stream` aborts at the
first multi-token prompt with "have 20, need 30". The two-line fix and rebase notes are in
`PATCH-UPSTREAM.md`.

## Files

- `REPORT.md` — measured shapes, commands, walls.
- `NOTEBOOK.md` — full lab notebook, rebase notes and failures.
- `PATCH-UPSTREAM.md` — the two-line cache-default fix + rebase notes for PR #25294.
- `run_bench.sh` — the harness used for the measurements.

No secrets, no customer data. Hardware: one RTX 4090 24 GB, i7-12700K, 30 GB RAM, NVMe.
