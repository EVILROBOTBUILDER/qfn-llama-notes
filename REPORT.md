# QFN on 24 GB VRAM + 30 GB RAM with llama.cpp — result

**Verdict: llama.cpp can run Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB) on dam's RTX 4090 + 30 GB RAM.**
Not a demo: 22.3 tok/s decode / 33.9 tok/s prefill on a real coding answer, at 16.6 GB VRAM and
1.6 GB host RAM. The 66.4 GB model is never resident: the 33.4 GB routed-expert set is paged from
NVMe on demand, and the 28.8 GB engram stays a sparse, file-backed row gather.

**Date:** 2026-11-27. **Host:** dam, RTX 4090 24 GB, 30 GB RAM, 31 GB zram, NVMe ext4.
**Engine:** `ggml-org/llama.cpp` master `36d818e16` + hand-ported PR **#25294**
(`llama : stream MoE routed experts from disk`), branch `qfn-disk-moe-work` @ `17979a712`,
build `build-qfn` (CUDA sm_89). Live `build/bin`, llama-swap and the factory were not touched.

## Final sweep — 1024 ctx, fixed `-ngl 99`, 65-token prompt + 57-token answer

| cache | io-thr | load s | TTFT s | prefill tok/s | decode tok/s | VRAM MiB | RSS MiB | swap MiB | disk read GB |
|---|---|---|---|---|---|---|---|---|---|
| 48s | 4 | 3.53 | 8.60 | 17.9 | 9.22 | 7613 | 1602 | 0 | 27.7 |
| 48s | 8 | 3.02 | 6.80 | 23.8 | 11.15 | 7615 | 1603 | 0 | 27.7 |
| 48s | 16 | 3.02 | 6.67 | 24.8 | 11.21 | 7617 | 1616 | 0 | 27.7 |
| 96s | 4 | 3.02 | 6.53 | 20.6 | 13.49 | 10599 | 1581 | 0 | 20.0 |
| 96s | 8 | 3.02 | 5.53 | 27.3 | 14.42 | 10601 | 1580 | 0 | 20.0 |
| 96s | 16 | 3.02 | 5.43 | 28.3 | 14.47 | 10603 | 1587 | 0 | 20.0 |
| 128s | 4 | 3.02 | 5.83 | 21.6 | 16.06 | 12591 | 1573 | 0 | 17.1 |
| 128s | 8 | 3.02 | 5.04 | 28.3 | 16.61 | 12593 | 1579 | 0 | 17.1 |
| 128s | 16 | 3.01 | 4.92 | 29.3 | 16.76 | 12595 | 1585 | 0 | 17.1 |
| 192s | 4 | 3.02 | 5.11 | 22.9 | 19.73 | 16571 | 1569 | 0 | 14.5 |
| 192s | 8 | 3.02 | 4.43 | 30.0 | 19.94 | 16573 | 1573 | 0 | 14.5 |
| 192s | 16 | 3.02 | 4.34 | 31.5 | 19.76 | 16575 | 1576 | 0 | 14.5 |

`disk read GB` is the server process's `read_bytes` for the whole request (prefill + 57 decode
tokens), i.e. actual storage traffic: 27.7 GB at 48 slots down to 14.5 GB at 192 slots. That is
the cache working, and it shows the tier is disk-throughput-bound, not RAM-bound.

**Best point:** 192 slots, 8–16 I/O threads — 19.9 tok/s decode, 30–31.5 tok/s prefill, 16.6 GB
VRAM, 1.6 GB RSS, zero swap, 4.3–4.4 s to first token.

## Real generation at the best point

`merge_sorted(a, b)`, 512-token budget, 1024 ctx, 192 slots:

```
prompt 81 tok    33.90 tok/s
decode 197 tok   22.33 tok/s
finish=stop, complete correct function
VRAM 16,573 MiB, VmHWM 1.62 GB, swap 0, 272 major faults
```
Command:

```
/home/mark/projects/inference/llama.cpp/build-qfn/bin/llama-server \
  -m /home/mark/models/gguf/qwen3.8-flash-next/UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  --host 127.0.0.1 --port 11610 -ngl 99 -c 1024 -t 16 --parallel 1 -fa on \
  --moe-stream --moe-stream-cache 192s --moe-stream-direct --moe-stream-io-threads 8 \
  --lazy-mode on --no-warmup
```
At 8192 ctx and 128 slots a 256-token coding answer measured 15.58 tok/s decode / 27.2 tok/s
prefill, 12.8 GB VRAM — context length is not the constraint; cache size is.

## Tool calling and vision

- **Tool call:** works. `get_weather` request returned
  `get_weather({"city":"Austin, Texas"})` at 2.84 tok/s (CPU-side probe).
- **Vision:** works. `mmproj-F16.gguf` (0.9 GB) loads; a 256×192 test image at
  `--image-min-tokens 256` gave 327 prompt tokens at **64.05 tok/s** prefill and 17.88 tok/s decode,
  and the model correctly described "a red square upper-left, a blue rectangle lower-right, and the
  text TEST IMAGE at the top centre" before hitting the 96-token cap in its reasoning.
  The earlier 8K image run at `-ngl 8`/32 slots was a bad config (2.7–3.0 tok/s), not a wall.

## Other shapes (shared box)

The 4090 is shared. A 128-slot load failed exactly when the factory held 18.8 GB:
`cudaMalloc failed` for the 8.0 GB cache. Shapes that coexist:

| shape | decode | VRAM | RSS | notes |
|---|---|---|---|---|
| `-ngl 24`, 32 slots | 4.39 tok/s | 3.9 GB | 3.26 GB | 0.83 GB swap |
| `-ngl 8`, 32 slots | 4.47 tok/s | ~3.3 GB | 6.59 GB | 0 swap |
| `-ngl 0`, 32–48 slots | 1.09–1.47 tok/s | ~0.4 GB | 5.5–6.5 GB | 1.3 GB zram swap — not usable |

CPU-only is slow because the trunk competes with XERJ/page cache for 30 GB, not because of the disk
tier: major faults jump from ~270 (GPU shapes) to 1.7–2.8 M.

## MTP: available, but counterproductive here

Self-contained `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` + `--spec-type draft-mtp` loads and runs.
At `-ngl 8`, 32 slots, 64 tokens: 3.78 tok/s with 48.2% acceptance vs **4.47 tok/s** without.
A verification pass at mean length 2.86 touches up to ~2.9× more distinct experts, so the extra
I/O beats the saved passes. The `shared-` head fails to load (`tensor 'token_embd.weight' not
found`) — no cross-model borrowing on the `-md` path for this arch.

## What was missing, and the upstream fix

Mainline already had the hard parts: `qwen4exp` (Gated DeltaNet + QSA + PLE n-gram), MTP, and
`TENSOR_READ_LAZY` for the engram. The only missing tier was disk paging for routed experts.
PR #25294 supplies it; the port to current master is in `NOTEBOOK.md` (8 conflicted files, mostly
the new `llama_moe_cache` and the `load_mode` enum). One real bug found and fixed in the branch:
the auto cache default was `2*n_expert_used` but waved prefill needs `3*n_expert_used`, so plain
`--moe-stream` aborts on QFN at the first multi-token prompt. Details and diff in
`PATCH-UPSTREAM.md`; upstream issue/notes are public, no PR opened.

## Honest comparison

Strata with 64–128 GB RAM can keep more experts resident and should beat this on decode. The point
here is that llama.cpp, on 24 GB VRAM + 30 GB RAM, now runs the same 66.4 GB model at **~20 tok/s
and ~30 tok/s prefill** — a usable interactive rate — by treating NVMe as the expert tier. The
remaining levers are cache size (VRAM permitting) and expert hit rate; MTP and thread count are not.
