# QFN on llama.cpp — partial result (spike in progress)

**Status:** partial. The engine loads and runs QFN; GPU-heavy tuning is paused at the
orchestrator's request so the live factory can finish its 35-lane census. Branch, weights and
build are kept; the next step (short 512–1024 ctx text test and cache/thread tuning) is ready.

## Verdict so far

**llama.cpp can run Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB) on dam's 24 GB RTX 4090 + 30 GB RAM
with the disk-MoE PR.** Resident set is the trunk + expert-slab cache + KV, not the 66 GB model:

| shape | decode | prefill | VRAM (process) | host RSS | swap | command |
|---|---|---|---|---|---|---|
| `-ngl 99`, 128 slots, 8K ctx | **15.58 tok/s** | **27.2 tok/s** | ~12.7 GB | 1.47 GB | 53 MB | see A |
| `-ngl 99`, 48 slots, 8K ctx | 11.8 tok/s | 16.9 tok/s | ~8.1 GB | 1.0 GB | 0 | A with `48s` |
| `-ngl 24`, 32 slots, 8K ctx | 4.39 tok/s | 2.14 tok/s | ~3.7 GB | 3.26 GB | 0.83 GB | B |
| `-ngl 8`, 32 slots, 8K ctx | 4.47 tok/s | 2.37 tok/s | ~3.3 GB | 6.59 GB | 0 | C |
| `-ngl 0`, 32–48 slots, 8K ctx | 1.09–1.47 tok/s | 1.6–3.9 tok/s | ~0.4 GB | 5.5–6.5 GB | 1.3 GB | D |

Load time is 4.2–6.9 s in every shape (metadata + 4.2 GB trunk; the 66 GB never loads).
Page-fault behaviour: 263–399 major faults when the expert tier is on and O_DIRECT is used; the
CPU-only shapes show 1.7–2.8 M major faults, which is zram thrash, not disk I/O.
Tool calling works: `get_weather({"city":"Austin, Texas"})` at 2.84 tok/s (CPU-side probe).

## A — full offload, 128 slots (headline)

```
/home/mark/projects/inference/llama.cpp/build-qfn/bin/llama-server \
  -m /home/mark/models/gguf/qwen3.8-flash-next/UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  --host 127.0.0.1 --port 11610 -ngl 99 -c 8192 -t 16 --parallel 1 -fa on \
  --moe-stream --moe-stream-cache 128s --moe-stream-direct --moe-stream-io-threads 8 \
  --lazy-mode on --no-warmup
```
256-token generation, temp 0: 69-token prompt 2.53 s (27.22 tok/s), 256 tokens 16.37 s
(15.58 tok/s), peak VRAM 12,781 MiB, VmHWM 1.58 GB, 263 major faults. Output was coherent
`ListNode` / `reverse_list` code.

## B/C/D — scales for a busy box

- `-ngl 24`, `--moe-stream-cache 32s`: 4.39 tok/s decode, 3,925 MiB total VRAM, 3.26 GB RSS.
- `-ngl 8`, `--moe-stream-cache 32s`: 4.47 tok/s decode, ~3.3 GB VRAM, 6.59 GB RSS.
- `-ngl 0`: 1.09–1.47 tok/s decode, ~1.3 GB zram swap. Not usable; host RAM pressure (XERJ
  5.3 GB + page cache), not the stream tier.

## Engine

- Repo `/home/mark/projects/inference/llama.cpp`, branch `qfn-disk-moe-work`, commit `17979a712`
  (master `36d818e16` + hand-ported PR #25294, including its waved-prefill commit).
- Build `build-qfn`, CUDA sm_89, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA_FA_ALL_QUANTS=ON`. The live
  `build/bin` and llama-swap were never touched.
- PR #25294 needed 8 conflicted files after 5 months of drift; the notable one is mainline's new
  `llama_moe_cache` (`--moe-cache-mib`), which the port keeps for non-streamed layers and bypasses
  for streamed ones. Details in `NOTEBOOK.md`.

## Walls and open items

1. **Factory contention.** The 4090 is shared. A 128-slot load failed exactly when the factory had
   18.8 GB resident (`cudaMalloc failed` for the 8.0 GB cache). Any recipe needs a VRAM pre-flight
   or `-ngl <= 24`.
2. **Host RAM pressure.** With XERJ holding 5.3 GB, CPU-only shapes swap; full/partial GPU offload
   avoids this because the trunk leaves RAM.
3. **Vision.** `mmproj-F16` loads, but an 8K image prefill at `-ngl 8`/32 slots is ~2.7–3.0 tok/s
   (~45 min for that image). Not representative of the best config (27 tok/s text prefill at
   `-ngl 99`/128 slots); needs a short-image-token retest after the census.
4. **MTP** works (self-contained Q8_0 head) but is 15% slower than baseline at `-ngl 8` (3.78 vs
   4.47 tok/s, acceptance 48%, mean len 2.86): more distinct experts per verification pass.

## Next (after all-clear)

Short 512–1024 ctx text prompt, no vision; sweep `--moe-stream-cache` (48/96/128/192s) and
`--moe-stream-io-threads` (4/8/16) at a fixed `-ngl`; record first-token latency, decode tok/s,
disk throughput (`iostat`), VRAM/RSS/swap. Then retest vision with `--image-min-tokens 256` or a
small image.
