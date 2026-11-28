# QFN on llama.cpp (disk-MoE spike) — lab notebook

Date: 2026-11-27. Host: dam (RTX 4090 24 GB, 30 GB RAM, 31 GB zram swap, ~2.2 TB free NVMe).
Goal: run Qwen3.8-Flash-Next (125B MoE + 51B n-gram + 4B MTP) on 24 GB VRAM + 30 GB RAM by
streaming routed experts from NVMe, using stock llama.cpp + open PR #25294
("llama : stream MoE routed experts from disk"), not Strata.

Rules of engagement: branch-level spike only. No touching live `build/bin`, no llama-swap
config/restart, no OTL/Unity lane, no Strata install, no pushes.

## Environment at start
- Repo `/home/mark/projects/inference/llama.cpp`, master `36d818e16` (2026-11-25, b-build 12727 era).
- GPU at start already had 17.0 GB used by the running factory (llama-swap); 7.5 GB free.
- RAM 15 GB used / 30 GB, swap 15.5 GB / 31 GB used (zram).

## Step 1 — what the model actually is (GGUF header, shard 1)
`general.architecture = qwen4exp`; 48 layers; 512 experts / 10 used; expert FF 640; hidden 2560;
`ple.ngram_size=3`, `ple.heads_per_ngram=8`, `embedding_length_per_layer=160`; ctx 262144.
Current master (`36d818e16`, 2026-11-25) already implements `qwen4exp`, PLE n-gram, QSA and MTP
(`--spec-type draft-mtp` exists in `common/speculative.cpp`). The gap is only the storage tier.

Split layout of `UD-IQ1_S` (66.4 GB):
- shard 1: 10.9 MB metadata only (`split.no=0`, 1224 tensors declared)
- shard 2: 37.57 GB main trunk + routed experts
- shard 3: 28.80 GB **engram / PLE table**, IQ4_NL, byte-identical size in every quant
  (same 28.8 GB in IQ1_S, IQ2_XS and Q2_0; also published separately as
  `engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file`)

Key finding: the 28.8 GB PLE table is created with `TENSOR_READ_LAZY` in
`src/models/qwen4exp.cpp:217` ("read rows on demand instead of loading whole tensor; requires
mmap for now"). `llama_model_loader::init_mappings` maps it if `lazy.any()` even when the global
mmap is off, and `TENSOR_READ_LAZY` rows are gathered/prefetched per token
(`llama_prefetch_rows`, `qwen4exp.cpp:1358`). So the engram is *not* resident: it is a sparse
file-backed gather. This was the make-or-break point and it is in our favour.

## Step 2 — PR #25294 state
- Open, `mergeable: false` / `dirty`, created 2026-07-04, last updated 2026-10-27.
- Head `freedomljc:feat/moe-streaming-core`, fetched as `1248fd8fa` (merge of upstream July
  master), 3 commits: core (`4260e4608`), waved prefill (`db5268ffa`), merge.
- Diff: 17 files, +1450/-16. New `src/llama-moe-stream.{h,cpp}` (845 lines) + hooks in model
  loader, model, graph, context, `llama.cpp`, `common/arg.cpp`.
- Flags added: `--moe-stream`, `--moe-stream-cache <NG|Ns>`, `--moe-stream-io-threads N`,
  `--moe-stream-direct`. Semantics: per-layer cache of `n_slots` expert slabs, default
  `clamp(2*n_expert_used,16,n_expert)` = 20 slots for QFN; `--moe-stream-cache 64s` = 64 slots;
  O_DIRECT with buffered fallback (probe at file offset 0); auto-disables full mmap.
- PR design: a CPU custom op after router top-k remaps expert ids -> cache slot ids; misses are
  demand-loaded by an async pool; eviction is decayed hotness + LRU; when a ubatch touches more
  experts than the cache holds, prefill runs in waves with masked expert pairs.

## Step 3 — port onto current master (conflict map, for the write-up)
Base: July master (`2da668617`) vs current master (`36d818e16`) = 2849 commits of drift.
Cherry-pick `4260e4608` conflicted in 8 files. Causes, in order of difficulty:

1. `src/llama-model-loader.h`: `TENSOR_ALLOW_RESHAPE=1<<4` and `TENSOR_READ_LAZY=1<<5` now exist;
   PR wanted `TENSOR_STREAMED=1<<4`. Fix: STREAMED = 1<<6.
2. `src/llama.cpp`: `use_mmap` bool was replaced by `enum llama_load_mode` (`auto/none/mmap/
   mlock/mmap+mlock/dio`). Fix: force `LLAMA_LOAD_MODE_NONE` instead of `use_mmap=false`; lazy
   tensors still get their own range mmap via `init_mappings` (`use_mmap || lazy.any()`).
3. `src/llama-model-loader.cpp`: master gained PLE-only extra-shard handling (`--ple/--shard`,
   PR #31185) with `n_backbone`, tensor accounting, external PLE replacement. Fix: keep master
   logic, add the PR's `file_paths` recording next to the three `files.emplace_back` sites.
4. `src/llama-graph.h` / `src/llama-graph.cpp`: master gained `llama_moe_cache` (`--moe-cache-mib`,
   `--moe-cache-cpu-share`) *after* the PR. `build_lora_mm_id` now takes `(slots, cached)` and
   already separates routing ids from GEMM ids; `build_moe_ffn` gained a cache lookup + a much
   richer `build_experts` lambda (amax, situ, NVFP4, w-scales, per-layer expert counts).
   Fix: drop the PR's `ids_scale` parameter entirely — master already does the right thing:
   `build_lora_mm_id(w, cur, selected_experts, ids_gemm, /*cached=*/false)` uses original ids
   for scales/LoRA and the remapped slots for `mul_mat_id`.
5. `src/llama-model.cpp`: `create_tensor` now tolerates non-layer blocks (`bid >= dev_layer.size()`
   -> output buft) for MTP heads; keep that, then route `ffn_*_exps.weight` to the stream cache.
6. `src/llama-model.h`: accessor `moe_stream()` had to be re-added after the auto-merge.
7. `src/CMakeLists.txt`: master refactored to `LLAMA_CORE_SOURCES`; add `llama-moe-stream.cpp`
   to that list (the PR pasted the whole old source list).

Streaming is made mutually exclusive with the new `llama_moe_cache` in `build_moe_ffn`
(`moe_cache == nullptr || msl` guard): a streamed layer's experts are not host-resident, so a
VRAM LRU over them makes no sense; the disk cache is the tier.

## Step 4 — memory arithmetic before the first run
QFN at UD-IQ1_S (66.4 GB):
- engram/PLE table: 28.80 GB, lazy row-gather (file-backed, not resident)
- routed experts: 120B of the 125B params, 512 experts x 48 layers, ~1.0–1.4 MB per expert slab
  at IQ1_S, so the full expert set is roughly 26 GB; only 10 of 512 are used per token per layer
- trunk (attention, DeltaNet, hyper-connections, embeddings, output): the remainder, single-digit GB

Two independent constraints:
1. **VRAM**: the 4090 is shared — the factory had ~17 GB resident for the other lane during this
   spike, leaving ~7.2 GB. Non-expert layers are placed with `-ngl`; the stream cache follows the
   layer's buffer type (`llama_moe_stream_select_buft`), so GPU layers get a VRAM cache and CPU
   layers a host-RAM cache. We therefore have two run shapes:
   - `-ngl 0` : everything host-side, zero VRAM, cache in RAM (safe while the factory is busy)
   - `-ngl N` : first N layers on GPU, their expert caches in VRAM
2. **RAM**: host-side trunk weights + KV + expert cache must fit ~15 GB available. Engram pages are
   evictable page cache.

Cache sizing: default is `clamp(2*n_expert_used,16,n_expert)` = 20 slots/layer. For QFN that is
20*48 = 960 expert slabs ≈ 1.0–1.3 GB total. `--moe-stream-cache 64s` is 64*48 = 3072 slabs
≈ 3.3–4.1 GB. The waved-prefill path needs at least `3*n_expert_used = 30` slots, so 30s is the
minimum for prompts longer than one token; 48s–64s is the useful band on this box.

## Step 5 — first run: IT WORKS (2026-11-27 18:41 CST)
Build: `build-qfn/bin/llama-server`, version build 12727 / `36d818e16` + port commit `17979a712`,
CUDA sm_89. Command (zero GPU layers, factory left untouched):

```
llama-server -m .../UD-IQ1_S-00001-of-00003.gguf --host 127.0.0.1 --port 11610 \
  -ngl 0 -c 8192 -t 16 --parallel 1 -fa on \
  --moe-stream --moe-stream-cache 48s --moe-stream-direct --moe-stream-io-threads 8 \
  --lazy-mode on --no-warmup
```

Result:
```
load_seconds        4.63
peak_vram_mib       21508   (baseline 21109 -> ~+0.4 GB, CUDA context only)
peak_rss_kib        6259364
VmHWM               8468392 kB   (8.08 GiB peak RSS)
peak_vmswap_kib     0
prompt 59 tok       3.90 tok/s  (15.15 s)
decode 32 tok       5.04 tok/s  (198.5 ms/token)
page_faults_maj     270
```
The model answered correctly in reasoning content ("Need final exactly QFNOK"); the 32-token cap
truncated it before the final answer. No OOM, no swap, no GPU use beyond the CUDA context.
Engine log: `disabling mmap because MoE expert streaming is enabled`,
`disabling op offload: the expert streaming cache is in host memory`.

This is the proof: QFN's 66.4 GB never needs to be resident. Resident set was ~8.1 GiB, of which
~3.0 GB is the 48-slot expert cache and ~4.2 GB the trunk; the 28.8 GB engram stayed a lazy
file-backed gather and the 33.4 GB expert set stayed on NVMe (O_DIRECT).

## Step 6 — longer generation exposes the real steady state and a memory-pressure trap
Same flags, 256-token generation, coding prompt:
```
prompt 69 tok   3.15 tok/s   (21.9 s)
decode 256 tok  1.47 tok/s   (173.4 s)
VmHWM           7.36 GB
VmRSS           6.54 GB
VmSwap          1.29 GB      <- trunk pages pushed into zram
page_faults_maj 2,780,301    <- ~11 GB of major faults (swap + engram)
```
Output was coherent (`class ListNode: ... def reverse_list(head) ...`), so correctness holds; but
throughput fell from 5.0 to 1.47 tok/s. The cause is not the disk tier: the trunk (anonymous RAM)
was partially evicted to zram while the 28.8 GB engram mmap and the download's page cache competed
for the 30 GB box. Major faults on zram decompression then dominate each token.

Lesson for the recipe: on a 30 GB host, the resident trunk + cache must be kept well under the
available anonymous memory, and page cache must not be allowed to push them out. Offloading the
trunk to VRAM (when the GPU is free) removes the problem entirely. Also note the cache is doing
real work: 5 tok/s on a warm/similar routing, 1.5 tok/s once generation diverges and miss rate
rises to the steady state — the honest number is ~1.5 tok/s at 48 slots on this NVMe.

## Step 7 — full offload is the unlock (GPU free window, 18:50–18:51)
With the factory momentarily idle (`-ngl 99`, 128 slots, 8192 ctx):
```
load_seconds        4.19
prompt 69 tok       27.22 tok/s
decode 256 tok      15.58 tok/s
peak VRAM           12,781 MiB (process ~12.7 GB: 4.2 trunk + 8.0 cache + ctx/buffers)
VmHWM / VmRSS       1.58 GB / 1.47 GB
VmSwap              53 MB
page_faults_maj     263
```
Output: coherent `ListNode` / `reverse_list` code (truncated at the 256-token cap).

This is the headline number: **15.6 tok/s decode** for a 66.4 GB model on a 24 GB card, with the
expert set on NVMe. The engram stays sparse/lazy, so host RAM is ~1.5 GB. The 128-slot cache is
25% of the 512 experts per layer, and the measured miss traffic (~470 MB/token) is well inside the
NVMe's parallel-read budget.

At 48 slots the same shape gave 11.8 tok/s (34-token answer, `QFNOK`, finish=stop) at 8.2 GB VRAM;
cache size is the main speed knob, not thread count.

## Step 8 — partial offload is the robust shared-host shape
The factory and XERJ make VRAM and RAM flap on this box (see below). `-ngl 24`, 32 slots:
```
load_seconds        6.34
prompt 69 tok       2.14 tok/s
decode 128 tok      4.39 tok/s
peak VRAM           ~3.7 GB process (3,925 MiB total used)
VmHWM / VmRSS       4.47 GB / 3.26 GB
VmSwap              0.83 GB
page_faults_maj     34,765
```
3.9 GB VRAM, 3.3 GB RSS, 4.4 tok/s: a shape that coexists with a busy factory. CPU-only
(`-ngl 0`, 32 slots) gave 1.09 tok/s decode / 1.63 tok/s prefill and 1.3 GB of zram swap — not
usable, and the reason is host memory pressure (XERJ 5.3 GB + page cache), not the disk tier.

## Step 9 — MTP works, but does not help a disk-bound decode
Self-contained head `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (4.14 GB) + `--spec-type draft-mtp`
loads on current master (the `shared-` variant fails: `check_tensor_dims: tensor 'token_embd.weight'
not found`, i.e. no cross-model borrowing for this arch on `-md`). At `-ngl 8`, 32 slots, 64 tokens:
```
MTP       3.78 tok/s, draft acceptance 0.482 (41/85), mean len 2.86
baseline  4.47 tok/s (same flags, no -md)
```
MTP loses ~15% here: a verification pass with 2.86 tokens touches up to 2.86x more distinct
experts, so on a cache-miss-bound decode the extra I/O outweighs the saved passes. MTP is for
compute-bound decode, not this tier.

## Step 10 — vision and the factory-contention wall
`mmproj-F16.gguf` (0.9 GB) loads (`srv load_model: loaded multimodal model`), but the 8K vision
request at `-ngl 8`/32 slots was still in image prefill after 147 s (~53 of 8192 tokens,
2.7–3.0 tok/s) — ~45 min for that image at that config. Stopped by the orchestrator to free the GPU
for the factory's 35-lane census. Not a failure of the stream tier: the same binary does 27 tok/s
prefill when the trunk is fully on GPU with a 128-slot cache; image tokens are simply a very large
prefill and that config had only 8 layers on GPU.

GPU contention is exact and reproducible: at 18:50:38 the factory had 18.8 GB resident and the
128-slot CUDA cache alloc failed with
`cudaMalloc failed: out of memory` / `failed to allocate CUDA0 buffer of size 8349292544`.
Two minutes later the same command with 48 slots succeeded at 8.2 GB peak. Any recipe for this box
must either pre-flight free VRAM or use `-ngl <= 24` with a small cache.

## Step 11 — short-context sweep (factory census done, GPU idle)
Fixed `-ngl 99`, `-c 1024`, 65-token prompt, 57-token answer, server-reported timings. Full CSV:
`sweep.csv`, raw JSON `sweep.json`.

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

Reading:
- decode is almost linear in cache slots (9.2 → 19.9), because disk read per request halves
  (27.7 → 14.5 GB). The tier is I/O-bound, so VRAM for cache is the lever.
- I/O threads: 4 is clearly worse (prefill −25%, decode −10–17%); 8 and 16 are equal for decode,
  16 marginally better for prefill/TTFT at 128–192 slots. 8 is the sane default; 16 if prefill
  matters.
- load ~3.0 s with warm directory metadata; host RSS stays ~1.57–1.62 GB, zero swap. All the
  resident pressure is VRAM, not RAM.
- TTFT is prefill + first token: 4.3 s at 192s/16 vs 8.6 s at 48s/4. On a 65-token prompt.

## Step 12 — final coding probe at the best point
`-ngl 99`, 192s, 1024 ctx, 512-token budget: 81-token prompt at 33.90 tok/s, 197-token answer at
**22.33 tok/s**, `finish=stop`, complete correct `merge_sorted`; 16,573 MiB VRAM, VmHWM 1.62 GB,
0 swap, 272 major faults. This is the usable configuration.

## Step 13 — small-image vision retest (not the 8K case)
256×192 PNG, `--image-min-tokens 256`, `-ngl 99`, 128s, 2048 ctx:
```
prompt_n = 327   (256 image + text)
prompt   64.05 tok/s   (5.11 s)
decode   17.88 tok/s   (96 tok, cap hit in reasoning)
```
Reasoning correctly described "a red square in the upper-left, a blue rectangle lower-right,
and small text TEST IMAGE at the top centre". Vision is fine; the 8K image run earlier was simply a
low-offload config with a huge image-token prefill.

## Step 14 — final inventory
- Branch `qfn-disk-moe-work` @ `17979a712`; build `build-qfn`; weights 66.4 GB + MTP 4.14 GB +
  mmproj 0.9 GB under `/home/mark/models/gguf/qwen3.8-flash-next/`.
- No QFN server left running; port 11610 free; GPU returned to idle.
- Nothing in the live `build/bin`, llama-swap config, factory profiles or OTL lane was modified.
- Upstream fix (3*n_expert_used default) + rebase notes: `PATCH-UPSTREAM.md`.
- Public notes carried by the orchestrator: `EVILROBOTBUILDER/qfn-llama-notes`.
