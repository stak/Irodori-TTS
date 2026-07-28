# Inference Performance Fork Notes

This fork adds a set of inference-speed optimizations on top of upstream
Irodori-TTS. With `IRODORI_PERF_PROFILE=recommended` on the reference setup
(RTX 40-series, 40 steps, ~4 s utterance, LoRA adapter, watermark enabled,
locked GPU clocks), steady-state `total_to_decode` in the Gradio app drops
from **~1.0 s to ~0.25 s** (Windows-native, fp32 settings). Opting into bf16
model precision brings it to **~0.20 s**, and additionally enabling
torch.compile on Linux/WSL2 to **~0.14-0.15 s** (see
[Precision Choice](#precision-choice) and
[torch.compile](#torchcompile-linux--wsl2-opt-in)). Without locked clocks,
GPU power management adds run-to-run variance (see
[Latency variance](#latency-variance-gpu-clocks)).

All optimizations are inference-only. Training code paths are untouched.

This document covers the speed work only. For the fork's other changes — extra
scripts, the `duration_ignore_speaker` switch, runtime API additions — see
[Fork Notes](fork.md).

## Performance Profile

The optimizations whose outputs differ from upstream are grouped behind one
switch:

| `IRODORI_PERF_PROFILE` | Meaning |
|---|---|
| `upstream` (default) | TF32, LoRA merge, the sampler CUDA graphs, the duration-prediction CUDA graph, fp16 decode and text bucketing are all **off**. Outputs are **bit-identical to unmodified upstream Irodori-TTS** (for `num_candidates > 1` the fork's per-candidate seed derivation applies regardless of profile; see the summary table). |
| `recommended` | The fork's tuned set: all seven on. This is the configuration every measurement in this document refers to (the fused-GEMM rows state their own measurement setup). |

An unrecognized `IRODORI_PERF_PROFILE` value raises `ValueError` at startup
rather than falling back to a default. The value is trimmed and lowercased, so
`RECOMMENDED` works; an empty or whitespace-only value counts as unset.

The individual variables (`IRODORI_DISABLE_*`, `IRODORI_TEXT_BUCKETS`)
override the profile in both directions — e.g. `IRODORI_DISABLE_TF32=1`
forces TF32 off under `recommended`, and `IRODORI_DISABLE_TF32=0` forces it
on under `upstream`. Only the exact string `1` disables an optimization: any
other non-empty value (`0`, `true`, `yes`, ...) **forces it on**, so
`IRODORI_DISABLE_FP16_DECODE=true` *enables* fp16 decode. An empty value is
treated as unset and defers to the profile.

The four optimizations marked `always on` in the table below are exact
(bit-identical) and unconditional. Being exact is not what makes an
optimization unconditional, though: the two CUDA graph rows are also exact
against eager execution, yet stay profile-gated because capture costs time
and interacts with bucketing.

`IRODORI_COMPILE` is a separate opt-in because it needs a Triton toolchain.

## Summary of Changes

| Change | Devices | Output impact | Gate |
|--------|---------|---------------|------|
| Cache timestep-embedding frequency table | all | exact (bit-identical) | always on |
| Vectorized `find_flattening_point` (tail trim) | all | exact | always on |
| Reuse encoded conditions from duration prediction | all | exact | always on |
| Remove per-step GPU syncs in the Euler loop | all | exact | always on |
| TF32 tensor-core matmul for fp32 | CUDA (Ampere+) | ~41 dB SNR vs upstream (inaudible) | profile; `IRODORI_DISABLE_TF32` |
| LoRA adapter merged into base weights per request | all | fp rounding only | profile; `IRODORI_DISABLE_LORA_MERGE` |
| CUDA per-step graph replay of the sampling loop | CUDA only | exact vs eager; see bucketing note | profile; `IRODORI_DISABLE_CUDA_GRAPH` |
| CUDA graph replay of condition encoding + duration prediction | CUDA only | exact (bit-identical vs eager) | profile; `IRODORI_DISABLE_DURATION_GRAPH` |
| fp16 codec decode (decoder-only, deterministic algorithms) | CUDA only | ~58-60 dB SNR vs fp32 (inaudible, deterministic) | profile; `IRODORI_DISABLE_FP16_DECODE` |
| Fused same-input GEMMs in the DiT (wq/wk/wv/gate and w1/w3 concatenated) | all | ~30-45 dB SNR eager (deterministic); under `IRODORI_COMPILE` a different sampling trajectory (judge by ear) | profile; `IRODORI_DISABLE_FUSED_GEMM` |
| Inductor GEMM autotuning for the compiled DiT (opt-in) | CUDA + Triton | different sampling trajectory (judge by ear); deterministic | `IRODORI_COMPILE_AUTOTUNE=1` (requires `IRODORI_COMPILE=1`) |
| Text-length bucketing (short texts padded to 64 instead of max_text_len) | all | ~41 dB SNR for short texts (inaudible, deterministic) | profile; `IRODORI_TEXT_BUCKETS` |
| torch.compile-fused kernels replayed inside the CUDA step graphs (opt-in) | CUDA + Triton (Linux/WSL2) | different sampling trajectory (judge by ear); deterministic | `IRODORI_COMPILE=1` to enable |
| Latent-length bucketing (graphs shared across lengths) | CUDA only | ~47 dB SNR when padding occurs (inaudible, deterministic) | `IRODORI_CUDA_GRAPH_BUCKET=1` disables padding |
| LoRA hot-swap keeping cached graphs | CUDA only | tiny fp drift per swap | `SamplingRequest.lora_hot_swap` (`gradio_app.py` checkbox; default off) |
| Per-candidate seeds for `num_candidates > 1` (candidate i draws from seed + i) | all | different multi-candidate outputs per seed vs upstream; single-candidate unchanged | always on (semantic API change, reported via `used_seeds`) |
| `gradio_app.py`: SilentCipher watermark toggle (not in `gradio_app_voicedesign.py`) | - | none (watermark on by default) | - |
| `gradio_app.py`: offline-first HF checkpoint resolution (not in `gradio_app_voicedesign.py`) | - | none | `IRODORI_OFFLINE_FIRST_CHECKPOINT=1` to enable |

## Prerequisites and Assumptions

The headline speedup comes from **CUDA Graphs**, which assumes:

- **An NVIDIA GPU with CUDA** (`Model Device = cuda`). On CPU/MPS/XPU the
  graph path deactivates itself and behavior matches upstream (the exact
  optimizations above still apply).
- **TF32 requires Ampere or newer** (RTX 30/40/50, A100, ...). On older GPUs
  the flag is ignored by PyTorch.
- The graph fast path engages only for `cfg_guidance_mode=independent`
  (the default) without `rescale_k/rescale_sigma` and without
  `speaker_kv_scale`. Other configurations silently fall back to eager
  execution, i.e. upstream behavior plus the exact optimizations.
- Graph capture is validated against eager execution at capture time; any
  capture failure disables graphs for the session and falls back to eager.

The optimization targets the **launch-overhead-bound** regime: this model's
per-step compute is small, so eager sampling time is dominated by CPU-side
kernel launches (especially on Windows, where Triton/`torch.compile` is not
available for CUDA). CUDA graph replay removes that overhead. On Linux/WSL2,
torch.compile can additionally be layered on top of the graphs to shrink the
kernels themselves (see [torch.compile](#torchcompile-linux--wsl2-opt-in)).

## Environment Variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `IRODORI_PERF_PROFILE` | `upstream` | `recommended` enables the six profile-gated optimizations below. Trimmed and lowercased; an unrecognized value raises `ValueError` |
| `IRODORI_DISABLE_TF32` | (profile) | `1` disables TF32 matmul, `0` forces it on |
| `IRODORI_DISABLE_LORA_MERGE` | (profile) | `1` keeps LoRA adapters unmerged (upstream behavior), `0` forces merging |
| `IRODORI_DISABLE_CUDA_GRAPH` | (profile) | `1` disables graph capture/replay entirely, `0` forces it on |
| `IRODORI_DISABLE_DURATION_GRAPH` | (profile) | `1` keeps condition encoding + duration prediction eager (sampler graphs unaffected). `0` re-enables it, but the duration graph additionally requires the sampler graphs, so `0` alone does nothing under `upstream` — see the note below |
| `IRODORI_DISABLE_FP16_DECODE` | (profile) | `1` keeps the codec decoder in fp32 (exact decode, ~2x slower), `0` forces fp16 decode. No-op unless codec precision is `fp32` *and* the codec device is CUDA — with `--codec-precision bf16` the flag is silently ignored in both directions |
| `IRODORI_TEXT_BUCKETS` | (profile: `64` / `0`) | Comma-separated text-length buckets (tokens); short texts are padded to the smallest fitting bucket instead of max_text_len. `0` disables (upstream padding); empty is treated as unset |
| `IRODORI_DISABLE_FUSED_GEMM` | (profile) | `1` keeps the DiT's wq/wk/wv/gate and w1/w3 projections as separate GEMMs, `0` forces the fused single-GEMM path (see [Fused same-input GEMMs](#fused-same-input-gemms)) |
| `IRODORI_COMPILE_AUTOTUNE` | `0` | `1` benchmarks Triton GEMM candidates against cuBLAS per matmul shape when compiling (inductor `max_autotune_gemm`). Only meaningful with `IRODORI_COMPILE=1`; see the fused-GEMM section for when it helps and when it hurts |
| `IRODORI_COMPILE` | `0` | `1` runs the DiT through torch.compile and replays the fused kernels inside the CUDA step graphs. Requires a working Triton toolchain (Linux/WSL2 + C compiler); no effect on outputs' determinism, but the sampling trajectory changes |
| `IRODORI_CUDA_GRAPH_BUCKET` | `16` | Latent-length bucket size in patched steps; `1` disables padding |
| `IRODORI_CUDA_GRAPH_CACHE` | `64` | Max cached graph entries (per-entry VRAM is small; pool and condition buffers are shared) |
| `IRODORI_OFFLINE_FIRST_CHECKPOINT` | `0` | `1` makes `gradio_app.py` (not `gradio_app_voicedesign.py`) resolve HF checkpoints from the local cache first (skips the network round-trip, but does not pick up new uploads) |

The two graph toggles are **ANDed**: the duration graph engages only when
`IRODORI_DISABLE_CUDA_GRAPH` and `IRODORI_DISABLE_DURATION_GRAPH` are *both*
enabled. So `IRODORI_DISABLE_CUDA_GRAPH=1` also kills the duration graph, and
setting only `IRODORI_DISABLE_DURATION_GRAPH=0` under the default `upstream`
profile has no effect — pair it with `IRODORI_DISABLE_CUDA_GRAPH=0` or use the
`recommended` profile.

The compiled-kernel and Triton on-disk caches are relocated to
`${XDG_CACHE_HOME:-~/.cache}/irodori-tts/`; see
[Fork Notes](fork.md#compile-and-triton-cache-location).

The default (`upstream` profile with nothing else set) reproduces upstream
outputs **bit-identically**; the remaining always-on optimizations are exact.

## Recommended Configurations

| Scenario | Settings |
|---|---|
| Upstream parity, output comparison, one-shot `infer.py` runs | defaults (nothing set) |
| Windows interactive / batch production | `IRODORI_PERF_PROFILE=recommended`; bf16 model + fp32 codec precision recommended |
| Linux/WSL2 maximum speed | `recommended` + `IRODORI_COMPILE=1` + `IRODORI_COMPILE_AUTOTUNE=1`; run `precompile.py` once beforehand with the *same* variables (see torch.compile section) |
| Serving long input | keep the caller's chunking from emitting chunks in the ~23.1-23.7 s band, where both fused GEMM and autotune measured a regression (see [Fused same-input GEMMs](#fused-same-input-gemms)). One long utterance is fine; repeated chunks landing in that bucket pay it every time |
| Rotating LoRA adapters | any of the above + `lora_hot_swap=true` (non-DoRA adapters, `modules_to_save` at most `duration_predictor`) |
| Speaker-inversion or reference-audio conditioning | as above; SI shapes are stable and reuse graphs, each new reference-audio length captures once (~1 s) |
| Best-of-N (`num_candidates > 1`) | as above; each candidate count is its own graph/compile shape, so fix one operating `n` where possible |

## Precision Choice

- **Model Precision = bf16** is worth trying: sample_rf drops a further ~23%
  (measured 216 -> 169 ms; total_to_decode ~242 -> ~196 ms on the reference
  setup) and same-seed outputs remain bit-reproducible. Unlike the SNR-graded
  changes above, bf16 sampling follows a *different trajectory* — outputs are
  effectively a different take of the same text (predicted duration can shift
  by a frame), so judge it by ear, not SNR. LoRA merge rounding also lands in
  bf16. Keep fp32 when exact fp32 fidelity or fp32-tagged reproducibility
  matters.
- **Codec Precision should stay fp32**: under the `recommended` profile the
  fp16 decode path already runs the decoder at half precision speed (~10 ms)
  with ~60 dB SNR while keeping an fp32 encoder. `--codec-precision` accepts
  only `fp32` and `bf16` (there is no `fp16` codec precision — fp16 exists only
  as the internal decode-path conversion), and selecting `bf16` is not faster
  while lowering quality (bf16 decode measured ~42 dB) and moving the
  reference-audio *encoder* off fp32. Note that `bf16` also disables the fp16
  decode path entirely, since that path requires an fp32 codec.

## Fused same-input GEMMs

`JointAttention` computes wq/wk/wv/gate from one input and `SwiGLU` computes
w1/w3 from one input. At this model's sizes each projection GEMM is
occupancy-bound (widening out_features barely changes kernel time), so the
recommended profile concatenates each group's weights and runs one GEMM per
group (12 layers x 2 groups). Measured over the production M range
(latent-bucket x CFG-batch row counts, 16..2256), the fused attention GEMM
runs at a median 0.44x of the four separate GEMMs and the fused SwiGLU at
0.89x of two.

End-to-end (RTX PRO 6000 Blackwell, bf16 model, `recommended` +
`IRODORI_COMPILE=1`, LoRA + speaker-inversion request, medians of 30
back-to-back runs): sample_rf 109 -> 94 ms (~3.8 s utterance) and
211 -> 135 ms (~10.6 s utterance); total_to_decode -12% / -30%.

Caveats:

- **cuBLAS shape cliffs**: sm_120/cu128 cuBLAS heuristics have narrow
  single-shape cliffs. In the production range the only *net* regression is
  row count 592 (a ~23.1-23.7 s utterance's non-CFG steps at batch 1):
  the fused attention GEMM runs 1.7x slower there and end-to-end
  sample_rf regresses ~+9% for utterances in that band. Everywhere else
  fused wins or ties (small SwiGLU-only cliffs at rows 208/224/400/416 are
  outweighed by the attention win at those same shapes).
- `IRODORI_COMPILE_AUTOTUNE=1` removes those cliffs at the kernel level
  (Triton beats the cliffed cuBLAS choice 4x at rows 592) and measured
  fastest for short/medium utterances (sample_rf -22% / -40% vs unfused
  cuBLAS). The one regression measured against plain fused was +4.5% at a
  ~23.1 s utterance - i.e. inside the same cliff bucket - which is
  consistent with the default `dynamic` compile choosing one tuned tile and
  reusing it across latent lengths. Because both regressions are confined
  to particular utterance *lengths* rather than growing with length, what
  decides the outcome is the length distribution a workload produces: a
  server-side chunker that repeatedly emits chunks landing in the bad
  bucket pays it on every chunk. Measured on the serving setup with
  chunking effectively off (a `chunk_min_chars` high enough that long input
  stays one utterance), autotune is a small net win with no long-text
  regression, and it is the recommended serving configuration. Keep it off
  for a workload whose chunk lengths you have not measured.
- **LoRA**: the fused buffers mirror the merged base weights and are
  refreshed in place on every LoRA load/merge/unmerge/hot-swap (cached
  CUDA graphs survive exactly as they do for hot-swap). When the active
  adapter cannot be merged (merge disabled by profile/override, DoRA, or a
  merge failure) the runtime disables fusion for the session, drops cached
  graphs, and logs a warning - so under `upstream`-style merge-off setups
  this optimization is effectively unavailable.
- **Output**: eager fused output measured ~30-45 dB SNR vs unfused (kernel
  reduction order, deterministic). Under `IRODORI_COMPILE` the fused path
  compiles different kernels, which - like enabling compile itself -
  yields a different sampling trajectory: same text/duration/loudness,
  decorrelating over long utterances. Judge by ear.
- **VRAM**: the fused buffers duplicate the DiT projection weights
  (~190M params, ~380 MiB at bf16).

## torch.compile (Linux / WSL2, opt-in)

With `IRODORI_COMPILE=1`, `encode_conditions`, `build_context_kv_cache` and
`forward_with_encoded_conditions` run through torch.compile, and the fused
Triton kernels are replayed inside the existing CUDA step graphs: inductor's
kernel fusion stacks with graph replay's zero launch overhead. Measured on
the reference setup (bf16 model, WSL2): sample_rf ~169 -> ~105-117 ms,
total_to_decode ~196 -> ~135-153 ms. Neither piece wins alone: compiled
kernels without graph replay were *slower* than the eager graphs (fusion does
not pay for the per-step launch overhead), and graphs without compile leave
the fusion gains on the table.

Requirements and behavior:

- Needs a working Triton toolchain: Linux or WSL2, CUDA torch build, and a C
  compiler (`apt-get install build-essential`). On Windows-native (no
  Triton) leave it off; the flag only changes how kernels are generated, so
  everything else in this document applies unchanged.
- Compilation happens during the first request's warmup for each new shape,
  never inside a capture (capture-time recompiles invalidate the capture; the
  runtime pre-builds the RoPE caches and avoids trace-unstable code paths to
  guarantee this). A cold inductor cache costs ~3.5 min of compiles across
  the full shape range; the on-disk cache cuts later processes to ~1 min.
- `IRODORI_COMPILE_AUTOTUNE=1` is part of the cache identity: autotuned
  kernels are separate cache entries, so a cache warmed without it does not
  serve a process running with it (and vice versa). Autotuning also
  benchmarks candidates per GEMM shape, which makes a cold run
  substantially slower than the figures above. Run `precompile.py` with the
  same value the server will use.
- Outputs change (fused kernels = different float schedule), like switching
  model precision: same seed remains deterministic - verified bit-identical
  across independent processes - but it is a different take than the
  non-compiled output. Judge by ear.
- LoRA behavior is three-staged (measured, RTX 4090/WSL2): the **first load
  of each adapter path** in a process triggers a recompile (~40 s with a cold
  disk cache, ~9 s once cached) — hot-swap does not avoid this, because
  loading registers a new named adapter; **swapping among already-loaded
  adapters** with hot-swap recompiles nothing (~0.1 s); a **plain switch**
  (hot-swap off) additionally drops all captured graphs.

### Recompilation and recapture triggers

torch.compile and CUDA graph capture are separate layers with different
invalidation rules and lifetimes:

| Trigger | torch.compile | CUDA graphs |
|---|---|---|
| New shape (candidate count, text bucket) | recompile — cached on disk across processes | capture (~1 s), per process |
| New latent length | dynamic after the second distinct length (free) | capture per length bucket |
| CFG scale values | no effect (combine runs outside compiled code) | new capture (values are baked in) |
| CFG term on/off (a scale set to 0) | recompile (batch shape changes) | new capture |
| First load of an adapter path | recompile (~40 s cold / ~9 s disk-cached) | survives with hot-swap, dropped otherwise |
| Swap among loaded adapters (hot-swap) | none | none |
| `num_steps`, schedule, sway, `cfg_min/max_t`, seed | none | none |
| Process restart | re-trace per trace unit (~8-12 s each; kernels come from the disk cache) | all captures redone lazily |

Practical consequences:

- **Run `precompile.py` once per machine** with the production settings
  (same `IRODORI_*` variables, `IRODORI_COMPILE=1`, every production
  `--num-candidates` value and every production `--lora-adapter`). This
  moves the cold-compile minutes to a chosen point in time; without it, each
  uncached shape stalls its first real request. *Once* per machine is enough
  only because this fork relocates the inductor cache out of `/tmp` so it
  survives a reboot — see
  [Fork Notes](fork.md#compile-and-triton-cache-location), which also covers
  how to wipe the cache after a torch/driver upgrade.
- **Per-process warmup cannot be cached away**: each process re-traces once
  per trace unit and per loaded adapter (~9-12 s each). For adapter
  rotation, request each adapter once right after startup (with hot-swap
  enabled); all later switches are then instant.
- Reference-audio conditioning makes shapes per-request (each reference
  length is a new shape); speaker-inversion embeddings have fixed token
  counts and stay on the cached path.

## Graph Capture Lifecycle

Graphs are captured lazily: the first request at a new shape (length bucket ×
text bucket × candidate count × CFG configuration) pays a one-time capture
cost (~1 s per shape; a few seconds for `num_candidates > 1`), and every
following request with that shape replays the captured graph. The first
request of a session additionally pays the one-time codec-decoder and
watermarker setup (~40 ms each). There is no pre-capture step; in steady
state the set of graphs converges to exactly the shapes the workload uses
(each entry holds ~16 MiB of driver-side memory).

Notes:

- Graphs are keyed by tensor shapes and CFG scales. `Num Steps`,
  `Time Schedule`, `Sway Coeff`, `CFG Min/Max t` and `Seed` can be changed
  freely without re-capture. Changing `CFG Scale Text/Speaker` values,
  `Num Candidates`, precision/device, or supplying reference audio triggers a
  fresh capture per length bucket (one-time, ~1 s each).
- The `predict_duration` stage (condition encoding + duration head) is also
  replayed as one CUDA graph (~14 ms -> ~3-4 ms per request on the reference
  setup). It is captured lazily on the first eligible request (~0.1 s
  one-time) and validated bit-exact against eager at capture.
  Reference-audio and speaker-embedding requests are not eligible and run the
  unchanged eager code. A non-default `max_text_len` does **not** fall back to
  eager: it only yields a different shape signature, so it captures its own
  graph entry. Unlike the sampler graphs, this graph is dropped on
  *every* LoRA switch — hot-swap explicitly permits
  `modules_to_save=duration_predictor`, which replaces module storage the
  duration graph captured — and recaptures on the next request.
- Changing the LoRA Adapter Directory drops all cached graphs unless
  **LoRA Hot-Swap** is enabled. Hot-swap swaps adapter weights in place
  (unmerge old, merge new) so graphs survive; a tiny floating-point drift can
  accumulate per swap. It is refused automatically for adapters whose
  `modules_to_save` replaces modules used inside the graph (anything other
  than `duration_predictor`) and for DoRA adapters.

## Latency Variance (GPU Clocks)

After these optimizations the sampler is short enough that consumer-GPU
power management dominates run-to-run variance: after a few idle seconds the
GPU drops to a low-power state and the next request runs partly at low
clocks (e.g. ~150 ms vs ~50 ms `sample_rf` for back-to-back requests). For
consistent latency, lock clocks (`nvidia-smi -lgc <min>,<max>`, requires
admin) or set the NVIDIA Control Panel power mode to "Prefer maximum
performance".

## Output Differences vs Upstream

Same seed remains deterministic in all configurations. The
recommended-profile changes below cause numerical differences from upstream
that are all far below audibility. (Opt-in bf16 model precision and
`IRODORI_COMPILE` instead change the sampling trajectory outright — a
different take of the same text — and are covered in their own sections
above.)

- **TF32 + LoRA merge**: measured ~41 dB SNR against upstream output for the
  same seed.
- **Length bucketing**: when a request's latent length is padded to the
  bucket boundary, attention runs over a longer (masked) sequence; the
  masked math is equivalent but kernel reduction order changes, giving
  ~47 dB SNR vs an unpadded run. Results are still deterministic per length.
  With `IRODORI_CUDA_GRAPH_BUCKET=1` (no padding), graph replay is
  bit-identical to eager execution.
- **LoRA hot-swap** (opt-in): each in-place unmerge/merge accumulates
  rounding on the order of the fp32 epsilon.
- **Text-length bucketing** (recommended profile: bucket 64): texts of at most 64 tokens
  are padded to 64 instead of the checkpoint's max_text_len (256), removing
  ~190 masked keys from every cross-attention step (~-16 ms sample_rf, ~-9 ms
  of it vs no bucketing at all for typical short texts). The masked math is
  equivalent; kernel reduction order changes, measured ~41 dB SNR end to end
  for short texts. Deterministic per text length. Duration features keep the
  max_text_len normalization, so predicted durations are unaffected by the
  bucket choice (identical predicted frames in verification); in rare
  rounding-boundary cases the integer frame count could still differ by one.
  Long texts (and requests with an explicit `max_text_len`) are unaffected.
- **fp16 codec decode** (recommended profile, CUDA): the DACVAE decode-only modules
  (`quantizer.out_proj` + decoder) run in fp16 while the encoder stays fp32,
  so reference-audio encoding is unchanged. Measured ~60 dB SNR vs fp32
  decode (end-to-end ~58 dB after watermarking) — numerically cleaner than
  the TF32 matmul change above. cuDNN is forced to deterministic conv
  algorithms for reduced-precision decode calls (half-precision autoselect
  is otherwise nondeterministic run-to-run, and the deterministic algorithms
  are not measurably slower here); this also makes an explicitly selected
  `bf16` codec precision reproducible, which it previously was not.

## Rejected decode optimizations (measured)

For future reference, these were evaluated for `decode_latent` and rejected —
the DACVAE decoder is **GPU-compute-bound**, not launch-bound:

- **CUDA graph replay** of the decoder: 19.1 -> 18.3 ms (~4%); not worth the
  captured-shape management. Padding the latent to shared bucket lengths also
  perturbs the *entire* output (~68-72 dB SNR, global — the decoder is not
  shift-local end to end), not just the trimmed tail.
- **`cudnn.benchmark` scoped to the decoder**: warm time unchanged (19.1 ms)
  and each previously unseen latent length pays a ~1 s autotune stall. This
  reconfirms the earlier regression that led to matmul-only TF32.
- **Conv TF32 without benchmark**: cuDNN picks the same kernels; output and
  timing are bit-for-bit unchanged.

## Known Limitations / Behavior Changes

- **One-shot CLI (`infer.py`) pays capture cost under the recommended
  profile**: the graph path captures on the first request, which is pure
  overhead for a single-generation process (~+0.5-1 s). Keep the default
  `upstream` profile (or set `IRODORI_DISABLE_CUDA_GRAPH=1`) for one-shot
  CLI runs, and keep `IRODORI_COMPILE` off there.
- **VRAM**: cached graphs add roughly 1-1.5 GiB once a workload has touched
  the full 15 s duration range (24 latent buckets x 2 text buckets; ~16 MiB
  of driver-side graph memory per entry, plus the shared memory pool and
  per-text-bucket condition buffers). Workloads that use fewer shapes hold
  proportionally fewer graphs. `IRODORI_TEXT_BUCKETS=0` roughly halves this.
  Upstream uses correspondingly less.
- **Offline-first checkpoint resolution** (opt-in,
  `IRODORI_OFFLINE_FIRST_CHECKPOINT=1`): `gradio_app.py` then resolves HF-hub
  checkpoints from the local cache first, skipping a network round-trip per
  click. While a cached copy exists, a newer `model.safetensors` published
  upstream is **not** picked up automatically; clear the HF cache entry (or
  download manually) to update.
- **Gradio API surface**: `_run_generation` takes additional inputs, and one of
  them is inserted **mid-signature**, so `gradio_client` calls written against
  upstream must have their argument lists rebuilt rather than extended:
  - `gradio_app.py`: `duration_ignore_speaker` at position **15** (right after
    `duration_scale`), then `lora_hot_swap` and `apply_watermark` appended at
    the end (positions 32 and 33 of 33).
  - `gradio_app_voicedesign.py`: `duration_ignore_speaker` at position **14**
    (again right after `duration_scale`, which sits one slot earlier here) of
    31; it has no hot-swap or watermark input.
- **Reference-audio requests and per-request `max_text_len` overrides**
  produce different conditioning shapes per request, so each new reference
  length captures its own graphs on first use. Speaker-embedding (SI) and
  no-reference requests have stable conditioning shapes and reuse their
  graphs across requests.
- Upstream functionality is otherwise preserved. Configurations not eligible
  for the graph path (`joint`/`alternating` CFG, temporal rescale,
  speaker-KV scaling, non-CUDA devices) run through the unchanged eager
  path; VoiceDesign/caption checkpoints, v2 checkpoints, manual duration and
  multiple candidates are supported on both paths.
