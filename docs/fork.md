# Fork Notes

This repository is a fork of [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS).
The `upstream` remote points at that repository; `origin` is
[stak/Irodori-TTS](https://github.com/stak/Irodori-TTS). Clone `origin` (not
`upstream`) to get the changes described here.

`README.md` is kept as close to upstream as possible so upstream changes stay
easy to merge. Everything this fork adds or changes is documented here or in
[docs/performance.md](performance.md).

## Index

| Area | Where |
|---|---|
| Inference speed optimizations, `IRODORI_PERF_PROFILE`, `IRODORI_*` env vars, CUDA graphs, `torch.compile` | [docs/performance.md](performance.md) |
| `precompile.py` (pre-populate the `torch.compile` cache) | [precompile.py](#precompilepy) below |
| Compile / Triton on-disk cache location | [Compile and Triton cache](#compile-and-triton-cache-location) below |
| `diffusion_attn_no_text` LoRA target preset | [The `diffusion_attn_no_text` LoRA preset](#the-diffusion_attn_no_text-lora-preset) below |
| `merge_lora_adapters.py` (blend LoRA adapters) | [Merging LoRA adapters](#merging-lora-adapters-voice-blending) below |
| `blend_speaker_embeddings.py` (blend Speaker Inversion embeddings) | [Blending Speaker Inversion embeddings](#blending-speaker-inversion-embeddings) below |
| `--duration-ignore-speaker` / `duration_ignore_speaker` | [Duration prediction without the speaker condition](#duration-prediction-without-the-speaker-condition) below |
| Performance transfer (`--perf-wav` / `--perf-strength` / `--perf-normalize`), the SDEdit sampler start, and the `latent_stats.safetensors` that LoRA training now writes into each checkpoint | [Parameter Guide](parameters.md#performance-transfer) — the flags live with the rest of the CLI reference |
| SilentCipher's stdout chatter (the 48000 -> 44100 resample warning) | [SilentCipher watermark logging](#silentcipher-watermark-logging) below |
| Gradio additions (watermark toggle, LoRA hot-swap, profile header, offline-first checkpoints) | [Gradio additions](#gradio-additions) below |
| Runtime API additions (in-memory reference audio / speaker embedding) | [Runtime API additions](#runtime-api-additions) below |
| Per-candidate seeds for `--num-candidates > 1` | [Parameter Guide](parameters.md) (`--seed`) and [docs/performance.md](performance.md) |

## Performance and profiles

All inference-speed work lives in [docs/performance.md](performance.md): the
`IRODORI_PERF_PROFILE` switch (`upstream` by default, so outputs match
unmodified upstream bit-identically), the individual `IRODORI_DISABLE_*`
overrides, CUDA graph capture, text/latent bucketing, fp16 codec decode, and
the opt-in `IRODORI_COMPILE` path. Start there for anything speed-related.

## Compile and Triton cache location

Importing `irodori_tts` sets both compiler cache directories to one place under
the conventional user cache directory (`irodori_tts/__init__.py`):

```text
${XDG_CACHE_HOME:-~/.cache}/irodori-tts/inductor   # TORCHINDUCTOR_CACHE_DIR
${XDG_CACHE_HOME:-~/.cache}/irodori-tts/triton     # TRITON_CACHE_DIR
```

Upstream leaves PyTorch's defaults in place, which are `/tmp/torchinductor_$USER`
for inductor and `~/.triton/cache` for Triton. Consolidating them has two
consequences:

- **The inductor cache survives reboots.** On most Linux systems `/tmp` is
  cleared on boot (or is a tmpfs), so the upstream default silently throws away
  every compiled kernel. This is why [docs/performance.md](performance.md)'s
  advice to *run `precompile.py` once per machine* holds: the warmed cache is
  still there on the next boot. Under the upstream default it would have to be
  re-run after every reboot.
- **One directory to inspect or wipe.** To force a full recompile (after a
  torch/driver upgrade, or when debugging a suspected stale-cache problem):

  ```bash
  rm -rf ~/.cache/irodori-tts
  ```

Both variables are assigned with `os.environ.setdefault`, so:

- An explicitly exported `TORCHINDUCTOR_CACHE_DIR` or `TRITON_CACHE_DIR` still
  wins — set either one to opt back into upstream's location or to point at a
  faster/larger disk.
- Setting `XDG_CACHE_HOME` relocates the whole `irodori-tts` cache tree.

The assignment happens at package-import time, before torch or Triton are
imported, which is required for the variables to take effect.

## Duration prediction without the speaker condition

The duration predictor is conditioned on the speaker embedding: a `has_speaker`
flag selects between the learned null/unconditional speaker token and the actual
speaker state. This fork adds a switch that pins duration prediction to the
null/unconditional path while the speaker condition still drives timbre.

| Surface | Where |
|---|---|
| CLI | `infer.py --duration-ignore-speaker` (flag, default off) |
| Library | `SamplingRequest.duration_ignore_speaker: bool = False` (`irodori_tts/inference_runtime.py`) |
| Gradio | Checkbox *"Duration: ignore speaker (SI)"*, in **both** `gradio_app.py` and `gradio_app_voicedesign.py` |

**Why it exists.** When a per-character LoRA is trained speaker-unconditioned —
e.g. so a Speaker Inversion embedding or a reference clip stays applicable
afterwards — the LoRA config fully retrains the duration predictor (it is in
`modules_to_save`) with `has_speaker=False` only. The character's pacing then
lives entirely in the null/unconditional path, and the speaker-conditioned
duration path is never trained. Supplying *any* speaker condition at inference
flips `has_speaker=True` and routes length through that untrained path, shifting
the predicted duration off the intended pacing. This is **not** specific to
Speaker Inversion: reference audio shifts it too, empirically more than SI does.
Setting the flag keeps length on the null path and reproduces the
speaker-unconditioned pacing.

**Notes.**

- Default is off, because a duration predictor that *was* trained
  speaker-conditioned should let the speaker inform pacing.
- It has no effect when no speaker condition is supplied.
- Text-dependent length variation is unaffected — only the speaker branch of the
  duration predictor is bypassed.
- It does not change the sampler: the SI embedding or reference audio still
  conditions timbre exactly as before.

## `precompile.py`

`precompile.py` walks a production shape grid and populates the `torch.compile`
on-disk cache ahead of time, so no real request pays an on-demand compile.

```bash
IRODORI_COMPILE=1 IRODORI_PERF_PROFILE=recommended \
uv run --no-sync python precompile.py \
  --hf-checkpoint Aratako/Irodori-TTS-500M-v3 \
  --num-candidates 1,4 \
  --lora-adapter outputs/irodori_tts_lora/checkpoint_final
```

- Run it with the **same environment you serve with**: the same `IRODORI_*`
  variables, the same precision/device flags, and `IRODORI_COMPILE=1` (which
  needs a Triton toolchain, i.e. Linux/WSL2). Without `IRODORI_COMPILE` the
  script still exercises the shape grid but produces no compile cache.
- Re-run it after a torch/driver upgrade, a precision change, or a change in
  adapter structure.
- If production uses LoRA adapters, pass `--lora-adapter` so compilation sees
  the PEFT-wrapped module structure. Any adapter with the production adapter
  config works.
- Pass every production `--num-candidates` value; each candidate count is its
  own compile/graph shape.
- Results land in the consolidated cache described
  [above](#compile-and-triton-cache-location), so once per machine is enough.
  See [docs/performance.md](performance.md) for what the cache does and does not
  remove (per-process re-tracing still costs a few seconds).

See `uv run --no-sync python precompile.py --help` for the remaining options
(`--max-seconds`, model/codec device and precision, and the `--cfg-scale-text` /
`--cfg-scale-speaker` scales, where only zero vs. non-zero changes the shape
grid).

## The `diffusion_attn_no_text` LoRA preset

Upstream ships 11 `LORA_TARGET_PRESETS` (all of them tabulated in the
[Parameter Guide](parameters.md)). This fork adds a 12th:

```
diffusion_attn          ^blocks\.\d+\.attention\.(wq|wk|wv|wo|wk_text|wv_text|wk_speaker|wv_speaker|wk_caption|wv_caption|gate)$
diffusion_attn_no_text  ^blocks\.\d+\.attention\.(wq|wk|wv|wo|wk_speaker|wv_speaker|gate)$
```

`diffusion_attn_no_text` is `diffusion_attn` minus the **text and caption
cross-attention K/V projections**, so the DiT keeps reading text exactly as the
base model does. The output `gate` is deliberately kept: excluding it as well
was tried and reverted, because it costs adaptation capacity without protecting
the text path.

Pick it when fine-tuning on data that lacks the base model's annotation
vocabulary — for example the acting-direction emojis, which a default-preset
LoRA re-tunes away. **The effect is modest**: measured on a single-speaker set,
it recovers roughly 10–20% of the response the default preset loses, so treat it
as one lever among several rather than a fix.

No shipped config uses it; set `lora_target_modules: diffusion_attn_no_text`
explicitly. Note that adapters trained with it should only be merged with other
adapters using the same preset — see the mismatch warning under
[Merging LoRA adapters](#merging-lora-adapters-voice-blending).

## Merging LoRA adapters (voice blending)

`merge_lora_adapters.py` combines two or more adapter checkpoints trained on the
same base model into a single adapter directory, e.g. to blend two speaker
voices:

```bash
uv run --no-sync python merge_lora_adapters.py \
  --adapter outputs/lora_speaker_a/checkpoint_best_val_loss_0002000_0.490503 \
  --adapter outputs/lora_speaker_b/checkpoint_best_val_loss_0010000_0.714947 \
  --weights 0.7 0.3 \
  --output-dir outputs/lora_speaker_mix
```

The output has the same layout as a training adapter checkpoint and can be passed
directly to `infer.py --lora-adapter` or the server's per-request adapter field. No
base checkpoint is needed: only adapter tensors are read and written.

- LoRA weights are merged with PEFT's `add_weighted_adapter`. The default
  `--combination-type cat` concatenates ranks and reproduces the weighted sum of the
  source deltas exactly (merged rank = sum of source ranks); `linear` keeps the source
  rank but is approximate; `svd` re-decomposes at `--svd-rank`.
- Fully saved modules (`modules_to_save`, i.e. the duration predictor for the v3 LoRA
  config) are not low-rank deltas, so they are replaced with a weighted average of the
  source copies using weights normalized to sum to 1.
- Provenance (source adapters, weights, combination type) is recorded in the output's
  `irodori_lora_metadata.json`, and the merged adapter is reloaded after writing to
  verify it is usable (disable with `--skip-verify`).

Which adapters can be merged:

- **Required — same base weights.** All adapters must be trained from the same base
  checkpoint (e.g. all from the v3 base release). Adapters from different base
  checkpoints cannot be blended meaningfully; the script warns when the recorded base
  paths differ.
- **Required — same `modules_to_save` and plain LoRA.** Adapters must agree on their
  fully saved modules (the duration predictor for the v3 LoRA config), and DoRA
  adapters are rejected. Keep `lora_bias: none`.
- **Not required — equal rank.** The default `cat` combination (and `svd`) merges
  adapters of different ranks; only `linear` requires equal ranks.
- **Irrelevant — training hyperparameters.** `lora_alpha` (its scaling is folded into
  the merge), learning rate, step count, batch size, dropout, seed, and dataset size
  do not need to match.
- **Quality tips.** Prefer adapters trained with the same `lora_target_modules` preset
  (mismatches merge over the union, with a warning), and merge best-validation
  checkpoints rather than heavily overtrained ones — blending assumes the adapters'
  deltas are small, and large deltas mix less predictably. Note that the shipped
  configs do not agree on a preset: `configs/train_500m_v3_lora.yaml` uses
  `diffusion_attn` while `configs/train_500m_v3_voice_design_lora.yaml` uses
  `all_linear`, so adapters trained from different configs will mismatch. The
  full preset list is in the [Parameter Guide](parameters.md).

## Blending Speaker Inversion embeddings

`blend_speaker_embeddings.py` blends two or more Speaker Inversion checkpoints into a
single embedding, e.g. to create an intermediate voice between two learned speakers:

```bash
uv run --no-sync python blend_speaker_embeddings.py \
  --embed outputs/speaker_inversion/a/checkpoint_best_val_loss_0002400_0.696416.speaker.safetensors \
  --embed outputs/speaker_inversion/b/checkpoint_best_val_loss_0002600_0.684481.speaker.safetensors \
  --weights 0.5 0.5 \
  --output outputs/speaker_inversion/ab_mix.speaker.safetensors
```

The output is a standard `.speaker.safetensors` usable with `--ref-embed`, and blend
provenance is written to `<output>.blend.json`. The default `--mode lerp` (weighted
mean; requires equal token counts across sources) usually interpolates cleanly because
the base model's speaker manifold was trained across many speakers; if a blend sounds
muddy, try the experimental `--mode concat`, which concatenates the token sequences
instead of assuming token-slot correspondence. Embeddings blend meaningfully only when
trained against the same base checkpoint.

The blend itself is also available as a library function,
`irodori_tts.speaker_inversion.blend_speaker_embeddings(embeddings, weights, mode=...)`,
and the resulting tensor can be passed directly to the runtime via
`SamplingRequest.ref_speaker_embedding` (an in-memory alternative to `ref_embed`), so
callers such as servers can blend at request time without writing intermediate files.

## Runtime API additions

`SamplingRequest` (`irodori_tts/inference_runtime.py`) gains a few fork-only
fields beyond the upstream set:

| Field | Purpose |
|---|---|
| `duration_ignore_speaker` | See [above](#duration-prediction-without-the-speaker-condition). |
| `ref_audio` / `ref_audio_sample_rate` | In-memory reference waveform, so callers need not write a temp file to use `--ref-wav`-style conditioning. |
| `ref_speaker_embedding` | In-memory Speaker Inversion embedding tensor, an alternative to the `ref_embed` file path. Pairs with the blend helper above. |
| `lora_hot_swap` | Swap LoRA weights in place so cached CUDA graphs survive an adapter switch. See [docs/performance.md](performance.md). |
| `apply_watermark` | Disable SilentCipher watermarking for a request (default on). |

`SamplingResult.used_seeds` reports the per-candidate seeds actually used;
`infer.py` prints them next to each saved file. See the `--seed` row in the
[Parameter Guide](parameters.md) for the per-candidate seed semantics.

## SilentCipher watermark logging

The `silentcipher` library writes to stdout with bare `print` calls, so upstream
emits two lines on **every** generation:

```text
Using the default SDR of 47 dB
WARNING! Reducing the sampling rate of the original audio from 48000 -> 44100. High frequency components may be lost!
```

This fork captures that output in `irodori_tts/watermark.py` and re-emits it
through the module logger at `DEBUG`, so it is off by default and still
available via `logging.getLogger("irodori_tts.watermark").setLevel(DEBUG)`.
Nothing else changes: the same bytes are watermarked, and the payload still
decodes.

**The resample warning is benign.** The codec produces 48 kHz audio while the
watermark model is the 44.1 kHz one, so the library resamples down, embeds, and
resamples back to 48 kHz before returning. The only content that cannot survive
is above 22.05 kHz, and the codec puts no measurable energy there — on a sample
generation, everything above 20 kHz accounted for 0.0000% of total energy and
the 48k -> 44.1k -> 48k round trip measured **62 dB** SNR against the input.
That is 15 dB *quieter* than the watermark signal the same call intentionally
injects (`message_sdr: 47` in the model's `hparams.yaml`), so the resample is
not even the dominant perturbation. Switching to the 16 kHz watermark model
would be the choice that actually costs audible bandwidth; the 44.1 kHz model is
correct here.

To skip watermarking (and its ~15 ms) entirely, use `apply_watermark` — see
[Runtime API additions](#runtime-api-additions).

## Gradio additions

`gradio_app.py` (the base-model UI) adds:

- **SilentCipher Watermark** checkbox (default on).
- **LoRA Hot-Swap** checkbox (default off) — keeps cached CUDA graphs across
  adapter switches; a tiny floating-point drift can accumulate per swap.
- A **performance profile header** showing the resolved `IRODORI_PERF_PROFILE`
  and how to switch it.
- **Offline-first checkpoint resolution**, opt-in via
  `IRODORI_OFFLINE_FIRST_CHECKPOINT=1`, which resolves Hugging Face checkpoints
  from the local cache first and skips a network round-trip per click. While a
  cached copy exists, a newer `model.safetensors` published upstream is not
  picked up automatically.

`gradio_app_voicedesign.py` has **none** of the four above. The only fork
addition it shares with `gradio_app.py` is the *"Duration: ignore speaker (SI)"*
checkbox.

Both apps insert `duration_ignore_speaker` into `_run_generation` right after
`duration_scale` — the **15th** positional argument in `gradio_app.py` (of 33)
and the **14th** in `gradio_app_voicedesign.py` (of 31), since `duration_scale`
sits one slot earlier there. `gradio_client` scripts written against upstream
argument lists must therefore be rebuilt rather than appended to.
See the *Gradio API surface* note in [docs/performance.md](performance.md).
