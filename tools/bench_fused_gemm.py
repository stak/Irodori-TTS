#!/usr/bin/env python3
"""
Continuous-queue latency benchmark for the fused-GEMM path.

Runs one runtime configuration (set IRODORI_* in the environment; notably
IRODORI_DISABLE_FUSED_GEMM=0/1 for the A/B) and queues the same requests
back-to-back so the GPU never idles into a low-power state; reports per-text
medians. Writes a JSON result and the generated audio tensors so an A/B pair
of runs can be compared for both speed and output SNR.

Example (production-like, from the repo root):
  IRODORI_PERF_PROFILE=recommended IRODORI_COMPILE=1 IRODORI_DISABLE_FUSED_GEMM=1 \
  PYTHONPATH=. .venv/bin/python tools/bench_fused_gemm.py \
      --hf-checkpoint Aratako/Irodori-TTS-500M-v3 --model-precision bf16 \
      --lora-adapter <adapter_dir> --ref-embed <si.speaker.safetensors> \
      --out /tmp/bench_unfused.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch


TEXTS = {
    "short": "こんにちは、今日はいい天気ですね。",
    "medium": "昨日の続きから話すね。あの後、駅前の喫茶店で先輩と偶然会って、結局二時間も話し込んじゃった。",
    "long": (
        "それでね、来週の文化祭の出し物のことなんだけど、クラスのみんなはお化け屋敷がいいって言ってて、"
        "でも先生は準備時間が足りないんじゃないかって心配してるの。わたしとしては、せっかくの最後の文化祭だから、"
        "多少大変でも思い出に残ることをやりたいなって思ってるんだ。"
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", default=None)
    group.add_argument("--hf-checkpoint", default=None)
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--ref-embed", default=None, help="Speaker Inversion .speaker.safetensors path")
    parser.add_argument("--model-precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--codec-precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5, help="Per-text warmup iterations (capture/compile)")
    parser.add_argument("--iters", type=int, default=30, help="Per-text measured iterations")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", required=True, help="Output JSON path (audio saved next to it)")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    if args.checkpoint is not None:
        checkpoint = str(args.checkpoint)
    else:
        checkpoint = hf_hub_download(repo_id=str(args.hf_checkpoint), filename="model.safetensors")

    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=checkpoint,
            model_device="cuda",
            model_precision=str(args.model_precision),
            codec_device="cuda",
            codec_precision=str(args.codec_precision),
        )
    )

    def request(text: str) -> SamplingRequest:
        return SamplingRequest(
            text=text,
            ref_embed=args.ref_embed,
            no_ref=args.ref_embed is None,
            num_steps=int(args.num_steps),
            seed=int(args.seed),
            lora_adapter=args.lora_adapter,
            duration_ignore_speaker=True,
        )

    # Warmup: graph capture + (with IRODORI_COMPILE) warmup compiles, and it
    # boosts the GPU clocks right before measurement.
    for label, text in TEXTS.items():
        t0 = time.perf_counter()
        for _ in range(max(1, int(args.warmup))):
            runtime.synthesize(request(text), log_fn=None)
        print(f"[bench] warmup {label}: {time.perf_counter() - t0:.1f}s", flush=True)

    results: dict[str, dict] = {}
    audio_dir = Path(args.out).with_suffix("")
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Interleave the texts each iteration (continuous mixed queue, closer to
    # production traffic than N identical requests in a row).
    stage_series: dict[tuple[str, str], list[float]] = {}
    totals: dict[str, list[float]] = {label: [] for label in TEXTS}
    audio_saved: set[str] = set()
    t_bench = time.perf_counter()
    for i in range(int(args.iters)):
        for label, text in TEXTS.items():
            result = runtime.synthesize(request(text), log_fn=None)
            totals[label].append(float(result.total_to_decode))
            for stage, sec in result.stage_timings:
                stage_series.setdefault((label, stage), []).append(float(sec))
            if label not in audio_saved:
                torch.save(result.audio.cpu(), audio_dir / f"{label}.pt")
                audio_saved.add(label)
    bench_wall = time.perf_counter() - t_bench

    for label in TEXTS:
        stages = {
            stage: {
                "median_ms": statistics.median(series) * 1000.0,
                "p10_ms": sorted(series)[max(0, int(0.10 * len(series)) - 1)] * 1000.0,
                "p90_ms": sorted(series)[min(len(series) - 1, int(0.90 * len(series)))] * 1000.0,
                "n": len(series),
            }
            for (lbl, stage), series in stage_series.items()
            if lbl == label
        }
        results[label] = {
            "total_to_decode": {
                "median_ms": statistics.median(totals[label]) * 1000.0,
                "p10_ms": sorted(totals[label])[max(0, int(0.10 * len(totals[label])) - 1)] * 1000.0,
                "p90_ms": sorted(totals[label])[min(len(totals[label]) - 1, int(0.90 * len(totals[label])))] * 1000.0,
                "n": len(totals[label]),
            },
            "stages": stages,
        }

    payload = {
        "env": {
            key: os.environ.get(key, "")
            for key in (
                "IRODORI_PERF_PROFILE",
                "IRODORI_COMPILE",
                "IRODORI_DISABLE_FUSED_GEMM",
            )
        },
        "config": {
            "model_precision": args.model_precision,
            "codec_precision": args.codec_precision,
            "num_steps": args.num_steps,
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
            "lora_adapter": args.lora_adapter,
            "ref_embed": args.ref_embed,
            "device": torch.cuda.get_device_name(0),
        },
        "bench_wall_s": bench_wall,
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload["results"], ensure_ascii=False, indent=2), flush=True)
    print(f"[bench] wrote {args.out} (audio in {audio_dir}/)", flush=True)


if __name__ == "__main__":
    main()
