"""
Unit checks for the fused same-input GEMM path (irodori_tts.fused_gemm).

Verifies, on a tiny DiT:
  1. fused forward == unfused forward (within reduction-order tolerance)
  2. install_fused_gemm refreshes in place (storage survives, values follow
     base-weight mutations - the CUDA-graph / hot-swap contract)
  3. remove_fused_gemm restores the unfused path exactly
  4. PEFT LoRA merge is reflected after a re-sync

Run: .venv/bin/python tools/test_fused_gemm.py
"""

import torch

from irodori_tts import fused_gemm
from irodori_tts.config import ModelConfig
from irodori_tts.model import TextToLatentRFDiT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32


def tiny_model() -> TextToLatentRFDiT:
    cfg = ModelConfig(
        latent_dim=8,
        model_dim=64,
        num_layers=2,
        num_heads=4,
        text_vocab_size=64,
        text_dim=32,
        text_layers=1,
        text_heads=2,
        speaker_dim=48,
        speaker_layers=1,
        speaker_heads=2,
        timestep_embed_dim=16,
        adaln_rank=8,
    )
    torch.manual_seed(0)
    model = TextToLatentRFDiT(cfg).to(device=DEVICE, dtype=DTYPE)
    # out_proj is zero-initialized (Echo-style), which makes the whole forward
    # return zeros at init and every comparison vacuous - randomize it.
    with torch.no_grad():
        for param in model.out_proj.parameters():
            param.normal_(0, 0.02)
    model.eval()
    return model


def forward(model: TextToLatentRFDiT) -> torch.Tensor:
    torch.manual_seed(1)
    bsz, latent_len, text_len, speaker_len = 2, 12, 6, 5
    cfg = model.cfg
    x_t = torch.randn(bsz, latent_len, cfg.patched_latent_dim, device=DEVICE, dtype=DTYPE)
    t = torch.rand(bsz, device=DEVICE, dtype=DTYPE)
    text_state = torch.randn(bsz, text_len, cfg.text_dim, device=DEVICE, dtype=DTYPE)
    text_mask = torch.ones(bsz, text_len, dtype=torch.bool, device=DEVICE)
    speaker_state = torch.randn(bsz, speaker_len, cfg.speaker_dim, device=DEVICE, dtype=DTYPE)
    speaker_mask = torch.ones(bsz, speaker_len, dtype=torch.bool, device=DEVICE)
    with torch.inference_mode():
        return model.forward_with_encoded_conditions(
            x_t=x_t,
            t=t,
            text_state=text_state,
            text_mask=text_mask,
            speaker_state=speaker_state,
            speaker_mask=speaker_mask,
        )


def max_rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.float().abs().max().clamp_min(1e-6)
    return ((a.float() - b.float()).abs().max() / denom).item()


def main() -> None:
    model = tiny_model()

    ref = forward(model)
    groups = fused_gemm.install_fused_gemm(model)
    assert groups == 2 * len(model.blocks), f"expected 2 groups/block, got {groups}"
    fused = forward(model)
    err = max_rel_err(fused, ref)
    # bf16 kernel reduction-order tolerance; identical math otherwise.
    assert err < 3e-2, f"fused output diverged: max rel err {err}"
    print(f"1. fused == unfused (max rel err {err:.2e}) OK")

    ptrs = [
        block.attention._fused_qkvg.data_ptr() for block in model.blocks
    ] + [block.mlp._fused_w13.data_ptr() for block in model.blocks]
    with torch.no_grad():
        model.blocks[0].attention.wq.weight.mul_(1.5)
        model.blocks[1].mlp.w1.weight.mul_(0.5)
    stale = forward(model)
    assert max_rel_err(stale, fused) < 1e-6, "fused path must ignore base edits until re-sync"
    fused_gemm.install_fused_gemm(model)
    new_ptrs = [
        block.attention._fused_qkvg.data_ptr() for block in model.blocks
    ] + [block.mlp._fused_w13.data_ptr() for block in model.blocks]
    assert ptrs == new_ptrs, "refresh must keep buffer storage (CUDA-graph contract)"
    resynced = forward(model)
    fused_gemm.remove_fused_gemm(model)
    assert all(b.attention._fused_qkvg is None and b.mlp._fused_w13 is None for b in model.blocks)
    unfused_after = forward(model)
    err = max_rel_err(resynced, unfused_after)
    assert err < 3e-2, f"re-synced fused output diverged after weight edit: {err}"
    print("2./3. in-place refresh + remove OK")

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("4. peft not installed - skipping LoRA merge check")
        return
    model = tiny_model()
    base_out = forward(model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type=None,
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=r"^blocks\.\d+\.attention\.(wq|wk|wv|gate)$",
            init_lora_weights=False,  # non-zero B so the delta is visible
        ),
    )
    peft_model.eval()
    inner = peft_model.get_base_model()
    peft_model.merge_adapter()
    merged_ref = forward(inner)
    assert max_rel_err(merged_ref, base_out) > 1e-3, "LoRA delta unexpectedly invisible"
    fused_gemm.install_fused_gemm(peft_model)
    merged_fused = forward(inner)
    err = max_rel_err(merged_fused, merged_ref)
    assert err < 3e-2, f"fused output missing merged LoRA delta: {err}"
    peft_model.unmerge_adapter()
    fused_gemm.install_fused_gemm(peft_model)
    unmerged_fused = forward(inner)
    err = max_rel_err(unmerged_fused, base_out)
    assert err < 3e-2, f"fused output should match base after unmerge: {err}"
    print("4. LoRA merge/unmerge tracked through sync OK")
    print("all fused-GEMM checks passed")


if __name__ == "__main__":
    main()
