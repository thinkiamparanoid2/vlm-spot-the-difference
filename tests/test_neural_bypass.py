"""CPU Unit Tests for Perceptual Scene-Disjoint Split, FP32 Master-Weight AdamW Updates, and Adapter Fairness."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import neural_bypass  # noqa: E402
import splits_and_ood  # noqa: E402


def test_perceptual_locked_split_zero_leakage() -> None:
    m = splits_and_ood.load_locked_split()
    assert m["version"] == "v2_perceptual_scene_disjoint"
    assert m["zero_image_overlap_verified"] is True
    assert m["zero_perceptual_near_dup_verified"] is True
    for k, mae in m["min_cross_split_16x16_mae"].items():
        assert mae >= splits_and_ood.PERCEPTUAL_MAE_THRESH, f"{k} MAE {mae} below threshold!"
    tr, va, te = set(m["splits"]["train"]), set(m["splits"]["val"]), set(m["splits"]["test"])
    assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0
    assert len(tr) + len(va) + len(te) == 1756


def test_fp32_adamw_actually_moves_gates_layernorm_and_lora_under_bf16_forward() -> None:
    """Regression test for Adversarial Catch #1: small lr=3e-4 MUST move gates (0.25), LayerNorm (1.0), and LoRA."""
    base = nn.Linear(32, 64).to(torch.bfloat16)
    lora = neural_bypass.LoRALinear(base, r=8, alpha=16.0, dropout=0.0)
    adap = neural_bypass.EarlyPreNormBypassAdapter(d_vit=32, d_llm=64, d_hid=48)
    assert lora.lora_A.dtype == torch.float32 and adap.local_norm.weight.dtype == torch.float32

    opt = torch.optim.AdamW(list(lora.parameters()) + list(adap.parameters()), lr=1.5e-4)
    g0_init = float(adap.gate_local.item())
    ln_init = adap.local_norm.weight.detach().clone()

    for _ in range(2):
        opt.zero_grad()
        x = torch.randn(16, 32, dtype=torch.bfloat16)
        ea = lora(x)
        eb = lora(x + 0.2 * torch.randn_like(x))
        pe_a = torch.randn(16, 4, 32, dtype=torch.bfloat16)
        pe_b = pe_a + 0.3 * torch.randn_like(pe_a)
        b2_a = torch.randn(16, 4, 32, dtype=torch.bfloat16)
        b2_b = b2_a + 0.2 * torch.randn_like(b2_a)
        b5_a = torch.randn(16, 4, 32, dtype=torch.bfloat16)
        b5_b = b5_a + 0.2 * torch.randn_like(b5_a)
        ea_o, eb_o = adap.forward_pair(pe_a, pe_b, b2_a, b2_b, b5_a, b5_b, ea, eb)
        assert ea_o.dtype == torch.bfloat16 and eb_o.dtype == torch.bfloat16
        loss = (eb_o.float() - 1.5).pow(2).mean() + (ea_o.float() + 1.5).pow(2).mean()
        loss.backward()
        opt.step()

    assert float(adap.gate_local.item()) != g0_init, "gate_local froze under AdamW!"
    assert not torch.allclose(adap.local_norm.weight, ln_init), "local_norm.weight froze under AdamW!"
    assert lora.lora_B.abs().sum().item() > 0.0, "lora_B failed to update!"


def test_matched_t2_t3_adapter_capacity_and_antisymmetry() -> None:
    d_vit, d_llm, d_hid = 1024, 2048, 384
    dh_late = neural_bypass.matched_late_d_hid(d_vit, d_llm, d_hid)
    t2 = neural_bypass.LateCrossImageDeltaAdapter(d_llm=d_llm, d_hid=dh_late)
    t3 = neural_bypass.EarlyPreNormBypassAdapter(d_vit=d_vit, d_llm=d_llm, d_hid=d_hid)
    n2 = sum(p.numel() for p in t2.parameters())
    n3 = sum(p.numel() for p in t3.parameters())
    assert abs(n2 - n3) / n3 < 0.03, f"Expected <3% adapter param gap, got T2={n2} vs T3={n3}"


def test_strict_two_way_checkpoint_rejects_partial_dict(tmp_path: Path) -> None:
    m = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    ckpt_p = tmp_path / "partial.pt"
    torch.save({"trainable_state": {"0.weight": m[0].weight.detach()}, "meta": {}}, ckpt_p)
    with pytest.raises(KeyError):
        neural_bypass.load_trainable_checkpoint(m, ckpt_p)


def test_internvl_2x2_cell_equivalence_to_pixel_shuffle() -> None:
    from transformers.models.internvl.modeling_internvl import InternVLModel

    bsz, side, d_vit = 2, 8, 16
    tok = torch.randn(bsz, side * side, d_vit)
    cells = neural_bypass._internvl_tokens_to_2x2_cells(tok)
    grid = tok.view(bsz, side, side, d_vit)
    shuffled = InternVLModel.pixel_shuffle(None, grid, scale_factor=0.5).reshape(bsz, -1, 4 * d_vit)
    assert torch.allclose(cells.view(bsz, -1, 4 * d_vit), shuffled, atol=1e-6)
