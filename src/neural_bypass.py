"""End-to-End Neural Cross-Image Residual Bypass & Pure-PyTorch FP32-Master LoRA for Two-Image VLMs.

All trainable parameters (`LoRALinear`, `LateCrossImageDeltaAdapter`, `EarlyPreNormBypassAdapter`)
are maintained in `torch.float32` so AdamW never suffers bfloat16 mantissa underflow on small
updates (gates, LayerNorm scales, or decayed LoRA weights), casting only the output residual back
to the frozen backbone's activation dtype.

Supports both distinct VLM families (`Qwen3-VL-2B / 8B` and `InternVL3.5-2B-HF`) under three
strictly controlled trainable regimes (100% neural, ZERO OpenCV, ZERO prompt text hints, 1.0x tokens):
  - `lora_only`    (T1): Frozen standard ViT + rank-r LoRA on LLM attention (`q, k, v, o`).
  - `late_delta`   (T2): T1 + learned Cross-Image Delta Projector on POST-merger tokens `(E_B - E_A)`.
  - `early_bypass` (T3): T1 + learned Pre-Norm PatchEmbed + Early-ViT (Blocks 2 & 5) Cross-Image
                         Residual Bypass injected directly into `(E_A, E_B)` before the LLM.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

ArchMode = Literal["lora_only", "late_delta", "early_bypass"]


class LoRALinear(nn.Module):
    """FP32-master-weight LoRA wrapper compatible with bfloat16 AND bitsandbytes 4-bit Linear4bit."""

    def __init__(self, base_layer: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        in_features = int(base_layer.in_features)
        out_features = int(base_layer.out_features)
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        ref_param = next(base_layer.parameters())
        dev = ref_param.device
        # Keep master trainable parameters strictly in FP32 to prevent bf16 AdamW update rounding to 0
        self.lora_A = nn.Parameter(torch.empty((r, in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        base_out = self.base_layer(x, *args, **kwargs)
        x_f32 = self.drop(x.float())
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(device=base_out.device, dtype=base_out.dtype)


def inject_llm_lora(
    model: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> int:
    """Freeze entire model, then wrap target linear projections inside the language_model with FP32 LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    lm = getattr(model.model, "language_model", None)
    if lm is None:
        raise ValueError(f"Could not locate model.model.language_model on {type(model)}")

    replaced = 0
    for _, parent_mod in list(lm.named_modules()):
        for child_name, child_mod in list(parent_mod.named_children()):
            if child_name in target_names and hasattr(child_mod, "in_features") and not isinstance(child_mod, LoRALinear):
                setattr(parent_mod, child_name, LoRALinear(child_mod, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


def _symmetric_per_channel_rms(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Detached symmetric per-channel RMS `(1, D)` so A-vs-B swap is perfectly anti-symmetric/equivariant."""
    rms_a = a.pow(2).mean(dim=0, keepdim=True).sqrt()
    rms_b = b.pow(2).mean(dim=0, keepdim=True).sqrt()
    return (0.5 * (rms_a + rms_b)).clamp(min=1e-3).detach()


class LateCrossImageDeltaAdapter(nn.Module):
    """Post-Merger Control (T2, FP32 master weights): computes cross-image deltas ONLY from final merged tokens (E_A, E_B).

    Uses identical symmetric per-channel RMS normalization and peak-amax pooling as T3 so T3 vs T2
    strictly isolates Pre-Norm + Early-ViT representations vs Post-Merger representations.
    """

    def __init__(self, d_llm: int, d_hid: int = 384) -> None:
        super().__init__()
        self.d_llm = d_llm
        self.local_norm = nn.LayerNorm(2 * d_llm)
        self.local_fc1 = nn.Linear(2 * d_llm, d_hid)
        self.local_fc2 = nn.Linear(d_hid, d_llm)

        # Global vector: [g_mean, g_std, g_amax] -> 3 * d_llm (matched structure with T3, zero LayerNorm)
        self.global_fc1 = nn.Linear(3 * d_llm, d_hid)
        self.global_fc2 = nn.Linear(d_hid, d_llm)

        self.gate_local = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.gate_global = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        nn.init.zeros_(self.local_fc2.weight)
        nn.init.zeros_(self.local_fc2.bias)
        nn.init.zeros_(self.global_fc2.weight)
        nn.init.zeros_(self.global_fc2.bias)

    def forward_pair(self, ea: torch.Tensor, eb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = ea.dtype
        ea_f = ea.float()
        eb_f = eb.float()

        diff = eb_f - ea_f
        diff_abs = diff.abs()
        loc_in = torch.cat([diff, diff_abs], dim=-1)
        loc_out = self.local_fc2(F.gelu(self.local_fc1(self.local_norm(loc_in))))

        rms = _symmetric_per_channel_rms(ea_f, eb_f)
        g_mean = diff.mean(dim=0, keepdim=True) / rms
        g_std = (eb_f.std(dim=0, keepdim=True, correction=0) - ea_f.std(dim=0, keepdim=True, correction=0)) / rms
        g_amax = diff_abs.amax(dim=0, keepdim=True) / rms
        g_in = torch.tanh(torch.cat([g_mean, g_std, g_amax], dim=-1))
        glob_out = self.global_fc2(F.gelu(self.global_fc1(g_in)))

        delta = torch.tanh(self.gate_local) * loc_out + torch.tanh(self.gate_global) * glob_out
        return (ea_f - 0.5 * delta).to(orig_dtype), (eb_f + 0.5 * delta).to(orig_dtype)


class EarlyPreNormBypassAdapter(nn.Module):
    """Core Architecture (T3, FP32 master weights): rescues Pre-LayerNorm PatchEmbed + Early-ViT (Blocks 2 & 5) deltas."""

    def __init__(self, d_vit: int, d_llm: int, d_hid: int = 384) -> None:
        super().__init__()
        self.d_vit = d_vit
        self.d_llm = d_llm

        in_local = 6 * d_vit
        self.local_norm = nn.LayerNorm(in_local)
        self.local_fc1 = nn.Linear(in_local, d_hid)
        self.local_fc2 = nn.Linear(d_hid, d_llm)

        in_global = 3 * d_vit
        self.global_fc1 = nn.Linear(in_global, d_hid)
        self.global_fc2 = nn.Linear(d_hid, d_llm)

        self.gate_local = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.gate_global = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        nn.init.zeros_(self.local_fc2.weight)
        nn.init.zeros_(self.local_fc2.bias)
        nn.init.zeros_(self.global_fc2.weight)
        nn.init.zeros_(self.global_fc2.bias)

    def forward_pair(
        self,
        pe_a: torch.Tensor,
        pe_b: torch.Tensor,
        b2_a: torch.Tensor,
        b2_b: torch.Tensor,
        b5_a: torch.Tensor,
        b5_b: torch.Tensor,
        ea: torch.Tensor,
        eb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = ea.dtype
        pa, pb = pe_a.float(), pe_b.float()
        h2a, h2b = b2_a.float(), b2_b.float()
        h5a, h5b = b5_a.float(), b5_b.float()
        ea_f, eb_f = ea.float(), eb.float()

        pe_diff = pb - pa
        pe_cell_mean = pe_diff.mean(dim=1)
        pe_cell_abs = pe_diff.abs().mean(dim=1)
        pe_sub_std_a = pa.std(dim=1, correction=0)
        pe_sub_std_b = pb.std(dim=1, correction=0)
        pe_sub_std_diff = pe_sub_std_b - pe_sub_std_a

        b2_cell_diff = (h2b - h2a).mean(dim=1)
        b5_diff_raw = h5b - h5a
        b5_cell_diff = b5_diff_raw.mean(dim=1)
        b5_cell_max = b5_diff_raw.abs().amax(dim=1)

        loc_cat = torch.cat(
            [pe_cell_mean, pe_cell_abs, pe_sub_std_diff, b2_cell_diff, b5_cell_diff, b5_cell_max],
            dim=-1,
        )
        loc_out = self.local_fc2(F.gelu(self.local_fc1(self.local_norm(loc_cat))))

        pa_flat = pa.reshape(-1, self.d_vit)
        pb_flat = pb.reshape(-1, self.d_vit)
        rms = _symmetric_per_channel_rms(pa_flat, pb_flat)
        g_mean = (pb_flat.mean(dim=0, keepdim=True) - pa_flat.mean(dim=0, keepdim=True)) / rms
        g_std = (pb_flat.std(dim=0, keepdim=True, correction=0) - pa_flat.std(dim=0, keepdim=True, correction=0)) / rms
        g_hf = pe_sub_std_diff.mean(dim=0, keepdim=True) / rms
        g_in = torch.tanh(torch.cat([g_mean, g_std, g_hf], dim=-1))
        glob_out = self.global_fc2(F.gelu(self.global_fc1(g_in)))

        delta = torch.tanh(self.gate_local) * loc_out + torch.tanh(self.gate_global) * glob_out
        return (ea_f - 0.5 * delta).to(orig_dtype), (eb_f + 0.5 * delta).to(orig_dtype)


def matched_late_d_hid(d_vit: int, d_llm: int, early_d_hid: int) -> int:
    """Compute `d_hid` for LateCrossImageDeltaAdapter so T2 and T3 have matched adapter parameter counts."""
    # Early params ~ early_d_hid * (9 * d_vit + 2 * d_llm)
    # Late params  ~ late_d_hid  * (5 * d_llm + 2 * d_llm) = late_d_hid * 7 * d_llm
    target = early_d_hid * (9 * d_vit + 2 * d_llm)
    return max(128, int(round(target / float(7 * d_llm))))


def attach_qwen3vl_bypass(model: nn.Module, arch_mode: ArchMode, d_hid: int = 384) -> nn.Module | None:
    """Monkey-patch `model.model.get_image_features` on Qwen3-VL (2B or 8B) with FP32 neural bypass."""
    if arch_mode == "lora_only":
        return None

    visual = model.model.visual
    d_vit = int(visual.config.hidden_size)
    d_llm = int(visual.config.out_hidden_size)
    merge_sq = int(visual.spatial_merge_size) ** 2
    n_blocks = len(visual.blocks)
    b_early1 = 2
    b_early2 = min(5, n_blocks - 1) if n_blocks <= 24 else 6

    dev = next(visual.parameters()).device
    adapter: nn.Module
    if arch_mode == "late_delta":
        dh2 = matched_late_d_hid(d_vit, d_llm, d_hid)
        adapter = LateCrossImageDeltaAdapter(d_llm=d_llm, d_hid=dh2).to(device=dev, dtype=torch.float32)
    elif arch_mode == "early_bypass":
        adapter = EarlyPreNormBypassAdapter(d_vit=d_vit, d_llm=d_llm, d_hid=d_hid).to(
            device=dev, dtype=torch.float32
        )
    else:
        raise ValueError(f"Unknown arch_mode: {arch_mode}")

    model.model.cross_image_adapter = adapter
    orig_get_image_features = model.model.get_image_features

    def patched_get_image_features(pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor | None = None, **kwargs):
        captured: dict[str, torch.Tensor] = {}
        handles = []
        if arch_mode == "early_bypass":
            handles.append(
                visual.patch_embed.register_forward_hook(
                    lambda _m, _i, out: captured.__setitem__("pe", out.detach())
                )
            )
            handles.append(
                visual.blocks[b_early1].register_forward_hook(
                    lambda _m, _i, out: captured.__setitem__(
                        "b2", (out[0] if isinstance(out, tuple) else out).detach()
                    )
                )
            )
            handles.append(
                visual.blocks[b_early2].register_forward_hook(
                    lambda _m, _i, out: captured.__setitem__(
                        "b5", (out[0] if isinstance(out, tuple) else out).detach()
                    )
                )
            )
        try:
            with torch.no_grad():
                vis_out = orig_get_image_features(pixel_values, image_grid_thw=image_grid_thw, **kwargs)
        finally:
            for h in handles:
                h.remove()

        chunks = list(vis_out.pooler_output)
        if len(chunks) >= 2 and len(chunks) % 2 == 0:
            if arch_mode == "late_delta":
                for k in range(0, len(chunks), 2):
                    if chunks[k].shape == chunks[k + 1].shape:
                        chunks[k], chunks[k + 1] = adapter.forward_pair(chunks[k], chunks[k + 1])
            elif arch_mode == "early_bypass":
                patch_sizes = [int(c.shape[0]) * merge_sq for c in chunks]
                pe_splits = torch.split(captured["pe"].reshape(sum(patch_sizes), d_vit), patch_sizes)
                b2_splits = torch.split(captured["b2"].reshape(sum(patch_sizes), d_vit), patch_sizes)
                b5_splits = torch.split(captured["b5"].reshape(sum(patch_sizes), d_vit), patch_sizes)
                for k in range(0, len(chunks), 2):
                    if chunks[k].shape == chunks[k + 1].shape:
                        m_tok = chunks[k].shape[0]
                        chunks[k], chunks[k + 1] = adapter.forward_pair(
                            pe_splits[k].view(m_tok, merge_sq, d_vit),
                            pe_splits[k + 1].view(m_tok, merge_sq, d_vit),
                            b2_splits[k].view(m_tok, merge_sq, d_vit),
                            b2_splits[k + 1].view(m_tok, merge_sq, d_vit),
                            b5_splits[k].view(m_tok, merge_sq, d_vit),
                            b5_splits[k + 1].view(m_tok, merge_sq, d_vit),
                            chunks[k],
                            chunks[k + 1],
                        )
        vis_out.pooler_output = tuple(chunks)
        return vis_out

    model.model.get_image_features = patched_get_image_features
    return adapter


def _internvl_tokens_to_2x2_cells(tok_no_cls: torch.Tensor) -> torch.Tensor:
    """Convert InternViT `(B, 1024, D_vit)` row-major 32x32 grid into `(B, 256, 4, D_vit)` matching pixel_shuffle(0.5)."""
    bsz, n_tok, d_vit = tok_no_cls.shape
    side = int(round(n_tok**0.5))
    assert side * side == n_tok and side % 2 == 0, f"Unexpected InternViT grid n_tok={n_tok}"
    grid = tok_no_cls.view(bsz, side // 2, 2, side // 2, 2, d_vit)
    return grid.permute(0, 1, 3, 2, 4, 5).contiguous().view(bsz, (side // 2) ** 2, 4, d_vit)


def attach_internvl_bypass(model: nn.Module, arch_mode: ArchMode, d_hid: int = 384) -> nn.Module | None:
    """Monkey-patch `model.model.get_image_features` on InternVL3.5-2B-HF with FP32 neural bypass."""
    if arch_mode == "lora_only":
        return None

    vt = model.model.vision_tower
    d_vit = int(model.config.vision_config.hidden_size)
    d_llm = int(model.config.text_config.hidden_size)
    dev = next(vt.parameters()).device

    adapter: nn.Module
    if arch_mode == "late_delta":
        dh2 = matched_late_d_hid(d_vit, d_llm, d_hid)
        adapter = LateCrossImageDeltaAdapter(d_llm=d_llm, d_hid=dh2).to(device=dev, dtype=torch.float32)
    elif arch_mode == "early_bypass":
        adapter = EarlyPreNormBypassAdapter(d_vit=d_vit, d_llm=d_llm, d_hid=d_hid).to(
            device=dev, dtype=torch.float32
        )
    else:
        raise ValueError(f"Unknown arch_mode: {arch_mode}")

    model.model.cross_image_adapter = adapter
    orig_get_image_features = model.model.get_image_features

    def patched_get_image_features(pixel_values: torch.Tensor, **kwargs):
        captured: dict[str, torch.Tensor] = {}
        handles = []
        if arch_mode == "early_bypass":
            handles.append(
                vt.embeddings.patch_embeddings.register_forward_hook(
                    lambda _m, _i, out: captured.__setitem__("pe", out.detach())
                )
            )
            handles.append(
                vt.encoder.layer[2].register_forward_hook(
                    lambda _m, _i, out: captured.__setitem__(
                        "b2", (out[0] if isinstance(out, tuple) else out)[:, 1:, :].detach()
                    )
                )
            )
            handles.append(
                vt.encoder.layer[5].register_forward_hook(
                    lambda _m, _i, out: captured.__setitem__(
                        "b5", (out[0] if isinstance(out, tuple) else out)[:, 1:, :].detach()
                    )
                )
            )
        try:
            with torch.no_grad():
                vis_out = orig_get_image_features(pixel_values=pixel_values, **kwargs)
        finally:
            for h in handles:
                h.remove()

        proj = vis_out.pooler_output  # (B_img, 256, D_llm)
        bsz = proj.shape[0]
        if bsz >= 2 and bsz % 2 == 0:
            rows = [proj[i] for i in range(bsz)]
            if arch_mode == "late_delta":
                for k in range(0, bsz, 2):
                    rows[k], rows[k + 1] = adapter.forward_pair(rows[k], rows[k + 1])
            elif arch_mode == "early_bypass":
                pe_c = _internvl_tokens_to_2x2_cells(captured["pe"])
                b2_c = _internvl_tokens_to_2x2_cells(captured["b2"])
                b5_c = _internvl_tokens_to_2x2_cells(captured["b5"])
                for k in range(0, bsz, 2):
                    rows[k], rows[k + 1] = adapter.forward_pair(
                        pe_c[k], pe_c[k + 1], b2_c[k], b2_c[k + 1], b5_c[k], b5_c[k + 1], rows[k], rows[k + 1]
                    )
            vis_out.pooler_output = torch.stack(rows, dim=0)
        return vis_out

    model.model.get_image_features = patched_get_image_features
    return adapter


def count_trainable_parameters(model: nn.Module) -> dict[str, int]:
    lora_p = 0
    adapter_p = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, f"Trainable param {name} must be FP32, got {p.dtype}"
            if "cross_image_adapter" in name:
                adapter_p += p.numel()
            else:
                lora_p += p.numel()
    return {"lora_params": lora_p, "adapter_params": adapter_p, "total_trainable": lora_p + adapter_p}


def save_trainable_checkpoint(model: nn.Module, path: Path, meta: dict | None = None) -> None:
    state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"trainable_state": state, "meta": meta or {}}, path)


def load_trainable_checkpoint(model: nn.Module, path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["trainable_state"]
    expected = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if set(state.keys()) != set(expected.keys()):
        missing_in_ckpt = sorted(set(expected.keys()) - set(state.keys()))[:5]
        extra_in_ckpt = sorted(set(state.keys()) - set(expected.keys()))[:5]
        raise KeyError(
            f"Strict two-way checkpoint mismatch! missing_in_ckpt={missing_in_ckpt}, extra_in_ckpt={extra_in_ckpt}"
        )
    for k, target_p in expected.items():
        v = state[k]
        if tuple(v.shape) != tuple(target_p.shape):
            raise ValueError(f"Shape mismatch on {k}: ckpt {tuple(v.shape)} vs model {tuple(target_p.shape)}")
        target_p.data.copy_(v.to(device=target_p.device, dtype=target_p.dtype))
    return ckpt.get("meta", {})
