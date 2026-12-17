"""White-box Qwen3-VL Vision Encoder layer-by-layer probing (raw + anisotropy-free centered cosine)
and Early-ViT (Blocks 1-6) adaptive spatial patch-delta ROI localization.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import uniform_filter
from transformers.models.qwen3_vl.modeling_qwen3_vl import get_vision_position_ids


@dataclass
class ViTProbeResult:
    # Length 25: indices 0..23 = Qwen3VLVisionBlock 0..23; index 24 = final PatchMerger output
    layer_mean_cos_dist: list[float]
    layer_top5_cos_dist: list[float]
    layer_centered_cos_dist: list[float]
    layer_anisotropy: list[float]
    shallow_mean_dist: float  # mean over blocks 0..2
    early_top5_dist: float  # mean top-5% distance over Early-ViT blocks 1..6
    early_conc_ratio: float  # mean (top-5% / mean) over Early-ViT blocks 1..6 (AUC=0.893 vs 2px jitter)
    mid_top5_dist: float  # legacy blocks 8..15
    deep_merger_mean_dist: float
    deep_merger_top5_dist: float
    deep_merger_centered_dist: float
    invariance_collapse_ratio: float
    vit_roi_box_frac: tuple[float, float, float, float]  # legacy mid-ViT box
    vit_roi_peak_score: float
    vit_concentration_ratio: float
    early_roi_box_frac: tuple[float, float, float, float]  # adaptive Early-ViT (B1-B6) ROI box
    early_roi_peak_score: float


@dataclass
class ViTNullThresholds:
    tau_vit_roi_peak_floor: float
    tau_vit_conc: float  # legacy Mid-ViT (B8-B15)
    tau_early_conc: float  # Early-ViT (B1-B6) concentration threshold
    tau_early_top5_identity: float  # Early-ViT (B1-B6) top-5% upper bound of benign micro-jitter
    tau_deep_semantic_high: float


def _peak_box_on_grid(
    grid_map: np.ndarray,
    win_frac: float = 0.20,
    pad_frac: float = 0.07,
) -> tuple[tuple[float, float, float, float], float]:
    gh, gw = grid_map.shape
    wh = max(2, int(round(gh * win_frac)))
    ww = max(2, int(round(gw * win_frac)))
    smoothed = uniform_filter(grid_map.astype(np.float32), size=(wh, ww), mode="nearest")
    idx = int(np.argmax(smoothed))
    cy, cx = divmod(idx, gw)
    peak_val = float(smoothed[cy, cx])

    half_w = 0.5 * win_frac + pad_frac
    half_h = 0.5 * win_frac + pad_frac
    cx_f = (cx + 0.5) / gw
    cy_f = (cy + 0.5) / gh
    x0 = max(0.0, cx_f - half_w)
    y0 = max(0.0, cy_f - half_h)
    x1 = min(1.0, cx_f + half_w)
    y1 = min(1.0, cy_f + half_h)
    if x1 - x0 < 0.32:
        mid = 0.5 * (x0 + x1)
        x0, x1 = max(0.0, mid - 0.16), min(1.0, mid + 0.16)
    if y1 - y0 < 0.32:
        mid = 0.5 * (y0 + y1)
        y0, y1 = max(0.0, mid - 0.16), min(1.0, mid + 0.16)
    return (float(x0), float(y0), float(x1), float(y1)), peak_val


def _adaptive_bbox_on_grid(
    grid_map: np.ndarray,
    z_thresh: float = 2.2,
    pad_frac: float = 0.08,
    min_span: float = 0.30,
    max_span: float = 0.72,
) -> tuple[tuple[float, float, float, float], float]:
    """Adaptive ROI box over Early-ViT (B1-B6) high-divergence patch cluster(s).

    Stays tight (30%) around small OCR / disappear edits, and expands smoothly up to 72%
    to capture both origin and destination when an object shifts position.
    """
    gh, gw = grid_map.shape
    smooth3 = uniform_filter(grid_map.astype(np.float32), size=(min(3, gh), min(3, gw)), mode="nearest")
    peak_val = float(smooth3.max())
    mu = float(smooth3.mean())
    sd = float(smooth3.std())
    if sd < 1e-6:
        return _peak_box_on_grid(grid_map, win_frac=0.20, pad_frac=0.07)

    mask = smooth3 >= (mu + z_thresh * sd)
    if int(mask.sum()) < 2:
        return _peak_box_on_grid(grid_map, win_frac=0.20, pad_frac=0.07)

    ys, xs = np.where(mask)
    # Trim extreme 5% outlier pixels if scattered across image, keeping core changed support
    y0_f = float(np.quantile(ys, 0.05)) / gh - pad_frac
    y1_f = float(np.quantile(ys, 0.95) + 1.0) / gh + pad_frac
    x0_f = float(np.quantile(xs, 0.05)) / gw - pad_frac
    x1_f = float(np.quantile(xs, 0.95) + 1.0) / gw + pad_frac

    # If the box became too wide (> max_span), center a tight peak window around argmax instead
    if (x1_f - x0_f) > max_span or (y1_f - y0_f) > max_span:
        idx = int(np.argmax(smooth3))
        cy, cx = divmod(idx, gw)
        cx_f, cy_f = (cx + 0.5) / gw, (cy + 0.5) / gh
        half_w = min(max_span * 0.5, max(min_span * 0.5, 0.5 * (x1_f - x0_f)))
        half_h = min(max_span * 0.5, max(min_span * 0.5, 0.5 * (y1_f - y0_f)))
        x0_f, x1_f = cx_f - half_w, cx_f + half_w
        y0_f, y1_f = cy_f - half_h, cy_f + half_h

    x0_f, x1_f = max(0.0, x0_f), min(1.0, x1_f)
    y0_f, y1_f = max(0.0, y0_f), min(1.0, y1_f)
    if x1_f - x0_f < min_span:
        mid = 0.5 * (x0_f + x1_f)
        x0_f, x1_f = max(0.0, mid - 0.5 * min_span), min(1.0, mid + 0.5 * min_span)
    if y1_f - y0_f < min_span:
        mid = 0.5 * (y0_f + y1_f)
        y0_f, y1_f = max(0.0, mid - 0.5 * min_span), min(1.0, mid + 0.5 * min_span)
    return (float(x0_f), float(y0_f), float(x1_f), float(y1_f)), peak_val


class Qwen3VLViTProber:
    """Zero-modification forward-hook probe over all 24 Qwen3VLVisionBlocks + final PatchMerger."""

    def __init__(self, model, processor, probe_max_pixels: int = 512 * 32 * 32) -> None:
        self.model = model
        self.visual = model.model.visual
        self.image_processor = processor.image_processor
        self.probe_max_pixels = probe_max_pixels
        self.device = next(self.visual.parameters()).device

    @staticmethod
    def _compute_stage_stats(ha: torch.Tensor, hb: torch.Tensor) -> tuple[torch.Tensor, float, float, float, float]:
        ha_f = ha.float()
        hb_f = hb.float()
        d_raw = (1.0 - (F.normalize(ha_f, dim=-1) * F.normalize(hb_f, dim=-1)).sum(dim=-1)).clamp_(min=0.0)
        k = max(1, int(round(0.05 * d_raw.numel())))
        mean_raw = float(d_raw.mean().item())
        top5_raw = float(torch.topk(d_raw, k).values.mean().item())

        # Token-centered cosine distance eliminates final-block global mean-vector anisotropy (||mu||/||h|| -> 1.0)
        mu = 0.5 * (ha_f.mean(dim=0, keepdim=True) + hb_f.mean(dim=0, keepdim=True))
        aniso = float((mu.norm() / ha_f.norm(dim=-1).mean().clamp(min=1e-6)).item())
        ha_c = ha_f - mu
        hb_c = hb_f - mu
        d_cen = (1.0 - (F.normalize(ha_c, dim=-1) * F.normalize(hb_c, dim=-1)).sum(dim=-1)).clamp_(min=0.0)
        mean_cen = float(d_cen.mean().item())
        return d_raw, mean_raw, top5_raw, mean_cen, aniso

    @torch.inference_mode()
    def probe_pair(self, img_a: Image.Image, img_b: Image.Image) -> ViTProbeResult:
        if img_b.size != img_a.size:
            img_b_aligned = img_b.resize(img_a.size, Image.Resampling.BICUBIC)
        else:
            img_b_aligned = img_b

        proc = self.image_processor(
            images=[img_a, img_b_aligned],
            return_tensors="pt",
            size={"shortest_edge": 128 * 32 * 32, "longest_edge": self.probe_max_pixels},
        )
        pixel_values = proc["pixel_values"].to(self.device)
        grid_thw = proc["image_grid_thw"].to(self.device)
        assert grid_thw.shape[0] == 2 and torch.equal(grid_thw[0], grid_thw[1]), (
            f"Expected identical grid_thw for aligned pair, got {grid_thw}"
        )

        n_patches = int(grid_thw[0].prod().item())
        gh = int(grid_thw[0, 1].item())
        gw = int(grid_thw[0, 2].item())

        pos_ids = get_vision_position_ids(
            grid_thw[:1],
            self.visual.spatial_merge_size,
            kwargs={},
        )
        h_idx = pos_ids[:, 0].cpu().numpy()
        w_idx = pos_ids[:, 1].cpu().numpy()

        layer_mean: list[float] = []
        layer_top5: list[float] = []
        layer_cen: list[float] = []
        layer_aniso: list[float] = []
        early_patch_dists: list[torch.Tensor] = []
        mid_patch_dists: list[torch.Tensor] = []

        def make_block_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                d_raw, m_raw, t5_raw, m_cen, aniso = self._compute_stage_stats(
                    h[:n_patches], h[n_patches : 2 * n_patches]
                )
                layer_mean.append(m_raw)
                layer_top5.append(t5_raw)
                layer_cen.append(m_cen)
                layer_aniso.append(aniso)
                if 1 <= layer_idx <= 6:
                    early_patch_dists.append(d_raw.detach())
                if 8 <= layer_idx <= 15:
                    mid_patch_dists.append(d_raw.detach())

            return _hook

        handles = [
            blk.register_forward_hook(make_block_hook(idx))
            for idx, blk in enumerate(self.visual.blocks)
        ]
        try:
            vis_out = self.visual(pixel_values, grid_thw=grid_thw)
        finally:
            for hdl in handles:
                hdl.remove()

        merged = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out[1]
        n_merged = merged.shape[0] // 2
        _, merger_mean, merger_top5, merger_cen, merger_aniso = self._compute_stage_stats(
            merged[:n_merged], merged[n_merged : 2 * n_merged]
        )

        layer_mean.append(merger_mean)
        layer_top5.append(merger_top5)
        layer_cen.append(merger_cen)
        layer_aniso.append(merger_aniso)

        # Early-ViT (Blocks 1-6) crisp spatial map before global self-attention smearing
        early_avg = torch.stack(early_patch_dists, dim=0).mean(dim=0).cpu().numpy()
        early_grid = np.zeros((gh, gw), dtype=np.float32)
        early_grid[h_idx, w_idx] = early_avg
        early_box, early_peak = _adaptive_bbox_on_grid(early_grid)
        early_conc = float(
            np.mean(
                np.asarray(layer_top5[1:7], dtype=np.float64)
                / np.maximum(np.asarray(layer_mean[1:7], dtype=np.float64), 1e-6)
            )
        )

        # Legacy Mid-ViT (Blocks 8-15) map for direct ablation comparison
        mid_avg = torch.stack(mid_patch_dists, dim=0).mean(dim=0).cpu().numpy()
        mid_grid = np.zeros((gh, gw), dtype=np.float32)
        mid_grid[h_idx, w_idx] = mid_avg
        roi_box, roi_peak = _peak_box_on_grid(mid_grid, win_frac=0.20, pad_frac=0.07)
        mid_mean = float(mid_avg.mean())

        shallow_mean = float(np.mean(layer_mean[:3]))
        collapse_ratio = shallow_mean / (merger_mean + 1e-5)

        return ViTProbeResult(
            layer_mean_cos_dist=layer_mean,
            layer_top5_cos_dist=layer_top5,
            layer_centered_cos_dist=layer_cen,
            layer_anisotropy=layer_aniso,
            shallow_mean_dist=shallow_mean,
            early_top5_dist=float(np.mean(layer_top5[1:7])),
            early_conc_ratio=early_conc,
            mid_top5_dist=float(np.mean(layer_top5[8:16])),
            deep_merger_mean_dist=merger_mean,
            deep_merger_top5_dist=merger_top5,
            deep_merger_centered_dist=merger_cen,
            invariance_collapse_ratio=float(collapse_ratio),
            vit_roi_box_frac=roi_box,
            vit_roi_peak_score=roi_peak,
            vit_concentration_ratio=float(roi_peak / (mid_mean + 1e-5)),
            early_roi_box_frac=early_box,
            early_roi_peak_score=early_peak,
        )


def calibrate_vit_null_thresholds(
    prober: Qwen3VLViTProber,
    single_images: Iterable[Image.Image],
    quantile: float = 0.96,
) -> ViTNullThresholds:
    """Zero-leakage ViT null threshold calibration using benign JPEG q=88 + 1-2px micro-shift on single images."""
    mid_concs: list[float] = []
    early_concs: list[float] = []
    early_top5s: list[float] = []
    deep_top5s: list[float] = []

    for idx, im in enumerate(single_images):
        w, h = im.size
        if w < 48 or h < 48:
            continue
        dx = 2 if (idx % 2 == 0) else 1
        im_a = im.crop((0, 0, w - dx, h - 1))
        im_b_shift = im.crop((dx, 1, w, h))
        buf = io.BytesIO()
        im_b_shift.save(buf, format="JPEG", quality=88)
        buf.seek(0)
        with Image.open(buf) as jb:
            im_b = jb.convert("RGB")
        res = prober.probe_pair(im_a, im_b)
        mid_concs.append(res.vit_concentration_ratio)
        early_concs.append(res.early_conc_ratio)
        early_top5s.append(res.early_top5_dist)
        deep_top5s.append(res.deep_merger_top5_dist)

    return ViTNullThresholds(
        tau_vit_roi_peak_floor=0.004,
        tau_vit_conc=max(3.0, float(np.quantile(mid_concs, 0.98)) * 1.10),
        # Early-ViT (B1-B6) concentration cleanly separates localized edits from uniform 2px jitter (AUC=0.893)
        tau_early_conc=max(3.6, float(np.quantile(early_concs, quantile)) * 1.05),
        # Conservative benign jitter ceiling for optional Gate-0 Identity Verification
        tau_early_top5_identity=float(np.quantile(early_top5s, 0.85)),
        tau_deep_semantic_high=min(0.95, max(0.32, float(np.quantile(deep_top5s, 0.98)) * 1.10)),
    )
