"""White-box InternVL3.5-2B-HF (InternViT-300M) 25-stage prober & inference adapter.

Matches the exact ViTProbeResult interface of vit_probing.Qwen3VLViTProber so
DeltaGate_v2 can be evaluated across distinct VLM vision encoders cleanly.
"""
from __future__ import annotations

import torch
import numpy as np
from PIL import Image

import run_benchmark
import vit_probing


class InternVL35ViTProber:
    """Zero-modification forward-hook probe over all 24 InternVLVisionLayers + PixelShuffle/MLP Projector."""

    def __init__(self, model, processor) -> None:
        self.model = model
        self.vision_tower = model.model.vision_tower
        self.image_processor = processor.image_processor
        self.device = next(self.vision_tower.parameters()).device
        self.dtype = next(self.vision_tower.parameters()).dtype

    @torch.inference_mode()
    def probe_pair(self, img_a: Image.Image, img_b: Image.Image) -> vit_probing.ViTProbeResult:
        if img_b.size != img_a.size:
            img_b_aligned = img_b.resize(img_a.size, Image.Resampling.BICUBIC)
        else:
            img_b_aligned = img_b

        proc = self.image_processor(images=[img_a, img_b_aligned], crop_to_patches=False, return_tensors="pt")
        pixel_values = proc["pixel_values"].to(device=self.device, dtype=self.dtype)

        layer_mean: list[float] = []
        layer_top5: list[float] = []
        layer_cen: list[float] = []
        layer_aniso: list[float] = []
        early_patch_dists: list[torch.Tensor] = []
        mid_patch_dists: list[torch.Tensor] = []

        def make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                # Drop CLS token at position 0 -> tokens 1..1024 form exact 32x32 row-major grid
                ha = h[0, 1:, :]
                hb = h[1, 1:, :]
                d_raw, m_raw, t5_raw, m_cen, aniso = vit_probing.Qwen3VLViTProber._compute_stage_stats(ha, hb)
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
            lyr.register_forward_hook(make_hook(idx))
            for idx, lyr in enumerate(self.vision_tower.encoder.layer)
        ]
        try:
            vis_out = self.model.model.get_image_features(pixel_values=pixel_values)
        finally:
            for hd in handles:
                hd.remove()

        proj = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out[0]
        _, proj_mean, proj_top5, proj_cen, proj_aniso = vit_probing.Qwen3VLViTProber._compute_stage_stats(
            proj[0], proj[1]
        )
        layer_mean.append(proj_mean)
        layer_top5.append(proj_top5)
        layer_cen.append(proj_cen)
        layer_aniso.append(proj_aniso)

        early_avg = torch.stack(early_patch_dists, dim=0).mean(dim=0).cpu().numpy()
        side = int(round(early_avg.shape[0] ** 0.5))
        early_grid = early_avg.reshape(side, side)
        early_box, early_peak = vit_probing._adaptive_bbox_on_grid(early_grid)
        early_conc = float(
            np.mean(
                np.asarray(layer_top5[1:7], dtype=np.float64)
                / np.maximum(np.asarray(layer_mean[1:7], dtype=np.float64), 1e-6)
            )
        )

        mid_avg = torch.stack(mid_patch_dists, dim=0).mean(dim=0).cpu().numpy()
        mid_grid = mid_avg.reshape(side, side)
        roi_box, roi_peak = vit_probing._peak_box_on_grid(mid_grid, win_frac=0.20, pad_frac=0.07)
        mid_mean = float(mid_avg.mean())
        shallow_mean = float(np.mean(layer_mean[:3]))

        return vit_probing.ViTProbeResult(
            layer_mean_cos_dist=layer_mean,
            layer_top5_cos_dist=layer_top5,
            layer_centered_cos_dist=layer_cen,
            layer_anisotropy=layer_aniso,
            shallow_mean_dist=shallow_mean,
            early_top5_dist=float(np.mean(layer_top5[1:7])),
            early_conc_ratio=early_conc,
            mid_top5_dist=float(np.mean(layer_top5[8:16])),
            deep_merger_mean_dist=proj_mean,
            deep_merger_top5_dist=proj_top5,
            deep_merger_centered_dist=proj_cen,
            invariance_collapse_ratio=float(shallow_mean / (proj_mean + 1e-5)),
            vit_roi_box_frac=roi_box,
            vit_roi_peak_score=roi_peak,
            vit_concentration_ratio=float(roi_peak / (mid_mean + 1e-5)),
            early_roi_box_frac=early_box,
            early_roi_peak_score=early_peak,
        )


@torch.inference_mode()
def run_single_internvl_choice(
    model,
    processor,
    messages: list[dict],
    choice_token_ids: dict[str, int],
) -> tuple[str, str, dict[str, float]]:
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"images_kwargs": {"crop_to_patches": False}},
    )
    inputs = {
        k: v.to(model.device, dtype=model.dtype) if (k == "pixel_values") else v.to(model.device)
        for k, v in inputs.items()
    }
    out = model.generate(
        **inputs,
        max_new_tokens=4,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
    )
    gen_ids = out.sequences[:, inputs["input_ids"].shape[1] :]
    raw_ans = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    pred = run_benchmark.parse_choice(raw_ans)

    first_logits = out.scores[0][0].float()
    abcd_logits = torch.tensor([first_logits[choice_token_ids[k]].item() for k in ("A", "B", "C", "D")])
    abcd_probs = torch.softmax(abcd_logits, dim=0).tolist()
    prob_map = {k: round(float(p), 5) for k, p in zip(("A", "B", "C", "D"), abcd_probs)}
    return pred, raw_ans, prob_map
