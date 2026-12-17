"""Deterministic low-level differential signals, pixel-diff ROI baseline, and zero-leakage null calibration."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


@dataclass
class LowLevelSignals:
    mean_abs_pixel_diff: float  # [0, 255] scale
    peak_window_pixel_diff: float  # [0, 255] scale (smoothed local window max)
    delta_rgb: tuple[float, float, float]  # B - A channel mean shifts in [-255, 255]
    chroma_shift_mag: float  # L2 norm of mean RGB shift after luminance removal
    delta_luma_mean: float  # B - A mean luminance shift in [-255, 255]
    delta_luma_std: float  # B - A contrast (std of luma) shift
    hf_log2_ratio: float  # log2(HF_energy_B / HF_energy_A): >0 sharper/noisier, <0 smoother/blurrier
    noise_residual_diff: float  # B - A high-freq micro-noise residual [0, 255] scale
    pixel_roi_box_frac: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]
    detail_patch_box_frac: tuple[float, float, float, float]  # highest-texture region for 1:1 crop


@dataclass
class NullThresholds:
    tau_pixel_peak: float
    tau_chroma: float
    tau_luma: float
    tau_hf_abs_log2: float
    tau_noise_abs: float


def _to_matched_float_arrays(
    img_a: Image.Image,
    img_b: Image.Image,
    max_side: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize A and B to a common analysis grid (preserving aspect of A) as float32 [0, 255]."""
    w, h = img_a.size
    scale = min(1.0, max_side / max(w, h))
    tw = max(32, int(round(w * scale)))
    th = max(32, int(round(h * scale)))
    ra = img_a.resize((tw, th), Image.Resampling.BILINEAR)
    rb = img_b.resize((tw, th), Image.Resampling.BILINEAR)
    return np.asarray(ra, dtype=np.float32), np.asarray(rb, dtype=np.float32)


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _laplacian_abs(gray: np.ndarray) -> np.ndarray:
    # 4-neighbor discrete Laplacian on interior pixels
    c = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * c
    )
    return np.abs(lap)


def _peak_box_from_map(
    score_map: np.ndarray,
    win_frac: float = 0.30,
    pad_frac: float = 0.06,
) -> tuple[tuple[float, float, float, float], float]:
    """Find dense high-activation window on a 2D map and return padded normalized box + peak window mean."""
    h, w = score_map.shape
    wh = max(4, int(round(h * win_frac)))
    ww = max(4, int(round(w * win_frac)))
    smoothed = uniform_filter(score_map.astype(np.float32), size=(wh, ww), mode="nearest")
    idx = int(np.argmax(smoothed))
    cy, cx = divmod(idx, w)
    peak_val = float(smoothed[cy, cx])

    half_w = (win_frac * 0.5) + pad_frac
    half_h = (win_frac * 0.5) + pad_frac
    cx_f = (cx + 0.5) / w
    cy_f = (cy + 0.5) / h
    x0 = max(0.0, cx_f - half_w)
    y0 = max(0.0, cy_f - half_h)
    x1 = min(1.0, cx_f + half_w)
    y1 = min(1.0, cy_f + half_h)
    # Keep minimum 0.32 span so cropped context remains recognizable
    if x1 - x0 < 0.32:
        mid = 0.5 * (x0 + x1)
        x0, x1 = max(0.0, mid - 0.16), min(1.0, mid + 0.16)
    if y1 - y0 < 0.32:
        mid = 0.5 * (y0 + y1)
        y0, y1 = max(0.0, mid - 0.16), min(1.0, mid + 0.16)
    return (float(x0), float(y0), float(x1), float(y1)), peak_val


def extract_low_level_signals(img_a: Image.Image, img_b: Image.Image) -> LowLevelSignals:
    arr_a, arr_b = _to_matched_float_arrays(img_a, img_b, max_side=512)
    diff_rgb = np.abs(arr_b - arr_a).mean(axis=-1)  # (H, W)
    mean_abs = float(diff_rgb.mean())
    roi_box, peak_win = _peak_box_from_map(diff_rgb, win_frac=0.26, pad_frac=0.06)

    mean_a = arr_a.mean(axis=(0, 1))
    mean_b = arr_b.mean(axis=(0, 1))
    d_rgb = mean_b - mean_a

    ya = _luma(arr_a)
    yb = _luma(arr_b)
    d_luma = float(yb.mean() - ya.mean())
    d_std = float(yb.std() - ya.std())

    # Chromatic shift orthogonal to uniform luminance offset
    chroma_vec = d_rgb - d_luma
    chroma_mag = float(np.linalg.norm(chroma_vec))

    # High-frequency energy (Laplacian + 3x3 box-blur residual)
    lap_a = _laplacian_abs(ya)
    lap_b = _laplacian_abs(yb)
    hf_a = float(lap_a.mean()) + 0.25
    hf_b = float(lap_b.mean()) + 0.25
    hf_log2 = float(np.log2(hf_b / hf_a))

    res_a = np.abs(ya - uniform_filter(ya, size=3, mode="nearest"))
    res_b = np.abs(yb - uniform_filter(yb, size=3, mode="nearest"))
    noise_diff = float(res_b.mean() - res_a.mean())

    # Pick a high-structure region (from max(lap_a, lap_b)) for 1:1 native detail inspection
    tex_map = np.maximum(lap_a, lap_b)
    detail_box, _ = _peak_box_from_map(tex_map, win_frac=0.22, pad_frac=0.03)

    return LowLevelSignals(
        mean_abs_pixel_diff=mean_abs,
        peak_window_pixel_diff=peak_win,
        delta_rgb=(float(d_rgb[0]), float(d_rgb[1]), float(d_rgb[2])),
        chroma_shift_mag=chroma_mag,
        delta_luma_mean=d_luma,
        delta_luma_std=d_std,
        hf_log2_ratio=hf_log2,
        noise_residual_diff=noise_diff,
        pixel_roi_box_frac=roi_box,
        detail_patch_box_frac=detail_box,
    )


def crop_fractional_pair(
    img_a: Image.Image,
    img_b: Image.Image,
    box_frac: tuple[float, float, float, float],
    max_crop_side: int = 512,
) -> tuple[Image.Image, Image.Image]:
    """Crop matching normalized ROI from native-resolution Image A and Image B."""
    x0, y0, x1, y1 = box_frac
    wa, ha = img_a.size
    wb, hb = img_b.size
    ca = img_a.crop((int(x0 * wa), int(y0 * ha), max(int(x0 * wa) + 16, int(x1 * wa)), max(int(y0 * ha) + 16, int(y1 * ha))))
    cb = img_b.crop((int(x0 * wb), int(y0 * hb), max(int(x0 * wb) + 16, int(x1 * wb)), max(int(y0 * hb) + 16, int(y1 * hb))))
    if max(ca.size) > max_crop_side:
        scale = max_crop_side / max(ca.size)
        new_sz = (max(32, int(round(ca.size[0] * scale))), max(32, int(round(ca.size[1] * scale))))
        ca = ca.resize(new_sz, Image.Resampling.BICUBIC)
        cb = cb.resize(new_sz, Image.Resampling.BICUBIC)
    elif cb.size != ca.size:
        cb = cb.resize(ca.size, Image.Resampling.BICUBIC)
    return ca, cb


def crop_native_1to1_pair(
    img_a: Image.Image,
    img_b: Image.Image,
    box_frac: tuple[float, float, float, float],
    patch_px: int = 256,
) -> tuple[Image.Image, Image.Image]:
    """Extract an un-resized 1:1 native-pixel patch (up to patch_px x patch_px) so ViT downsampling cannot smooth out grain/texture."""
    if img_b.size != img_a.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.BICUBIC)
    w, h = img_a.size
    cx = int(round(0.5 * (box_frac[0] + box_frac[2]) * w))
    cy = int(round(0.5 * (box_frac[1] + box_frac[3]) * h))
    pw = min(w, patch_px)
    ph = min(h, patch_px)
    x0 = max(0, min(w - pw, cx - pw // 2))
    y0 = max(0, min(h - ph, cy - ph // 2))
    return img_a.crop((x0, y0, x0 + pw, y0 + ph)), img_b.crop((x0, y0, x0 + pw, y0 + ph))


def make_visual_diff_card(
    img_a: Image.Image,
    img_b: Image.Image,
    panel_size: int = 256,
) -> Image.Image:
    """Purely visual pre-invariance amplifier (zero text numbers):
    Left panel: 5x-amplified signed RGB difference (128 + 5*(B-A); neutral gray = unchanged).
    Right panel: 12x-amplified signed high-frequency Laplacian delta (bright = sharper/noisier in B, dark = smoother in B).
    """
    arr_a, arr_b = _to_matched_float_arrays(img_a, img_b, max_side=panel_size)
    # 1. Amplified signed RGB residual (centered at mid-gray 128)
    rgb_delta = np.clip(128.0 + 5.0 * (arr_b - arr_a), 0.0, 255.0).astype(np.uint8)
    left_im = Image.fromarray(rgb_delta, mode="RGB").resize((panel_size, panel_size), Image.Resampling.BILINEAR)

    # 2. Amplified signed high-frequency Laplacian magnitude difference
    lap_a = _laplacian_abs(_luma(arr_a))
    lap_b = _laplacian_abs(_luma(arr_b))
    hf_delta = np.clip(128.0 + 10.0 * (lap_b - lap_a), 0.0, 255.0).astype(np.uint8)
    hf_rgb = np.stack([hf_delta, hf_delta, hf_delta], axis=-1)
    right_im = Image.fromarray(hf_rgb, mode="RGB").resize((panel_size, panel_size), Image.Resampling.BILINEAR)

    # Stitch side-by-side with a crisp 4px black divider
    card = Image.new("RGB", (panel_size * 2 + 4, panel_size), color=(0, 0, 0))
    card.paste(left_im, (0, 0))
    card.paste(right_im, (panel_size + 4, 0))
    return card


def calibrate_null_thresholds(
    single_images: Iterable[Image.Image],
    quantile: float = 0.99,
) -> NullThresholds:
    """Zero-leakage calibration using ONLY single images subjected to benign JPEG q=88 + 1px subpixel micro-jitter."""
    peaks, chromas, lumas, hfs, noises = [], [], [], [], []
    for idx, im in enumerate(single_images):
        w, h = im.size
        if w < 32 or h < 32:
            continue
        dx = 1 if (idx % 2 == 0) else 0
        im_ref = im.crop((0, 0, w - dx, h - dx)) if dx > 0 else im
        im_pert = im.crop((dx, dx, w, h)) if dx > 0 else im
        buf = io.BytesIO()
        im_pert.save(buf, format="JPEG", quality=88)
        buf.seek(0)
        with Image.open(buf) as jb:
            im_null = jb.convert("RGB")
        sig = extract_low_level_signals(im_ref, im_null)
        peaks.append(sig.peak_window_pixel_diff)
        chromas.append(sig.chroma_shift_mag)
        lumas.append(abs(sig.delta_luma_mean))
        hfs.append(abs(sig.hf_log2_ratio))
        noises.append(abs(sig.noise_residual_diff))

    # Add conservative safety margin (1.25x of 99th percentile of benign subpixel + JPEG compression noise)
    return NullThresholds(
        tau_pixel_peak=max(5.0, float(np.quantile(peaks, quantile)) * 1.25),
        tau_chroma=max(2.5, float(np.quantile(chromas, quantile)) * 1.25),
        tau_luma=max(3.5, float(np.quantile(lumas, quantile)) * 1.25),
        tau_hf_abs_log2=max(0.15, float(np.quantile(hfs, quantile)) * 1.25),
        tau_noise_abs=max(0.55, float(np.quantile(noises, quantile)) * 1.25),
    )


def format_low_level_diagnostic(sig: LowLevelSignals, tau: NullThresholds) -> str | None:
    """Return concise factual pre-merger measurement string ONLY if >=1 physical channel exceeds calibrated null threshold."""
    notes: list[str] = []
    if abs(sig.delta_luma_mean) > tau.tau_luma:
        direction = "brighter" if sig.delta_luma_mean > 0 else "darker"
        notes.append(
            f"overall luminance shifts {direction} in image B (delta_Y = {sig.delta_luma_mean:+.1f}/255, contrast delta_std = {sig.delta_luma_std:+.1f})"
        )
    if sig.chroma_shift_mag > tau.tau_chroma:
        dr, dg, db = sig.delta_rgb
        notes.append(
            f"chromatic RGB balance shifts in image B (delta_R = {dr:+.1f}, delta_G = {dg:+.1f}, delta_B = {db:+.1f} on 0-255 scale)"
        )
    if abs(sig.hf_log2_ratio) > tau.tau_hf_abs_log2 or abs(sig.noise_residual_diff) > tau.tau_noise_abs:
        if sig.hf_log2_ratio > 0:
            notes.append(
                f"high-frequency detail/noise energy is higher in image B (log2_HF_ratio = {sig.hf_log2_ratio:+.2f}, fine-grain residual delta = {sig.noise_residual_diff:+.2f})"
            )
        else:
            notes.append(
                f"high-frequency detail/texture energy is lower/smoother in image B (log2_HF_ratio = {sig.hf_log2_ratio:+.2f}, fine-grain residual delta = {sig.noise_residual_diff:+.2f})"
            )
    if not notes:
        return None
    return "Pre-compression low-level sensor note: " + "; ".join(notes) + "."
