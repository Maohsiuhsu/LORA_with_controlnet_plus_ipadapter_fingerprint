#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer_fingerprint_style_transfer_ablation.py

Purpose
-------
Inference script for 112x112 small-area fingerprint patch style transfer using:
  1) LoRA for global SD fingerprint/device-domain adaptation.
  2) PromptLearner for single-device prompt/style conditioning.
  3) Optional ControlNet-Canny for ridge/structure preservation.
  4) Optional IP-Adapter for style-image conditioning with optional soft masks.
  5) Ablation presets for controlled module-by-module comparison.

Recommended default for your current setup
------------------------------------------
Input patch is 112x112. Run generation at 224 and save final downsampled 112.
This matches the LoRA/PromptLearner training resolution better while keeping the
final output at your patch size.

Example
-------
python infer_fingerprint_style_transfer_112_fixed.py \
  --finger_type palm \
  --device_code Q \
  --sensor_phrase "optical palm capture" \
  --style_image /path/to/style_device_Q_112.png \
  --control_image /path/to/input_112.png \
  --output_dir /path/to/out \
  --lora_path /path/to/lora/checkpoint-8000 \
  --pl_ckpt /path/to/promptlearner/final_prompt_learner.pt \
  --enable_lora --enable_prompt_learner --enable_controlnet --enable_ip_adapter --enable_mask \
  --resolution 224 --output_size 112 \
  --strength 0.55 \
  --guidance_scale 4.0 \
  --controlnet_conditioning_scale 0.85 \
  --shape_ip_scale 0.60 \
  --style_ip_scale 0.75 \
  --mask_mode edge_soft \
  --tone_match mean_std \
  --tone_match_strength 0.45 \
  --save_debug

Ablation example
----------------
Use --ablation_preset to avoid accidentally changing several module flags at once:

  --ablation_preset base_img2img
  --ablation_preset lora
  --ablation_preset lora_pl
  --ablation_preset lora_pl_controlnet
  --ablation_preset lora_pl_controlnet_ip
  --ablation_preset full
  --ablation_preset full_ridge_align
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionImg2ImgPipeline,
)
from transformers import CLIPVisionModelWithProjection

try:
    from diffusers.image_processor import IPAdapterMaskProcessor
except Exception:
    IPAdapterMaskProcessor = None

# Import PromptLearner from either a direct script checkout or this package.
try:
    from prompt_learner import PromptLearner
except ModuleNotFoundError as e:
    this_file = Path(__file__).resolve()
    candidates = [this_file.parent, this_file.parent.parent]
    loaded = False
    for root in candidates:
        root_s = str(root)
        if root_s not in sys.path:
            sys.path.insert(0, root_s)
        try:
            from promptlearner.prompt_learner import PromptLearner
            loaded = True
            break
        except ModuleNotFoundError:
            try:
                from prompt_learner import PromptLearner
                loaded = True
                break
            except ModuleNotFoundError:
                pass
    if not loaded:
        PromptLearner = None
        print(
            "[Warn] Cannot import PromptLearner. Generation with --enable_prompt_learner will fail."
        )


torch.backends.cuda.matmul.allow_tf32 = True

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

DEVICE_TO_TYPE = {
    "A": "roll", "B": "roll", "C": "roll", "E": "roll", "F": "roll", "G": "roll", "U": "roll", "V": "roll",
    "J": "palm", "N": "palm", "Q": "palm",
    "K": "plain", "L": "plain", "M": "plain", "P": "plain",
    "R": "slap", "S": "slap",
}

DEVICE_TO_SENSOR_PHRASE = {
    "A": "touch-free roll capture",
    "B": "touch-free roll capture",
    "C": "optical roll capture",
    "E": "solid-state roll capture",
    "F": "touch-free roll capture",
    "G": "solid-state roll capture",
    "U": "optical roll capture",
    "V": "optical roll capture",
    "J": "optical palm capture",
    "N": "unknown sensor palm capture",
    "Q": "optical palm capture",
    "K": "touch-free plain capture",
    "L": "optical plain capture",
    "M": "solid-state plain capture",
    "P": "optical plain capture",
    "R": "optical slap capture",
    "S": "optical slap capture",
}

TYPE_PROMPTS = {
    "roll": {
        "prefix": "roll fingerprint patch",
        "suffix": "grayscale roll fingerprint patch, friction ridge texture, local ridge flow, biometric ridge detail",
    },
    "plain": {
        "prefix": "plain fingerprint patch",
        "suffix": "grayscale plain fingerprint patch, friction ridge texture, local ridge flow, biometric ridge detail",
    },
    "palm": {
        "prefix": "palm fingerprint patch",
        "suffix": "grayscale palm fingerprint patch, friction ridge texture, local ridge flow, biometric ridge detail",
    },
    "slap": {
        "prefix": "slap fingerprint patch",
        "suffix": "grayscale slap fingerprint patch, friction ridge texture, local ridge flow, biometric ridge detail",
    },
}

DEFAULT_NEGATIVE_PROMPT = (
    "color, RGB, skin, hand, photo, realistic finger, full finger, full palm, text, watermark, logo, "
    "blur, low contrast, over-smoothed ridges, broken ridges, melted ridges, checkerboard, jpeg artifacts, "
    "extra objects, background pattern, cropped border, frame"
)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("112x112 fingerprint style-transfer inference with LoRA + PromptLearner")

    # Basic / input.
    parser.add_argument("--finger_type", type=str, default=None, choices=["roll", "plain", "palm", "slap"])
    parser.add_argument("--device_code", type=str, default=None, help="Device code such as Q, A, M. Used to build device-aware prompt.")
    parser.add_argument("--sensor_phrase", type=str, default=None, help='Example: "optical palm capture".')
    parser.add_argument("--style_image", type=str, default=None, help="Style/device reference patch image.")
    parser.add_argument("--control_image", type=str, default=None, help="Input patch whose ridge structure should be preserved.")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default="exp")
    parser.add_argument(
        "--ablation_preset",
        type=str,
        default="none",
        choices=[
            "none",
            "base_img2img",
            "lora",
            "lora_pl",
            "lora_pl_controlnet",
            "lora_pl_controlnet_ip",
            "full",
            "full_ridge_align",
        ],
        help=(
            "Controlled ablation preset. Presets overwrite enable_* switches so each row changes "
            "only the intended module set. Use none for manual flags."
        ),
    )

    # Model.
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--torch_dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--pl_ckpt", type=str, default=None)

    # Prompt. If --caption is provided and contains "||", the left side is prefix and right side is suffix.
    parser.add_argument("--caption", type=str, default=None, help='Full caption. Supports "prefix || suffix".')
    parser.add_argument("--caption_split_token", type=str, default="||")
    parser.add_argument("--fixed_prompt", type=str, default=None, help="Overrides all generated prompt text for non-PromptLearner mode.")
    parser.add_argument("--prompt_variant", type=str, default="device_style", choices=["device_style", "lora_like", "weak_device", "type_default", "short"])
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)

    # PromptLearner.
    parser.add_argument("--pl_prefix", type=str, default=None, help="Override PromptLearner customize_prefix.")
    parser.add_argument("--pl_suffix", type=str, default=None, help="Override PromptLearner customize_suffix.")
    parser.add_argument("--cls_pos", type=str, default="end", choices=["end", "middle", "front"])
    parser.add_argument("--pl_prompt_index", type=int, default=0)
    parser.add_argument("--pl_scale", type=float, default=1.0, help="Linear blend between fixed-prompt embeds and PromptLearner embeds. 1.0 = pure PL.")
    parser.add_argument("--pl_sample_mode", type=str, default="mean", choices=["mean", "gaussian", "epsilon"])
    parser.add_argument("--reparam_seed", type=int, default=None)
    parser.add_argument("--fit_jitter_samples", type=int, default=8)
    parser.add_argument("--fit_jitter_std", type=float, default=0.01)
    parser.add_argument("--use_saved_prompt_distribution", action="store_true", help="Use means/stds saved in checkpoint instead of recomputing from ctx and current prompt.")

    # Generation. For 112x112 input, 224 generation + 112 output is the recommended default.
    parser.add_argument("--resolution", type=int, default=224, help="Generation resolution. Must be divisible by 8. Use 224 by default.")
    parser.add_argument("--output_size", type=int, default=112, help="Final saved size. Set 0 to keep generation resolution.")
    parser.add_argument("--n_images", type=int, default=1)
    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--strength", type=float, default=0.55, help="Img2img denoise. 0.45-0.65 is safer for ridge preservation.")
    parser.add_argument("--controlnet_conditioning_scale", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=1234)

    # IP-Adapter.
    parser.add_argument("--shape_ip_scale", type=float, default=0.60, help="Scale for composition/shape IP-Adapter branch.")
    parser.add_argument("--style_ip_scale", type=float, default=0.75, help="Scale for style IP-Adapter branch.")
    parser.add_argument(
        "--ip_no_mask_branch",
        type=str,
        default="pure_style",
        choices=["pure_style", "style_white"],
        help=(
            "No-mask IP-Adapter style branch. pure_style is the formal baseline. "
            "style_white uses the same style+white-background pair shape as masked runs, but without masks."
        ),
    )
    parser.add_argument(
        "--masked_style_branch",
        type=str,
        default="style_white",
        choices=["style_white", "pure_style"],
        help="Masked IP-Adapter branch. style_white is recommended for formal masked ablation.",
    )
    parser.add_argument(
        "--force_ip_branch_pair",
        action="store_true",
        help=(
            "Use [style, white_background] branch for both masked and unmasked IP-Adapter runs. "
            "This makes mask ablation cleaner because branch shape is held constant."
        ),
    )
    parser.add_argument("--use_white_background_branch", action="store_true", help="Deprecated alias for unmasked style_white diagnostic.")

    # Feature switches.
    parser.add_argument("--enable_lora", action="store_true")
    parser.add_argument("--enable_prompt_learner", action="store_true")
    parser.add_argument("--enable_controlnet", action="store_true")
    parser.add_argument("--enable_ip_adapter", action="store_true")
    parser.add_argument("--enable_mask", action="store_true")
    parser.add_argument("--enable_ridge_align", action="store_true")

    # Mask.
    parser.add_argument("--mask_source", type=str, default="control", choices=["control", "style"])
    parser.add_argument(
        "--mask_mode",
        type=str,
        default="edge_soft",
        choices=[
            "none",
            "contour",
            "edge",
            "variance",
            "edge_soft",
            "variance_soft",
            "circle_soft",
            "union_soft",
            "circle_union_soft",
            "multi_circle_soft",
            "multi_circle_union_soft",
            "multi_circle_edge_soft",
        ],
    )
    parser.add_argument("--circle_radius_ratio", type=float, default=0.45)
    parser.add_argument("--circle_softness_ratio", type=float, default=0.10)
    parser.add_argument("--multi_circle_point_source", type=str, default="edge", choices=["edge", "variance", "union"])
    parser.add_argument("--multi_circle_n_points", type=int, default=30)
    parser.add_argument("--multi_circle_radius", type=float, default=4.0)
    parser.add_argument("--multi_circle_softness", type=float, default=2.0)
    parser.add_argument("--multi_circle_min_dist", type=float, default=5.0)
    parser.add_argument("--multi_circle_edge_weight", type=float, default=0.65)
    parser.add_argument("--multi_circle_blob_weight", type=float, default=0.35)

    # Tone postprocess.
    parser.add_argument("--init_tone_match", action="store_true", help="Tone-match init image to style before img2img.")
    parser.add_argument("--init_tone_match_strength", type=float, default=0.35)
    parser.add_argument("--tone_match", type=str, default="none", choices=["none", "mean_std", "histogram"])
    parser.add_argument("--tone_match_strength", type=float, default=0.45)
    parser.add_argument("--black_floor", type=int, default=0)
    parser.add_argument("--black_floor_strength", type=float, default=0.35)

    # Output.
    parser.add_argument("--save_debug", action="store_true")
    parser.add_argument("--save_raw_output", action="store_true")
    parser.add_argument("--save_grid", action="store_true")

    args = parser.parse_args()
    apply_ablation_preset(args)
    validate_args(args)
    return args


def apply_ablation_preset(args: argparse.Namespace) -> None:
    """Apply controlled module presets before validation.

    The preset intentionally overwrites manual enable_* switches. This prevents
    accidental mixed settings when running a formal ablation table. Use
    --ablation_preset none for fully manual control.
    """
    preset = str(getattr(args, "ablation_preset", "none") or "none")
    if preset == "none":
        return

    # Reset all optional modules, then enable a monotonically increasing stack.
    args.enable_lora = False
    args.enable_prompt_learner = False
    args.enable_controlnet = False
    args.enable_ip_adapter = False
    args.enable_mask = False
    args.enable_ridge_align = False

    if preset in {"lora", "lora_pl", "lora_pl_controlnet", "lora_pl_controlnet_ip", "full", "full_ridge_align"}:
        args.enable_lora = True
    if preset in {"lora_pl", "lora_pl_controlnet", "lora_pl_controlnet_ip", "full", "full_ridge_align"}:
        args.enable_prompt_learner = True
    if preset in {"lora_pl_controlnet", "lora_pl_controlnet_ip", "full", "full_ridge_align"}:
        args.enable_controlnet = True
    if preset in {"lora_pl_controlnet_ip", "full", "full_ridge_align"}:
        args.enable_ip_adapter = True
    if preset in {"full", "full_ridge_align"}:
        args.enable_mask = True
    if preset == "full_ridge_align":
        args.enable_ridge_align = True

    # For a strict mask/no-mask comparison, keep IP branch shape constant if requested.
    if args.force_ip_branch_pair:
        args.ip_no_mask_branch = "style_white"
        args.masked_style_branch = "style_white"


def validate_args(args: argparse.Namespace) -> None:
    if args.device_code:
        args.device_code = str(args.device_code).strip().upper().replace("DEVICE_", "")
        if len(args.device_code) != 1:
            raise ValueError(f"--device_code should be one letter, got: {args.device_code}")
    if args.finger_type is None:
        if args.device_code and args.device_code in DEVICE_TO_TYPE:
            args.finger_type = DEVICE_TO_TYPE[args.device_code]
        else:
            raise ValueError("Provide --finger_type or a known --device_code.")
    if args.sensor_phrase is None and args.device_code:
        args.sensor_phrase = DEVICE_TO_SENSOR_PHRASE.get(args.device_code)
    if args.sensor_phrase is None:
        args.sensor_phrase = f"{args.finger_type} capture"

    if args.enable_lora and not args.lora_path:
        raise ValueError("--enable_lora is set but --lora_path is missing.")
    if args.enable_prompt_learner and PromptLearner is None:
        raise RuntimeError("--enable_prompt_learner is set but PromptLearner could not be imported.")
    if args.enable_prompt_learner and not args.pl_ckpt:
        raise ValueError("--enable_prompt_learner is set but --pl_ckpt is missing.")
    if args.enable_ip_adapter and IPAdapterMaskProcessor is None:
        raise RuntimeError("IPAdapterMaskProcessor is not available in this diffusers install.")
    if args.enable_mask and not args.enable_ip_adapter:
        raise ValueError("--enable_mask only has effect with --enable_ip_adapter.")
    if args.force_ip_branch_pair and args.enable_ip_adapter:
        args.ip_no_mask_branch = "style_white"
        args.masked_style_branch = "style_white"
    if not args.style_image:
        raise ValueError("--style_image is required.")
    if not args.control_image:
        raise ValueError("--control_image is required.")
    if not args.output_dir:
        raise ValueError("--output_dir is required.")
    if args.style_image and not Path(args.style_image).is_file():
        raise FileNotFoundError(f"style_image not found: {args.style_image}")
    if args.control_image and not Path(args.control_image).is_file():
        raise FileNotFoundError(f"control_image not found: {args.control_image}")
    if args.resolution <= 0 or args.resolution % 8 != 0:
        raise ValueError("--resolution must be > 0 and divisible by 8.")
    if args.output_size < 0:
        raise ValueError("--output_size must be >= 0.")
    if args.n_images <= 0 or args.bsz <= 0:
        raise ValueError("--n_images and --bsz must be > 0.")
    if not 0.0 <= args.strength <= 1.0:
        raise ValueError("--strength must be in [0, 1].")
    for name in ["tone_match_strength", "init_tone_match_strength", "black_floor_strength", "pl_scale"]:
        v = float(getattr(args, name))
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"--{name} must be in [0, 1].")
    if not 0 <= args.black_floor <= 255:
        raise ValueError("--black_floor must be in [0, 255].")

# -----------------------------------------------------------------------------
# General image utilities
# -----------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def get_torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_and_pad_to_square(pil_img: Image.Image, size: int, fill: int = 255) -> Tuple[Image.Image, float]:
    w, h = pil_img.size
    scale = float(size) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), color=(fill, fill, fill))
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas, scale


def center_crop_or_pad_square(pil_img: Image.Image, size: int, fill: int = 255) -> Image.Image:
    w, h = pil_img.size
    if w > size or h > size:
        left = max(0, (w - size) // 2)
        top = max(0, (h - size) // 2)
        pil_img = pil_img.crop((left, top, min(left + size, w), min(top + size, h)))
        w, h = pil_img.size
    canvas = Image.new("RGB", (size, size), color=(fill, fill, fill))
    left = (size - w) // 2
    top = (size - h) // 2
    canvas.paste(pil_img, (left, top))
    return canvas


def resize_by_scale_centered(pil_img: Image.Image, scale: float, size: int, fill: int = 255) -> Image.Image:
    w, h = pil_img.size
    new_w = max(1, int(round(w * float(scale))))
    new_h = max(1, int(round(h * float(scale))))
    resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
    return center_crop_or_pad_square(resized, size=size, fill=fill)


def full_white_mask(size: int) -> Image.Image:
    return Image.fromarray(np.full((size, size), 255, dtype=np.uint8))


def gray_stats(pil_img: Image.Image) -> Dict[str, float]:
    arr = np.array(pil_img.convert("L"), dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "black_ratio_32": float(np.mean(arr < 32)),
        "black_ratio_48": float(np.mean(arr < 48)),
        "white_ratio_220": float(np.mean(arr > 220)),
    }


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# -----------------------------------------------------------------------------
# Tone matching
# -----------------------------------------------------------------------------

def match_mean_std_gray(src_img: Image.Image, ref_img: Image.Image, strength: float = 1.0) -> Image.Image:
    strength = float(np.clip(strength, 0.0, 1.0))
    src = np.array(src_img.convert("L"), dtype=np.float32)
    ref = np.array(ref_img.convert("L").resize(src_img.size, Image.LANCZOS), dtype=np.float32)
    src_mean, src_std = float(src.mean()), float(src.std())
    ref_mean, ref_std = float(ref.mean()), float(ref.std())
    if src_std < 1e-6:
        matched = src.copy()
    else:
        matched = (src - src_mean) / max(src_std, 1e-6) * max(ref_std, 1e-6) + ref_mean
    out = (1.0 - strength) * src + strength * matched
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def match_histogram_gray(src_img: Image.Image, ref_img: Image.Image, strength: float = 1.0) -> Image.Image:
    strength = float(np.clip(strength, 0.0, 1.0))
    src = np.array(src_img.convert("L"), dtype=np.uint8)
    ref = np.array(ref_img.convert("L").resize(src_img.size, Image.LANCZOS), dtype=np.uint8)

    src_values, src_idx, src_counts = np.unique(src.ravel(), return_inverse=True, return_counts=True)
    ref_values, ref_counts = np.unique(ref.ravel(), return_counts=True)
    src_quantiles = np.cumsum(src_counts).astype(np.float64)
    src_quantiles /= max(src_quantiles[-1], 1.0)
    ref_quantiles = np.cumsum(ref_counts).astype(np.float64)
    ref_quantiles /= max(ref_quantiles[-1], 1.0)
    interp_values = np.interp(src_quantiles, ref_quantiles, ref_values)
    matched = interp_values[src_idx].reshape(src.shape)
    out = (1.0 - strength) * src.astype(np.float32) + strength * matched.astype(np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def lift_dark_ridges_gray(gray_img: Image.Image, black_floor: int = 16, strength: float = 0.35) -> Image.Image:
    strength = float(np.clip(strength, 0.0, 1.0))
    arr = np.array(gray_img.convert("L"), dtype=np.float32)
    lifted = np.maximum(arr, float(black_floor))
    out = (1.0 - strength) * arr + strength * lifted
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def apply_tone_postprocess(gray_img: Image.Image, style_ref: Image.Image, args: argparse.Namespace) -> Image.Image:
    out = gray_img.convert("L")
    if args.tone_match == "mean_std":
        out = match_mean_std_gray(out, style_ref, strength=args.tone_match_strength)
    elif args.tone_match == "histogram":
        out = match_histogram_gray(out, style_ref, strength=args.tone_match_strength)
    if args.black_floor > 0:
        out = lift_dark_ridges_gray(out, black_floor=args.black_floor, strength=args.black_floor_strength)
    return out


# -----------------------------------------------------------------------------
# Masks
# -----------------------------------------------------------------------------

def mask_stats(mask: np.ndarray) -> Tuple[float, int]:
    white_ratio = float(np.mean(mask > 127))
    spread = int(mask.max()) - int(mask.min())
    return white_ratio, spread


def robust_binary_from_response(response: np.ndarray, default_thresh: int) -> np.ndarray:
    response = response.astype(np.uint8)
    _, hard = cv2.threshold(response, int(default_thresh), 255, cv2.THRESH_BINARY)
    white_ratio, _ = mask_stats(hard)
    if 0.02 <= white_ratio <= 0.98:
        return hard
    for p in [50, 55, 60, 65, 70, 75, 80, 85, 90]:
        thr = int(np.percentile(response, p))
        _, candidate = cv2.threshold(response, thr, 255, cv2.THRESH_BINARY)
        white_ratio, _ = mask_stats(candidate)
        if 0.05 <= white_ratio <= 0.95:
            return candidate
    thr = int(np.percentile(response, 75))
    _, candidate = cv2.threshold(response, thr, 255, cv2.THRESH_BINARY)
    if np.count_nonzero(candidate) == 0:
        h, w = response.shape
        candidate = np.zeros_like(response, dtype=np.uint8)
        candidate[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 255
    return candidate


def robust_soft_mask(response: np.ndarray) -> np.ndarray:
    response = response.astype(np.float32)
    lo = float(np.percentile(response, 5))
    hi = float(np.percentile(response, 95))
    if hi - lo < 1e-5:
        return np.full_like(response, 255, dtype=np.uint8)
    norm = np.clip((response - lo) / (hi - lo), 0.0, 1.0)
    norm = cv2.GaussianBlur(norm, (5, 5), 0)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def extract_largest_contour_mask(pil_img: Image.Image) -> Image.Image:
    img_gray = np.array(pil_img.convert("L"), dtype=np.uint8)
    blurred = cv2.GaussianBlur(img_gray, (7, 7), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=4,
    )
    adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(adaptive, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return Image.fromarray(robust_binary_from_response(255 - blurred, 160))
    largest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(img_gray)
    cv2.drawContours(mask, [largest], -1, 255, thickness=-1)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    return Image.fromarray(mask)


def extract_edge_density_mask(pil_img: Image.Image, soft: bool = False) -> Image.Image:
    img_gray = np.array(pil_img.convert("L"), dtype=np.uint8)
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 100)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    density = cv2.GaussianBlur(edges.astype(np.float32), (7, 7), 0)
    density = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if soft:
        return Image.fromarray(robust_soft_mask(density))
    mask = robust_binary_from_response(density, 64)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return Image.fromarray(mask)


def extract_local_variance_mask(pil_img: Image.Image, soft: bool = False) -> Image.Image:
    img_gray = np.array(pil_img.convert("L"), dtype=np.float32)
    mean = cv2.GaussianBlur(img_gray, (7, 7), 0)
    mean_sq = cv2.GaussianBlur(img_gray * img_gray, (7, 7), 0)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    var = np.sqrt(var)
    var = cv2.normalize(var, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if soft:
        return Image.fromarray(robust_soft_mask(var))
    mask = robust_binary_from_response(var, 72)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return Image.fromarray(mask)


def extract_circle_soft_mask(pil_img: Image.Image, radius_ratio: float = 0.45, softness_ratio: float = 0.10) -> Image.Image:
    w, h = pil_img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    radius = float(radius_ratio) * min(w, h)
    softness = max(1.0, float(softness_ratio) * min(w, h))
    mask = np.clip((radius + softness - dist) / softness, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)
    return Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8))


def extract_union_soft_mask(pil_img: Image.Image) -> Image.Image:
    edge = np.array(extract_edge_density_mask(pil_img, soft=True).convert("L"), dtype=np.float32) / 255.0
    var = np.array(extract_local_variance_mask(pil_img, soft=True).convert("L"), dtype=np.float32) / 255.0
    merged = np.maximum(edge, var)
    merged = cv2.GaussianBlur(merged.astype(np.float32), (5, 5), 0)
    return Image.fromarray(np.clip(merged * 255.0, 0, 255).astype(np.uint8))


def extract_circle_union_soft_mask(pil_img: Image.Image, radius_ratio: float = 0.45, softness_ratio: float = 0.10) -> Image.Image:
    circle = np.array(extract_circle_soft_mask(pil_img, radius_ratio, softness_ratio).convert("L"), dtype=np.float32) / 255.0
    union = np.array(extract_union_soft_mask(pil_img).convert("L"), dtype=np.float32) / 255.0
    merged = circle * union
    merged = cv2.GaussianBlur(merged.astype(np.float32), (5, 5), 0)
    return Image.fromarray(np.clip(merged * 255.0, 0, 255).astype(np.uint8))


def _get_point_response_for_multi_circle(pil_img: Image.Image, point_source: str = "edge") -> np.ndarray:
    edge = np.array(extract_edge_density_mask(pil_img, soft=True).convert("L"), dtype=np.float32)
    var = np.array(extract_local_variance_mask(pil_img, soft=True).convert("L"), dtype=np.float32)
    if point_source == "edge":
        response = edge
    elif point_source == "variance":
        response = var
    elif point_source == "union":
        response = np.maximum(edge, var)
    else:
        raise ValueError(f"Unsupported point_source: {point_source}")
    return cv2.GaussianBlur(response, (3, 3), 0)


def extract_multi_circle_soft_mask(
    pil_img: Image.Image,
    point_source: str = "edge",
    n_points: int = 30,
    radius: float = 4.0,
    softness: float = 2.0,
    min_dist: float = 5.0,
) -> Image.Image:
    w, h = pil_img.size
    response = _get_point_response_for_multi_circle(pil_img, point_source=point_source)
    thr = np.percentile(response, 75)
    ys, xs = np.where(response >= thr)
    if len(xs) == 0:
        return full_white_mask(w)

    scores = response[ys, xs]
    order = np.argsort(scores)[::-1]
    selected: List[Tuple[float, float]] = []
    min_dist_sq = float(min_dist) ** 2
    for idx in order:
        x = float(xs[idx])
        y = float(ys[idx])
        if all((x - px) ** 2 + (y - py) ** 2 >= min_dist_sq for px, py in selected):
            selected.append((x, y))
        if len(selected) >= int(n_points):
            break

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    radius = float(radius)
    softness = max(1.0, float(softness))
    for cx, cy in selected:
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        circle = np.clip((radius + softness - dist) / softness, 0.0, 1.0)
        mask = np.maximum(mask, circle)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)
    return Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8))


def extract_multi_circle_union_soft_mask(
    pil_img: Image.Image,
    point_source: str = "edge",
    n_points: int = 30,
    radius: float = 4.0,
    softness: float = 2.0,
    min_dist: float = 5.0,
) -> Image.Image:
    multi = np.array(
        extract_multi_circle_soft_mask(pil_img, point_source, n_points, radius, softness, min_dist).convert("L"),
        dtype=np.float32,
    ) / 255.0
    union = np.array(extract_union_soft_mask(pil_img).convert("L"), dtype=np.float32) / 255.0
    merged = cv2.GaussianBlur((multi * union).astype(np.float32), (5, 5), 0)
    return Image.fromarray(np.clip(merged * 255.0, 0, 255).astype(np.uint8))


def extract_multi_circle_edge_soft_mask(
    pil_img: Image.Image,
    point_source: str = "edge",
    n_points: int = 30,
    radius: float = 4.0,
    softness: float = 2.0,
    min_dist: float = 5.0,
    edge_weight: float = 0.65,
    multi_circle_weight: float = 0.35,
) -> Image.Image:
    multi = np.array(
        extract_multi_circle_soft_mask(pil_img, point_source, n_points, radius, softness, min_dist).convert("L"),
        dtype=np.float32,
    ) / 255.0
    edge = np.array(extract_edge_density_mask(pil_img, soft=True).convert("L"), dtype=np.float32) / 255.0
    total = max(float(edge_weight) + float(multi_circle_weight), 1e-8)
    merged = (float(edge_weight) * edge + float(multi_circle_weight) * multi) / total
    merged = cv2.GaussianBlur(np.clip(merged, 0, 1).astype(np.float32), (7, 7), 0)
    return Image.fromarray(np.clip(merged * 255.0, 0, 255).astype(np.uint8))


def extract_mask(pil_img: Image.Image, args: argparse.Namespace) -> Image.Image:
    mode = args.mask_mode
    if mode == "none":
        w, h = pil_img.size
        return Image.fromarray(np.full((h, w), 255, dtype=np.uint8))
    if mode == "contour":
        return extract_largest_contour_mask(pil_img)
    if mode == "edge":
        return extract_edge_density_mask(pil_img, soft=False)
    if mode == "variance":
        return extract_local_variance_mask(pil_img, soft=False)
    if mode == "edge_soft":
        return extract_edge_density_mask(pil_img, soft=True)
    if mode == "variance_soft":
        return extract_local_variance_mask(pil_img, soft=True)
    if mode == "circle_soft":
        return extract_circle_soft_mask(pil_img, args.circle_radius_ratio, args.circle_softness_ratio)
    if mode == "union_soft":
        return extract_union_soft_mask(pil_img)
    if mode == "circle_union_soft":
        return extract_circle_union_soft_mask(pil_img, args.circle_radius_ratio, args.circle_softness_ratio)
    if mode == "multi_circle_soft":
        return extract_multi_circle_soft_mask(
            pil_img,
            args.multi_circle_point_source,
            args.multi_circle_n_points,
            args.multi_circle_radius,
            args.multi_circle_softness,
            args.multi_circle_min_dist,
        )
    if mode == "multi_circle_union_soft":
        return extract_multi_circle_union_soft_mask(
            pil_img,
            args.multi_circle_point_source,
            args.multi_circle_n_points,
            args.multi_circle_radius,
            args.multi_circle_softness,
            args.multi_circle_min_dist,
        )
    if mode == "multi_circle_edge_soft":
        return extract_multi_circle_edge_soft_mask(
            pil_img,
            args.multi_circle_point_source,
            args.multi_circle_n_points,
            args.multi_circle_radius,
            args.multi_circle_softness,
            args.multi_circle_min_dist,
            args.multi_circle_edge_weight,
            args.multi_circle_blob_weight,
        )
    raise ValueError(f"Unsupported mask_mode: {mode}")


def build_ip_adapter_masks(mask_img: Image.Image, resolution: int):
    if IPAdapterMaskProcessor is None:
        raise RuntimeError("IPAdapterMaskProcessor is unavailable.")
    processor = IPAdapterMaskProcessor()
    mask_img = mask_img.convert("L").resize((resolution, resolution), Image.LANCZOS)
    background_mask = ImageOps.invert(mask_img)
    mask1 = processor.preprocess([mask_img], height=resolution, width=resolution)
    mask2 = processor.preprocess([mask_img, background_mask], height=resolution, width=resolution)
    mask2 = mask2.reshape(1, 2, mask2.shape[2], mask2.shape[3])
    return mask1, mask2, background_mask


def apply_mask_with_background(pil_img: Image.Image, mask_img: Image.Image, bg_value: int) -> Image.Image:
    img_np = np.array(pil_img.convert("RGB"), dtype=np.float32)
    mask_np = np.array(mask_img.convert("L").resize(pil_img.size, Image.LANCZOS), dtype=np.float32) / 255.0
    mask_np = np.clip(mask_np, 0.0, 1.0)[..., None]
    bg = np.full_like(img_np, float(bg_value))
    out = img_np * mask_np + bg * (1.0 - mask_np)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# -----------------------------------------------------------------------------
# Ridge-scale alignment and ControlNet preparation
# -----------------------------------------------------------------------------

def find_valleys(signal: np.ndarray, threshold_rel: float = 0.70) -> List[int]:
    valleys: List[int] = []
    if len(signal) < 3:
        return valleys
    max_signal = float(np.max(signal))
    if max_signal <= 0:
        return valleys
    for i in range(1, len(signal) - 1):
        if signal[i] < signal[i - 1] and signal[i] < signal[i + 1] and signal[i] < threshold_rel * max_signal:
            valleys.append(i)
    return valleys


def estimate_ridge_width(pil_img: Image.Image) -> float:
    img = np.array(pil_img.convert("L"), dtype=np.uint8)
    h, w = img.shape
    if min(h, w) < 48:
        return 0.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(img)
    grad_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    orientation = 0.5 * np.arctan2(2 * grad_x * grad_y, grad_x**2 - grad_y**2 + 1e-8)

    block_size = min(48, h, w)
    step = max(8, block_size // 2)
    ridge_distances: List[float] = []
    for y0 in range(0, max(1, h - block_size + 1), step):
        for x0 in range(0, max(1, w - block_size + 1), step):
            block = enhanced[y0:y0 + block_size, x0:x0 + block_size]
            if block.shape[:2] != (block_size, block_size):
                continue
            orient_block = orientation[y0:y0 + block_size, x0:x0 + block_size]
            angle = float(np.median(orient_block))
            cy, cx = block_size // 2, block_size // 2
            length = min(16, block_size // 2 - 1)
            if length < 5:
                continue
            vals = []
            for offset in range(-length, length + 1):
                dx = int(round(math.cos(angle + math.pi / 2) * offset))
                dy = int(round(math.sin(angle + math.pi / 2) * offset))
                x = cx + dx
                y = cy + dy
                if 0 <= x < block_size and 0 <= y < block_size:
                    vals.append(float(block[y, x]))
            if len(vals) < 9:
                continue
            signal = cv2.GaussianBlur(np.asarray(vals, dtype=np.float32), (5, 1), 0).reshape(-1)
            valleys = find_valleys(signal)
            if len(valleys) >= 2:
                distances = np.diff(np.asarray(valleys))
                valid = distances[(distances >= 3) & (distances <= 14)]
                ridge_distances.extend([float(x) for x in valid])
    if len(ridge_distances) < 2:
        return 0.0
    return float(np.median(ridge_distances))


def maybe_ridge_align_style(style_img: Image.Image, control_img: Image.Image, resolution: int, enable: bool) -> Tuple[Image.Image, Dict[str, float]]:
    info = {"enabled": bool(enable), "control_ridge_width": 0.0, "style_ridge_width": 0.0, "scale": 1.0}
    if not enable:
        return style_img, info
    control_w = estimate_ridge_width(control_img)
    style_w = estimate_ridge_width(style_img)
    info["control_ridge_width"] = float(control_w)
    info["style_ridge_width"] = float(style_w)
    if control_w <= 0 or style_w <= 0:
        return style_img, info
    scale = float(np.clip(control_w / style_w, 0.70, 1.35))
    info["scale"] = scale
    return resize_by_scale_centered(style_img, scale=scale, size=resolution, fill=255), info


def make_canny_control(pil_img: Image.Image, low: int = 60, high: int = 160) -> Image.Image:
    gray = np.array(pil_img.convert("L"), dtype=np.uint8)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, low, high)
    edges_rgb = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_rgb.astype(np.uint8))


# -----------------------------------------------------------------------------
# Prompt construction
# -----------------------------------------------------------------------------

def _clean_join(parts: Sequence[str], sep: str = ", ") -> str:
    out: List[str] = []
    seen = set()
    for p in parts:
        p = " ".join(str(p or "").strip(" ,|").split())
        if not p:
            continue
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return sep.join(out)


def normalize_device_text(device_code: Optional[str], underscore: bool = False) -> str:
    if not device_code:
        return ""
    d = str(device_code).strip().lower().replace("device_", "")
    return f"device_{d}" if underscore else f"device {d}"


def split_caption(caption: str, split_token: str = "||") -> Tuple[str, str]:
    caption = str(caption or "").strip()
    if split_token and split_token in caption:
        left, right = caption.split(split_token, 1)
        return left.strip(" ,"), right.strip(" ,")
    return caption.strip(" ,"), ""


def build_prompt_parts(args: argparse.Namespace) -> Tuple[str, str, str]:
    """Return (prefix, suffix, fixed_prompt_text)."""
    if args.caption:
        prefix, suffix = split_caption(args.caption, args.caption_split_token)
        fixed = _clean_join([prefix, suffix])
        return prefix, suffix, fixed

    if args.prompt_variant == "type_default":
        cfg = TYPE_PROMPTS[args.finger_type]
        prefix, suffix = cfg["prefix"], cfg["suffix"]
        fixed = _clean_join([prefix, suffix])
        return prefix, suffix, fixed

    if args.prompt_variant == "short":
        cfg = TYPE_PROMPTS[args.finger_type]
        prefix, suffix = cfg["prefix"], ""
        return prefix, suffix, prefix

    base_phrase = "small-area grayscale fingerprint patch"
    device_a = normalize_device_text(args.device_code, underscore=False)
    device_b = normalize_device_text(args.device_code, underscore=True)
    device_style = f"{str(args.device_code).lower()}-device style" if args.device_code else "device style"
    sensor_phrase = args.sensor_phrase or f"{args.finger_type} capture"
    quality = "unverified quality"
    style_words = "monochrome ridge-valley texture, sensor-captured texture, natural acquisition quality"

    if args.prompt_variant == "lora_like":
        prefix = _clean_join([device_a, sensor_phrase, base_phrase])
        suffix = quality
    elif args.prompt_variant == "weak_device":
        prefix = _clean_join([sensor_phrase, base_phrase])
        suffix = _clean_join([style_words, quality])
    else:  # device_style
        prefix = _clean_join([device_a, device_b, device_style, sensor_phrase, base_phrase])
        suffix = _clean_join([style_words, quality])

    fixed = _clean_join([prefix, suffix])
    return prefix, suffix, fixed


# -----------------------------------------------------------------------------
# LoRA
# -----------------------------------------------------------------------------

def resolve_lora_path_and_weight_name(lora_path: str) -> Tuple[str, Optional[str]]:
    p = Path(lora_path)
    if p.is_file():
        return str(p.parent), p.name
    if p.is_dir():
        for name in ["pytorch_lora_weights.safetensors", "pytorch_lora_weights.bin"]:
            candidate = p / name
            if candidate.exists():
                return str(p), name
        return str(p), None
    raise ValueError(f"Invalid lora_path: {lora_path}")


def apply_lora_to_pipe(pipe, lora_path: str, lora_scale: float = 1.0):
    model_dir, weight_name = resolve_lora_path_and_weight_name(lora_path)
    print(f"[LoRA] loading from: {model_dir}, weight_name={weight_name}, scale={lora_scale}")

    loaded = False
    last_err = None
    loaded_adapter_name = None

    if hasattr(pipe, "load_lora_weights"):
        try:
            loaded_adapter_name = "finger_lora"
            if weight_name is not None:
                pipe.load_lora_weights(model_dir, weight_name=weight_name, adapter_name=loaded_adapter_name)
            else:
                pipe.load_lora_weights(model_dir, adapter_name=loaded_adapter_name)
            loaded = True
        except TypeError:
            loaded_adapter_name = None
            try:
                if weight_name is not None:
                    pipe.load_lora_weights(model_dir, weight_name=weight_name)
                else:
                    pipe.load_lora_weights(model_dir)
                loaded = True
            except Exception as e:
                last_err = e
        except Exception as e:
            last_err = e

    if not loaded and hasattr(pipe.unet, "load_attn_procs"):
        try:
            if weight_name is not None:
                pipe.unet.load_attn_procs(model_dir, weight_name=weight_name)
            else:
                pipe.unet.load_attn_procs(model_dir)
            loaded = True
        except Exception as e:
            last_err = e

    if not loaded:
        raise RuntimeError(f"Unable to load LoRA from {lora_path}. Last error: {last_err}")

    target_scale = float(lora_scale)
    if hasattr(pipe, "set_adapters"):
        for adapter_name in [loaded_adapter_name, "default_0", "default"]:
            if adapter_name is None:
                continue
            try:
                pipe.set_adapters([adapter_name], adapter_weights=[target_scale])
                print(f"[LoRA] set adapter scale via set_adapters: {adapter_name}={target_scale}")
                return pipe
            except Exception:
                pass
    if abs(target_scale - 1.0) > 1e-8 and hasattr(pipe, "fuse_lora"):
        try:
            if loaded_adapter_name is not None:
                pipe.fuse_lora(lora_scale=target_scale, adapter_names=[loaded_adapter_name])
            else:
                pipe.fuse_lora(lora_scale=target_scale)
            print(f"[LoRA] fused lora scale={target_scale}")
        except Exception:
            print(f"[LoRA][Warn] unable to apply lora_scale={target_scale}; using loader default scale.")
    return pipe


# -----------------------------------------------------------------------------
# PromptLearner
# -----------------------------------------------------------------------------

def _normalize_ckpt_state(raw: dict) -> dict:
    state = raw.get("model_state_dict", raw.get("state_dict", raw))
    if "ctx" in state:
        return state
    cleaned = OrderedDict()
    for k, v in state.items():
        kk = str(k).replace("_orig_mod.", "").replace("module.", "")
        cleaned[kk] = v
    if "ctx" in cleaned:
        return cleaned
    for k, v in cleaned.items():
        if k.endswith(".ctx"):
            return {"ctx": v}
    raise KeyError("Cannot find 'ctx' in PromptLearner checkpoint.")


def instantiate_prompt_learner(
    state: dict,
    pipe,
    model_name: str,
    prefix: str,
    suffix: str,
    args: argparse.Namespace,
):
    ctx = state["ctx"]
    if not torch.is_tensor(ctx):
        ctx = torch.as_tensor(ctx)
    if ctx.ndim != 4:
        raise ValueError(f"Expected ctx shape [1,n_prompts,n_ctx,dim], got {tuple(ctx.shape)}")

    n_prompts = int(ctx.shape[1])
    n_ctx = int(ctx.shape[2])
    init_params = inspect.signature(PromptLearner.__init__).parameters
    pl_kwargs = {
        "pretrained_model_name_or_path": model_name,
        "n_ctx": n_ctx,
        "n_prompts": n_prompts,
        "customize_prefix": prefix,
        "customize_suffix": suffix,
    }
    if "tokenizer" in init_params:
        pl_kwargs["tokenizer"] = pipe.tokenizer
    if "text_encoder_instance" in init_params:
        pl_kwargs["text_encoder_instance"] = pipe.text_encoder
    if "reparam_samples" in init_params and "reparam_samples" in state:
        pl_kwargs["reparam_samples"] = int(state.get("reparam_samples", args.fit_jitter_samples))
    if "std_floor" in init_params and "std_floor" in state:
        pl_kwargs["std_floor"] = float(state.get("std_floor", 1e-4))
    # Backward compatibility with older PromptLearner implementations.
    if "classnames" in init_params:
        pl_kwargs["classnames"] = None
    if "cls_pos" in init_params:
        pl_kwargs["cls_pos"] = args.cls_pos
    if "use_classname" in init_params:
        pl_kwargs["use_classname"] = False

    prompt_learner = PromptLearner(**pl_kwargs).to(args.device)

    if hasattr(prompt_learner, "load_compact_state_dict"):
        prompt_learner.load_compact_state_dict(state, strict=False)
    else:
        missing_keys, unexpected_keys = prompt_learner.load_state_dict(state, strict=False)
        if "ctx" in missing_keys:
            raise RuntimeError(f"Failed to load ctx into PromptLearner. missing_keys={missing_keys}")
        if unexpected_keys:
            print(f"[PromptLearner][Warn] unexpected_keys={unexpected_keys}")

    prompt_learner.eval()
    return prompt_learner


def load_prompt_learner(pl_ckpt_path: str, pipe, args: argparse.Namespace, prefix: str, suffix: str):
    raw = torch.load(pl_ckpt_path, map_location="cpu")
    state = _normalize_ckpt_state(raw)
    prompt_learner = instantiate_prompt_learner(
        state=state,
        pipe=pipe,
        model_name=args.pretrained_model_name_or_path,
        prefix=prefix,
        suffix=suffix,
        args=args,
    )

    # Important: recompute means/stds from ctx using the current device caption by default.
    # Saved means/stds are only safe when the checkpoint prompt is exactly the same.
    need_fit = True
    if args.use_saved_prompt_distribution and getattr(prompt_learner, "means", None) is not None and getattr(prompt_learner, "stds", None) is not None:
        need_fit = False
    if need_fit:
        if not hasattr(prompt_learner, "fit"):
            raise RuntimeError("PromptLearner has no fit() method; cannot recompute prompt distribution.")
        with torch.no_grad():
            prompt_learner.fit(
                prefix=prefix,
                suffix=suffix,
                num_jitter_samples=args.fit_jitter_samples,
                jitter_std=args.fit_jitter_std,
            )
    return prompt_learner


def encode_fixed_prompt(pipe, prompt_text: str, negative_prompt: str, batch_size: int, device: str, dtype: torch.dtype):
    # Use diffusers encode_prompt when available. It returns (prompt_embeds, negative_prompt_embeds).
    if hasattr(pipe, "encode_prompt"):
        out = pipe.encode_prompt(
            prompt=[prompt_text] * batch_size,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=[negative_prompt] * batch_size,
        )
        if isinstance(out, tuple):
            return out[0].to(dtype=dtype), out[1].to(dtype=dtype)
        return out.to(dtype=dtype), None

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    text_inputs = tokenizer(
        [prompt_text] * batch_size,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    uncond_inputs = tokenizer(
        [negative_prompt] * batch_size,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        prompt_embeds = text_encoder(text_inputs.input_ids.to(device), return_dict=True).last_hidden_state
        negative_embeds = text_encoder(uncond_inputs.input_ids.to(device), return_dict=True).last_hidden_state
    return prompt_embeds.to(dtype=dtype), negative_embeds.to(dtype=dtype)


def build_promptlearner_embeds(
    prompt_learner,
    pipe,
    args: argparse.Namespace,
    fixed_prompt_text: str,
    negative_prompt: str,
    batch_size: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    dtype = pipe.unet.dtype
    prompt_index = int(args.pl_prompt_index)
    if prompt_index < 0 or prompt_index >= int(prompt_learner.n_prompts):
        raise IndexError(f"--pl_prompt_index out of range: {prompt_index}, n_prompts={prompt_learner.n_prompts}")

    reparam_epsilon = None
    if args.pl_sample_mode == "epsilon":
        eps_seed = int(args.reparam_seed if args.reparam_seed is not None else seed)
        rng = np.random.default_rng(eps_seed)
        mu = prompt_learner.means[prompt_index]
        reparam_epsilon = rng.normal(loc=0.0, scale=1.0, size=tuple(mu.shape)).astype(np.float32)
    elif args.pl_sample_mode == "gaussian":
        torch.manual_seed(int(args.reparam_seed if args.reparam_seed is not None else seed))

    with torch.no_grad():
        sample_out = prompt_learner.sample(
            cls_idx=prompt_index,
            interpret=True,
            reparam_epsilon=reparam_epsilon,
            sample_mode=args.pl_sample_mode,
            device=torch.device(args.device),
            dtype=dtype,
        )
    if isinstance(sample_out, tuple):
        pl_embed, interpreted = sample_out
    else:
        pl_embed, interpreted = sample_out, ""
    pl_embed = pl_embed.to(device=args.device, dtype=dtype)

    if args.pl_scale < 1.0:
        fixed_embed, neg_embed = encode_fixed_prompt(
            pipe,
            prompt_text=fixed_prompt_text,
            negative_prompt=negative_prompt,
            batch_size=1,
            device=args.device,
            dtype=dtype,
        )
        prompt_embed = args.pl_scale * pl_embed + (1.0 - args.pl_scale) * fixed_embed[:1]
    else:
        prompt_embed = pl_embed
        _, neg_embed = encode_fixed_prompt(
            pipe,
            prompt_text=fixed_prompt_text,
            negative_prompt=negative_prompt,
            batch_size=1,
            device=args.device,
            dtype=dtype,
        )

    prompt_embed = prompt_embed.repeat(batch_size, 1, 1).contiguous()
    neg_embed = neg_embed[:1].repeat(batch_size, 1, 1).contiguous()
    return prompt_embed, neg_embed, interpreted



# -----------------------------------------------------------------------------
# Pipeline / bundles
# -----------------------------------------------------------------------------

def build_pipe(args: argparse.Namespace, dtype: torch.dtype):
    image_encoder = None
    controlnet = None

    if args.enable_ip_adapter:
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="models/image_encoder",
            torch_dtype=dtype,
        ).to(args.device)

    if args.enable_controlnet:
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=dtype,
            use_safetensors=False,
        )
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            controlnet=controlnet,
            safety_checker=None,
            image_encoder=image_encoder,
            torch_dtype=dtype,
        )
    else:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            safety_checker=None,
            image_encoder=image_encoder,
            torch_dtype=dtype,
        )

    pipe = pipe.to(args.device)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()

    if args.enable_lora:
        pipe = apply_lora_to_pipe(pipe, args.lora_path, lora_scale=args.lora_scale)

    if args.enable_ip_adapter:
        pipe.load_ip_adapter(
            ["ostris/ip-composition-adapter", "h94/IP-Adapter"],
            subfolder=["", "models"],
            weight_name=["ip_plus_composition_sd15.safetensors", "ip-adapter_sd15.safetensors"],
            image_encoder_folder=None,
        )
        pipe.set_ip_adapter_scale([float(args.shape_ip_scale), float(args.style_ip_scale)])

    return pipe


def build_bundles(args: argparse.Namespace) -> Tuple[dict, dict, dict]:
    style_raw = load_rgb(args.style_image)
    control_raw = load_rgb(args.control_image)

    style_resized, style_scale = resize_and_pad_to_square(style_raw, args.resolution, fill=255)
    control_resized, control_scale = resize_and_pad_to_square(control_raw, args.resolution, fill=255)

    style_aligned, ridge_info = maybe_ridge_align_style(
        style_img=style_resized,
        control_img=control_resized,
        resolution=args.resolution,
        enable=args.enable_ridge_align,
    )

    style_for_ip = style_aligned
    style_ref_for_tone = style_aligned
    init_image = control_resized
    if args.init_tone_match:
        init_gray = match_mean_std_gray(init_image, style_ref_for_tone, strength=args.init_tone_match_strength)
        init_image = Image.merge("RGB", [init_gray, init_gray, init_gray])

    canny = make_canny_control(control_resized)

    mask_source_img = control_resized if args.mask_source == "control" else style_aligned
    mask_img = extract_mask(mask_source_img, args) if args.enable_mask else full_white_mask(args.resolution)
    ip_background = Image.new("RGB", (args.resolution, args.resolution), color=(255, 255, 255))
    style_white_bg = apply_mask_with_background(style_for_ip, mask_img, bg_value=255)

    style_bundle = {
        "raw": style_raw,
        "style_resized": style_resized,
        "style_img_padded": style_for_ip,
        "style_white_bg": style_white_bg,
        "ip_background": ip_background,
        "style_scale": style_scale,
    }
    control_bundle = {
        "raw": control_raw,
        "control_resized": control_resized,
        "init_image": init_image,
        "canny_map": canny,
        "control_scale": control_scale,
    }
    debug_bundle = {
        "mask_img": mask_img,
        "background_mask": ImageOps.invert(mask_img.convert("L")),
        "ridge_info": ridge_info,
        "style_ref_for_tone": style_ref_for_tone,
    }
    return style_bundle, control_bundle, debug_bundle


def save_debug_images(args: argparse.Namespace, style_bundle: dict, control_bundle: dict, debug_bundle: dict) -> None:
    if not args.save_debug:
        return
    debug_dir = Path(args.output_dir) / "debug"
    ensure_dir(debug_dir)
    style_bundle["style_resized"].save(debug_dir / "style_resized.png")
    style_bundle["style_img_padded"].save(debug_dir / "style_for_ip_aligned.png")
    style_bundle["style_white_bg"].save(debug_dir / "style_white_bg.png")
    control_bundle["control_resized"].save(debug_dir / "control_resized.png")
    control_bundle["init_image"].save(debug_dir / "init_image.png")
    control_bundle["canny_map"].save(debug_dir / "control_canny.png")
    debug_bundle["mask_img"].save(debug_dir / "ip_mask.png")
    debug_bundle["background_mask"].save(debug_dir / "ip_background_mask.png")


def maybe_save_grid(image_paths: List[str], output_path: str, cell_size: int) -> None:
    if not image_paths:
        return
    imgs = [Image.open(p).convert("L").resize((cell_size, cell_size), Image.LANCZOS) for p in image_paths]
    cols = min(8, len(imgs))
    rows = int(math.ceil(len(imgs) / cols))
    grid = Image.new("L", (cols * cell_size, rows * cell_size), color=255)
    for i, img in enumerate(imgs):
        x = (i % cols) * cell_size
        y = (i // cols) * cell_size
        grid.paste(img, (x, y))
    grid.save(output_path)


# -----------------------------------------------------------------------------
# Inference
# -----------------------------------------------------------------------------

def prepare_ip_adapter_call(args: argparse.Namespace, style_bundle: dict, control_bundle: dict, debug_bundle: dict):
    if not args.enable_ip_adapter:
        return {}, "disabled"

    if args.enable_mask:
        ip_mask1, ip_mask2, _ = build_ip_adapter_masks(debug_bundle["mask_img"], args.resolution)
        if args.masked_style_branch == "style_white":
            return {
                "ip_adapter_image": [
                    control_bundle["control_resized"],
                    [style_bundle["style_img_padded"], style_bundle["ip_background"]],
                ],
                "cross_attention_kwargs": {"ip_adapter_masks": [ip_mask1, ip_mask2]},
            }, "masked_style_white"
        return {
            "ip_adapter_image": [
                control_bundle["control_resized"],
                style_bundle["style_img_padded"],
            ],
        }, "masked_pure_style_no_bg"

    # Formal no-mask baseline: pure style branch by default.
    # For strict mask ablation, set --force_ip_branch_pair or --ip_no_mask_branch style_white
    # so no-mask and mask runs use the same style branch shape.
    if args.ip_no_mask_branch == "style_white" or args.use_white_background_branch or args.force_ip_branch_pair:
        return {
            "ip_adapter_image": [
                control_bundle["control_resized"],
                [style_bundle["style_img_padded"], style_bundle["ip_background"]],
            ],
        }, "unmasked_style_white_pair"

    return {
        "ip_adapter_image": [
            control_bundle["control_resized"],
            style_bundle["style_img_padded"],
        ],
    }, "unmasked_pure_style"


def module_state_dict(args: argparse.Namespace) -> Dict[str, bool]:
    return {
        "lora": bool(args.enable_lora),
        "prompt_learner": bool(args.enable_prompt_learner),
        "controlnet": bool(args.enable_controlnet),
        "ip_adapter": bool(args.enable_ip_adapter),
        "mask": bool(args.enable_mask),
        "ridge_align": bool(args.enable_ridge_align),
    }


def ablation_note(args: argparse.Namespace, ip_adapter_branch: str) -> str:
    if not args.enable_ip_adapter:
        return "IP-Adapter disabled."
    if args.enable_mask:
        return (
            "Masked IP-Adapter run. If comparing mask on/off strictly, use "
            "--force_ip_branch_pair in the corresponding no-mask run."
        )
    if args.ip_no_mask_branch == "style_white" or args.force_ip_branch_pair:
        return "No-mask IP-Adapter run with style+white-background pair branch; suitable for strict mask ablation."
    return "No-mask IP-Adapter run with pure style branch; suitable as the formal IP baseline but not branch-shape matched to masked style_white runs."


def run_inference(args: argparse.Namespace) -> None:
    ensure_dir(args.output_dir)
    dtype = get_torch_dtype(args.torch_dtype)
    pipe = build_pipe(args, dtype)
    style_bundle, control_bundle, debug_bundle = build_bundles(args)
    save_debug_images(args, style_bundle, control_bundle, debug_bundle)

    prefix, suffix, fixed_prompt_text = build_prompt_parts(args)
    if args.fixed_prompt:
        fixed_prompt_text = args.fixed_prompt.strip()

    pl_prefix = args.pl_prefix if args.pl_prefix is not None else prefix
    pl_suffix = args.pl_suffix if args.pl_suffix is not None else suffix

    prompt_learner = None
    prompt_interpret = ""
    if args.enable_prompt_learner:
        prompt_learner = load_prompt_learner(args.pl_ckpt, pipe, args, pl_prefix, pl_suffix)
        print(f"[PromptLearner] prefix: {pl_prefix}")
        print(f"[PromptLearner] suffix: {pl_suffix}")
        print(f"[PromptLearner] n_prompts={prompt_learner.n_prompts}, n_ctx={prompt_learner.n_ctx}")

    ip_kwargs, ip_adapter_branch = prepare_ip_adapter_call(args, style_bundle, control_bundle, debug_bundle)

    saved_paths: List[str] = []
    raw_saved_paths: List[str] = []
    output_stats: List[Dict[str, float | str | int]] = []
    remaining = int(args.n_images)
    sample_counter = 0

    print("[Prompt] fixed:", fixed_prompt_text)
    print("[IP-Adapter] branch:", ip_adapter_branch)

    while remaining > 0:
        # IP-Adapter mask batching is version-sensitive. Use batch=1 for stable behavior.
        cur_bsz = 1 if args.enable_ip_adapter else min(int(args.bsz), remaining)
        cur_seed = int(args.seed + sample_counter)
        generator = torch.Generator(device=args.device).manual_seed(cur_seed)

        call_kwargs = {
            "image": [control_bundle["init_image"]] * cur_bsz,
            "strength": float(args.strength),
            "guidance_scale": float(args.guidance_scale),
            "num_inference_steps": int(args.num_inference_steps),
            "generator": generator,
        }

        if args.enable_prompt_learner:
            prompt_embeds, neg_embeds, prompt_interpret = build_promptlearner_embeds(
                prompt_learner=prompt_learner,
                pipe=pipe,
                args=args,
                fixed_prompt_text=fixed_prompt_text,
                negative_prompt=args.negative_prompt,
                batch_size=cur_bsz,
                seed=cur_seed,
            )
            call_kwargs["prompt_embeds"] = prompt_embeds
            call_kwargs["negative_prompt_embeds"] = neg_embeds
            call_kwargs["num_images_per_prompt"] = 1
        else:
            call_kwargs["prompt"] = [fixed_prompt_text] * cur_bsz
            call_kwargs["negative_prompt"] = [args.negative_prompt] * cur_bsz
            call_kwargs["num_images_per_prompt"] = 1

        if args.enable_controlnet:
            call_kwargs["control_image"] = [control_bundle["canny_map"]] * cur_bsz
            call_kwargs["controlnet_conditioning_scale"] = float(args.controlnet_conditioning_scale)

        call_kwargs.update(ip_kwargs)

        with torch.no_grad():
            result = pipe(**call_kwargs)

        for img in result.images:
            raw_gray = img.convert("L").resize((args.resolution, args.resolution), Image.LANCZOS)
            if args.save_raw_output:
                raw_path = Path(args.output_dir) / f"{args.tag}_raw_{sample_counter:04d}.png"
                raw_gray.save(raw_path)
                raw_saved_paths.append(str(raw_path))

            style_ref = debug_bundle["style_ref_for_tone"].convert("L").resize((args.resolution, args.resolution), Image.LANCZOS)
            post_gray = apply_tone_postprocess(raw_gray, style_ref, args)

            if args.output_size and int(args.output_size) != args.resolution:
                post_gray = post_gray.resize((int(args.output_size), int(args.output_size)), Image.LANCZOS)

            save_path = Path(args.output_dir) / f"{args.tag}_type-{args.finger_type}_device-{args.device_code or 'NA'}_{sample_counter:04d}.png"
            post_gray.save(save_path)
            saved_paths.append(str(save_path))
            stat = gray_stats(post_gray)
            stat["path"] = str(save_path)
            stat["seed"] = int(cur_seed)
            stat["sample_index"] = int(sample_counter)
            output_stats.append(stat)
            sample_counter += 1
            remaining -= 1
            if remaining <= 0:
                break

    if args.save_grid:
        grid_size = int(args.output_size) if args.output_size else int(args.resolution)
        maybe_save_grid(saved_paths, str(Path(args.output_dir) / f"{args.tag}_grid.png"), cell_size=grid_size)

    meta = {
        "args": vars(args),
        "ablation_preset": args.ablation_preset,
        "module_state": module_state_dict(args),
        "ablation_note": ablation_note(args, ip_adapter_branch),
        "fixed_prompt_text": fixed_prompt_text,
        "pl_prefix": pl_prefix,
        "pl_suffix": pl_suffix,
        "prompt_interpret": prompt_interpret,
        "ip_adapter_branch": ip_adapter_branch,
        "saved_images": saved_paths,
        "raw_saved_images": raw_saved_paths,
        "output_stats": output_stats,
        "ridge_info": debug_bundle["ridge_info"],
        "style_stats": gray_stats(style_bundle["style_img_padded"]),
        "control_stats": gray_stats(control_bundle["control_resized"]),
    }
    save_json(meta, Path(args.output_dir) / f"{args.tag}_run_meta.json")
    print(f"[done] saved {len(saved_paths)} images to: {args.output_dir}")
    print(f"[done] metadata: {Path(args.output_dir) / f'{args.tag}_run_meta.json'}")


def main() -> int:
    args = parse_args()
    run_inference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
