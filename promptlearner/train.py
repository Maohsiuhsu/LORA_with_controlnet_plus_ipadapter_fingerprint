#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-device PromptLearner training for fingerprint patch LoRA.

Use case:
  frozen 17-device LoRA + one PromptLearner per single device.

Supports:
  - train_data_dir/img + train_data_dir/caption TXT split
  - --customize_from_caption to read the first caption as fixed prefix/suffix anchor
  - validation loss
  - best_prompt_learner.pt
  - periodic visualization every N steps
  - full grid + downsample_112 grid

Run this file from the repository root as shown in README.md.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from diffusers import DDPMScheduler, StableDiffusionPipeline
from diffusers.optimization import get_scheduler
from einops import rearrange, repeat
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from tqdm.auto import tqdm

try:
    from .prompt_learner import PromptLearner
except ImportError:
    from prompt_learner import PromptLearner

logger = get_logger(__name__, log_level="INFO")

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# -----------------------------------------------------------------------------
# Args
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a single-device PromptLearner with validation and periodic visualization."
    )

    # Model / data.
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--train_data_dir", type=str, required=True)
    parser.add_argument("--val_data_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--lora_scale", type=float, default=1.0)

    # Training.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=10000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--snr_gamma", type=float, default=5.0)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--checkpointing_steps", type=int, default=1000)
    parser.add_argument("--validation_steps", type=int, default=1000)
    parser.add_argument("--max_val_batches", type=int, default=64)

    # PromptLearner.
    parser.add_argument("--n_ctx", type=int, default=8)
    parser.add_argument("--n_prompts", type=int, default=4)
    parser.add_argument("--customize_prefix", type=str, default="")
    parser.add_argument("--customize_suffix", type=str, default="")
    parser.add_argument(
        "--customize_from_caption",
        action="store_true",
        help=(
            "Read the first train_data_dir/caption/*.txt line as fixed prompt anchor. "
            "If caption contains --caption_split_token, left side is prefix and right side is suffix."
        ),
    )
    parser.add_argument("--caption_split_token", type=str, default="||")
    parser.add_argument("--reparam_samples", type=int, default=4)
    parser.add_argument("--ortho_loss_weight", type=float, default=0.001)

    # Visualization.
    parser.add_argument("--visualization_steps", type=int, default=1000)
    parser.add_argument("--visualize_on_start", action="store_true")
    parser.add_argument("--no_visualize_final", action="store_true")
    parser.add_argument("--visual_num_seeds", type=int, default=2)
    parser.add_argument(
        "--visual_prompt_indices",
        type=str,
        default="all",
        help="all or comma-separated prompt indices, e.g. 0,1",
    )
    parser.add_argument("--visual_height", type=int, default=0, help="0 = use --resolution")
    parser.add_argument("--visual_width", type=int, default=0, help="0 = use --resolution")
    parser.add_argument("--visual_downsample_size", type=int, default=112)
    parser.add_argument("--visual_inference_steps", type=int, default=30)
    parser.add_argument("--visual_guidance_scale", type=float, default=4.0)
    parser.add_argument("--visual_seed_offset", type=int, default=100000)
    parser.add_argument(
        "--visual_negative_prompt",
        type=str,
        default=(
            "full finger, full hand, nail, skin, face, object, background, text, letters, "
            "numbers, watermark, color image, border, checkerboard, grid, oversmoothed, blurry"
        ),
    )

    return parser.parse_args()


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_EXTS


def find_caption_files(data_dir: str) -> List[Path]:
    root = Path(data_dir)
    out: List[Path] = []

    caption_dir = root / "caption"
    if caption_dir.is_dir():
        out.extend(sorted(caption_dir.glob("*.txt")))

    # Fallback for non-standard layout.
    if not out:
        out.extend(sorted(root.rglob("*.txt")))

    unique = []
    seen = set()
    for p in out:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def split_caption_anchor(caption: str, split_token: str = "||") -> Tuple[str, str]:
    caption = re.sub(r"\s+", " ", str(caption or "").strip())
    split_token = split_token or "||"
    if split_token in caption:
        left, right = caption.split(split_token, 1)
        return left.strip(" ,"), right.strip(" ,")
    return caption.strip(" ,"), ""


def read_first_caption_anchor(data_dir: str, split_token: str = "||") -> Tuple[str, str, str]:
    caption_files = find_caption_files(data_dir)
    if not caption_files:
        raise FileNotFoundError(f"--customize_from_caption enabled, but no .txt caption found under: {data_dir}")

    first = caption_files[0]
    lines = first.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty caption file: {first}")

    prefix, suffix = split_caption_anchor(lines[0].strip(), split_token=split_token)
    return prefix, suffix, str(first)


# -----------------------------------------------------------------------------
# Dataset / latent cache
# -----------------------------------------------------------------------------

def build_image_dataset(data_dir: str):
    root = Path(data_dir)
    img_dir = root / "img"
    if img_dir.is_dir():
        pattern = os.path.join(str(img_dir), "**")
    else:
        pattern = os.path.join(str(root), "**")
    return load_dataset("imagefolder", data_files={"data": pattern})["data"]


def make_image_transforms(resolution: int):
    return transforms.Compose(
        [
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


def make_pixel_dataloader(data_dir: str, batch_size: int, resolution: int, num_workers: int) -> DataLoader:
    dataset = build_image_dataset(data_dir)
    image_transforms = make_image_transforms(resolution)

    def preprocess(examples):
        images = [image.convert("RGB") for image in examples["image"]]
        examples["pixel_values"] = [image_transforms(image) for image in images]
        return examples

    dataset = dataset.with_transform(preprocess)

    def collate_fn(examples):
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
        return {"pixel_values": pixel_values}

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def cache_latents(
    *,
    data_dir: str,
    vae,
    accelerator: Accelerator,
    weight_dtype: torch.dtype,
    batch_size: int,
    resolution: int,
    num_workers: int,
    desc: str,
) -> torch.Tensor:
    pixel_loader = make_pixel_dataloader(data_dir, batch_size, resolution, num_workers)
    all_latents: List[torch.Tensor] = []

    for batch in tqdm(pixel_loader, desc=desc, disable=not accelerator.is_local_main_process):
        pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
        latents = vae.encode(pixel_values).latent_dist.mode() * vae.config.scaling_factor
        all_latents.append(latents.detach().cpu())

    if not all_latents:
        raise RuntimeError(f"No images/latents found in data_dir: {data_dir}")

    return torch.cat(all_latents, dim=0)


def make_latent_loader(latents: torch.Tensor, batch_size: int, shuffle: bool, drop_last: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(latents),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# -----------------------------------------------------------------------------
# Loss / validation
# -----------------------------------------------------------------------------

def compute_snr(noise_scheduler, timesteps: torch.Tensor) -> torch.Tensor:
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device)
    sqrt_alphas_cumprod = alphas_cumprod.sqrt()[timesteps].float()
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod).sqrt()[timesteps].float()
    return (sqrt_alphas_cumprod / sqrt_one_minus_alphas_cumprod) ** 2


def denoise_loss_batch(
    *,
    latents: torch.Tensor,
    unet,
    prompt_learner,
    noise_scheduler,
    snr_gamma: float,
    ortho_loss_weight: float,
    accelerator: Accelerator,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    noise = torch.randn_like(latents)
    bsz = latents.shape[0]

    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (bsz,),
        device=latents.device,
    ).long()

    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

    with accelerator.autocast():
        prompt_hidden_states, ortho_loss = prompt_learner(batch_size=bsz)

    if prompt_hidden_states.shape[0] != bsz:
        raise RuntimeError(
            f"Prompt batch mismatch: prompt_hidden_states.shape[0]={prompt_hidden_states.shape[0]}, "
            f"latent batch size={bsz}"
        )

    num_prompt_variants = int(prompt_hidden_states.shape[1])

    with accelerator.autocast():
        prompt_hidden_states = rearrange(prompt_hidden_states, "b n l d -> (b n) l d")
        noisy_latents_rep = repeat(noisy_latents, "b c h w -> (b n) c h w", n=num_prompt_variants)
        timesteps_rep = repeat(timesteps, "b -> (b n)", n=num_prompt_variants)

        model_pred = unet(noisy_latents_rep, timesteps_rep, prompt_hidden_states).sample
        model_pred = rearrange(model_pred, "(b n) c h w -> b n c h w", b=bsz, n=num_prompt_variants)

    target = repeat(noise, "b c h w -> b n c h w", n=num_prompt_variants)

    snr = compute_snr(noise_scheduler, timesteps)
    mse_loss_weights = (
        torch.stack([snr, snr_gamma * torch.ones_like(snr)], dim=1).min(dim=1)[0]
        / snr
    )
    mse_loss_weights = repeat(mse_loss_weights, "b -> b n", n=num_prompt_variants)

    loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
    loss = loss.mean(dim=list(range(2, len(loss.shape)))) * mse_loss_weights
    loss = loss.mean()

    total_loss = loss + float(ortho_loss_weight) * ortho_loss
    return total_loss, ortho_loss, num_prompt_variants


@torch.no_grad()
def run_validation(
    *,
    val_dataloader: Optional[DataLoader],
    unet,
    prompt_learner,
    noise_scheduler,
    args: argparse.Namespace,
    accelerator: Accelerator,
    weight_dtype: torch.dtype,
) -> Optional[float]:
    if val_dataloader is None or args.validation_steps <= 0:
        return None

    prompt_learner.eval()
    losses: List[float] = []

    for i, batch in enumerate(val_dataloader):
        if args.max_val_batches > 0 and i >= args.max_val_batches:
            break

        latents = batch[0].to(accelerator.device, dtype=weight_dtype)
        loss, _, _ = denoise_loss_batch(
            latents=latents,
            unet=unet,
            prompt_learner=prompt_learner,
            noise_scheduler=noise_scheduler,
            snr_gamma=args.snr_gamma,
            ortho_loss_weight=args.ortho_loss_weight,
            accelerator=accelerator,
        )
        losses.append(float(loss.detach().float().item()))

    prompt_learner.train()

    if not losses:
        return None
    return float(np.mean(losses))


# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------

def parse_visual_prompt_indices(value: str, n_prompts: int) -> List[int]:
    value = str(value or "all").strip().lower()
    if value in {"", "all", "*"}:
        return list(range(n_prompts))

    out: List[int] = []
    for part in re.split(r"[,\s]+", value):
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= n_prompts:
            raise ValueError(f"visual prompt index out of range: {idx}; n_prompts={n_prompts}")
        if idx not in out:
            out.append(idx)
    return out


def make_grid(images: List[Image.Image], labels: List[str], cols: int = 4, pad: int = 8) -> Image.Image:
    if not images:
        raise ValueError("No images for grid")

    cols = max(1, int(cols))
    w, h = images[0].size
    label_h = 24
    rows = int(math.ceil(len(images) / cols))
    canvas_w = cols * w + (cols - 1) * pad
    canvas_h = rows * (h + label_h) + (rows - 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        x = c * (w + pad)
        y = r * (h + label_h + pad)
        canvas.paste(img.convert("RGB"), (x, y))
        draw.text((x + 3, y + h + 3), labels[i][:48], fill=(0, 0, 0))

    return canvas


def encode_negative_prompt(pipe, negative_prompt: str, batch_size: int, device, dtype) -> torch.Tensor:
    negative_prompt = negative_prompt or ""

    if hasattr(pipe, "encode_prompt"):
        prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
            prompt="",
            device=device,
            num_images_per_prompt=batch_size,
            do_classifier_free_guidance=True,
            negative_prompt=negative_prompt,
        )
        return negative_prompt_embeds.to(device=device, dtype=dtype)

    # Older diffusers fallback.
    negative_prompt_embeds = pipe._encode_prompt(
        negative_prompt,
        device,
        batch_size,
        do_classifier_free_guidance=False,
    )
    return negative_prompt_embeds.to(device=device, dtype=dtype)


@torch.no_grad()
def visualize_checkpoint(
    *,
    step_label: str,
    args: argparse.Namespace,
    accelerator: Accelerator,
    prompt_learner,
    weight_dtype: torch.dtype,
) -> Optional[Dict[str, str]]:
    if not accelerator.is_main_process:
        return None

    unwrapped = accelerator.unwrap_model(prompt_learner)
    unwrapped.eval()

    device = accelerator.device
    height = int(args.visual_height) if int(args.visual_height) > 0 else int(args.resolution)
    width = int(args.visual_width) if int(args.visual_width) > 0 else int(args.resolution)
    down_size = int(args.visual_downsample_size)
    prompt_indices = parse_visual_prompt_indices(args.visual_prompt_indices, unwrapped.n_prompts)

    vis_dir = os.path.join(args.output_dir, "visualizations", str(step_label))
    full_dir = os.path.join(vis_dir, "full")
    small_dir = os.path.join(vis_dir, f"downsample_{down_size}")
    ensure_dir(full_dir)
    ensure_dir(small_dir)

    logger.info(f"[visualize] step={step_label} | prompt_indices={prompt_indices} | seeds={args.visual_num_seeds}")

    pipe = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=weight_dtype,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.load_lora_weights(args.lora_path, adapter_name="default")
    pipe.set_adapters(["default"], adapter_weights=[float(args.lora_scale)])
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    full_images: List[Image.Image] = []
    small_images: List[Image.Image] = []
    labels: List[str] = []
    rows: List[dict] = []

    for prompt_idx in prompt_indices:
        prompt_hidden_states, _ = unwrapped(batch_size=1)
        prompt_embed = prompt_hidden_states[0, prompt_idx].unsqueeze(0).to(device=device, dtype=weight_dtype)

        for seed_i in range(int(args.visual_num_seeds)):
            seed = int(args.seed) + int(args.visual_seed_offset) + seed_i + int(prompt_idx) * 1000
            generator = torch.Generator(device=device).manual_seed(seed)
            negative_embeds = encode_negative_prompt(
                pipe,
                args.visual_negative_prompt,
                batch_size=1,
                device=device,
                dtype=weight_dtype,
            )

            image = pipe(
                prompt_embeds=prompt_embed,
                negative_prompt_embeds=negative_embeds,
                height=height,
                width=width,
                num_inference_steps=int(args.visual_inference_steps),
                guidance_scale=float(args.visual_guidance_scale),
                generator=generator,
            ).images[0]

            label = f"p{prompt_idx}_seed{seed}"
            full_path = os.path.join(full_dir, f"{label}.png")
            small_path = os.path.join(small_dir, f"{label}_{down_size}.png")

            small = image.convert("RGB").resize((down_size, down_size), Image.Resampling.LANCZOS)
            image.save(full_path)
            small.save(small_path)

            full_images.append(image)
            small_images.append(small)
            labels.append(label)
            rows.append(
                {
                    "step": step_label,
                    "prompt_idx": prompt_idx,
                    "seed": seed,
                    "full_image": full_path,
                    f"downsample_{down_size}": small_path,
                }
            )

    cols = min(4, max(1, len(full_images)))
    full_grid = os.path.join(vis_dir, "grid_full.png")
    small_grid = os.path.join(vis_dir, f"grid_downsample_{down_size}.png")
    make_grid(full_images, labels, cols=cols).save(full_grid)
    make_grid(small_images, labels, cols=cols).save(small_grid)

    csv_path = os.path.join(vis_dir, "manifest.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else ["step"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "step": step_label,
        "full_grid": full_grid,
        f"downsample_{down_size}_grid": small_grid,
        "manifest_csv": csv_path,
        "height": height,
        "width": width,
        "downsample_size": down_size,
        "prompt_indices": prompt_indices,
        "visual_num_seeds": int(args.visual_num_seeds),
        "guidance_scale": float(args.visual_guidance_scale),
        "inference_steps": int(args.visual_inference_steps),
        "negative_prompt": args.visual_negative_prompt,
        "customize_prefix": unwrapped.customize_prefix,
        "customize_suffix": unwrapped.customize_suffix,
    }
    save_json(manifest, os.path.join(vis_dir, "manifest.json"))

    try:
        pipe.to("cpu")
    except Exception:
        pass
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    unwrapped.train()
    return manifest


# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------

def save_prompt_learner_checkpoint(prompt_learner, accelerator: Accelerator, path: str, args: argparse.Namespace) -> None:
    unwrapped = accelerator.unwrap_model(prompt_learner)
    unwrapped.eval()
    with torch.no_grad(), accelerator.autocast():
        unwrapped.fit(prefix=args.customize_prefix, suffix=args.customize_suffix)
    torch.save(unwrapped.export_state_dict(), path)
    unwrapped.train()


def save_npz(prompt_learner, accelerator: Accelerator, path: str) -> None:
    unwrapped = accelerator.unwrap_model(prompt_learner)
    payload = {
        "all_prompts": unwrapped.ctx.detach().cpu().float().numpy(),
        "prompt_texts": np.array(unwrapped.prompt_texts, dtype=object),
    }
    if unwrapped.means is not None:
        payload["means"] = unwrapped.means.detach().cpu().float().numpy()
    if unwrapped.stds is not None:
        payload["stds"] = unwrapped.stds.detach().cpu().float().numpy()
    np.savez(path, **payload)


def append_history(history: List[dict], output_dir: str, best_val_loss: Optional[float]) -> None:
    save_json(
        {
            "history": history,
            "best_val_loss": best_val_loss,
        },
        os.path.join(output_dir, "train_history.json"),
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.customize_from_caption:
        prefix, suffix, caption_file = read_first_caption_anchor(args.train_data_dir, args.caption_split_token)
        args.customize_prefix = prefix
        args.customize_suffix = suffix
        print(f"[caption-anchor] file   : {caption_file}")
        print(f"[caption-anchor] prefix : {args.customize_prefix}")
        print(f"[caption-anchor] suffix : {args.customize_suffix}")

    logging_dir = os.path.join(args.output_dir, "logs")
    project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=project_config,
    )

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        ensure_dir(args.output_dir)
        save_json(vars(args), os.path.join(args.output_dir, "train_args.json"))

    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )

    # ------------------------------------------------------------------
    # 1. Load SD + LoRA.
    # ------------------------------------------------------------------
    logger.info(f"[LoRA] loading from: {args.lora_path} | scale={args.lora_scale}")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=weight_dtype,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.load_lora_weights(args.lora_path, adapter_name="default")
    pipe.set_adapters(["default"], adapter_weights=[float(args.lora_scale)])

    vae = pipe.vae.to(accelerator.device, dtype=weight_dtype)
    unet = pipe.unet.to(accelerator.device, dtype=weight_dtype)
    text_encoder = pipe.text_encoder.to(accelerator.device, dtype=weight_dtype)
    tokenizer = pipe.tokenizer

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.eval()
    unet.eval()
    text_encoder.eval()

    # ------------------------------------------------------------------
    # 2. Cache latents.
    # ------------------------------------------------------------------
    logger.info("***** Caching train latents into RAM *****")
    train_latents = cache_latents(
        data_dir=args.train_data_dir,
        vae=vae,
        accelerator=accelerator,
        weight_dtype=weight_dtype,
        batch_size=args.train_batch_size,
        resolution=args.resolution,
        num_workers=args.dataloader_num_workers,
        desc="Encoding train images",
    )
    logger.info(f"Cached train latents: {tuple(train_latents.shape)}")

    val_latents = None
    if args.val_data_dir:
        logger.info("***** Caching val latents into RAM *****")
        val_latents = cache_latents(
            data_dir=args.val_data_dir,
            vae=vae,
            accelerator=accelerator,
            weight_dtype=weight_dtype,
            batch_size=args.val_batch_size,
            resolution=args.resolution,
            num_workers=args.dataloader_num_workers,
            desc="Encoding val images",
        )
        logger.info(f"Cached val latents: {tuple(val_latents.shape)}")

    # VAE and full pipe are no longer needed for denoising loss.
    logger.info("Unloading VAE/pipeline references after latent caching.")
    del vae
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_dataloader = make_latent_loader(
        train_latents,
        batch_size=args.train_batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_dataloader = None
    if val_latents is not None:
        val_dataloader = make_latent_loader(
            val_latents,
            batch_size=args.val_batch_size,
            shuffle=False,
            drop_last=False,
        )

    # ------------------------------------------------------------------
    # 3. PromptLearner.
    # ------------------------------------------------------------------
    prompt_learner = PromptLearner(
        tokenizer=tokenizer,
        text_encoder_instance=text_encoder,
        n_ctx=args.n_ctx,
        n_prompts=args.n_prompts,
        dtype=weight_dtype,
        customize_prefix=args.customize_prefix,
        customize_suffix=args.customize_suffix,
        reparam_samples=args.reparam_samples,
    ).to(accelerator.device)

    trainable_params = [p for p in prompt_learner.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    args.num_train_epochs = math.ceil(args.max_train_steps / max(1, num_update_steps_per_epoch))

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    unet, prompt_learner, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet,
        prompt_learner,
        optimizer,
        train_dataloader,
        lr_scheduler,
    )

    if accelerator.is_main_process:
        accelerator.init_trackers("PromptLearner_SingleDevice", config=vars(args))

    if args.visualize_on_start and args.visualization_steps > 0:
        visualize_checkpoint(
            step_label="step_000000",
            args=args,
            accelerator=accelerator,
            prompt_learner=prompt_learner,
            weight_dtype=weight_dtype,
        )

    # ------------------------------------------------------------------
    # 4. Train.
    # ------------------------------------------------------------------
    logger.info("***** Running training *****")
    logger.info(f"train_data_dir : {args.train_data_dir}")
    logger.info(f"val_data_dir   : {args.val_data_dir}")
    logger.info(f"prefix         : {args.customize_prefix}")
    logger.info(f"suffix         : {args.customize_suffix}")
    logger.info(f"train latents  : {tuple(train_latents.shape)}")
    if val_latents is not None:
        logger.info(f"val latents    : {tuple(val_latents.shape)}")

    global_step = 0
    best_val_loss: Optional[float] = None
    history: List[dict] = []
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)

    for epoch in range(args.num_train_epochs):
        prompt_learner.train()
        train_loss_accum = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(prompt_learner):
                latents = batch[0].to(accelerator.device, dtype=weight_dtype)
                loss, ortho_loss, num_prompt_variants = denoise_loss_batch(
                    latents=latents,
                    unet=unet,
                    prompt_learner=prompt_learner,
                    noise_scheduler=noise_scheduler,
                    snr_gamma=args.snr_gamma,
                    ortho_loss_weight=args.ortho_loss_weight,
                    accelerator=accelerator,
                )

                if global_step == 0 and step == 0 and accelerator.is_main_process:
                    logger.info(
                        "Shape check | latents=%s | n_prompt_variants=%d",
                        tuple(latents.shape),
                        num_prompt_variants,
                    )

                avg_loss = accelerator.gather(loss.detach().repeat(latents.shape[0])).mean()
                train_loss_accum += avg_loss.item() / args.gradient_accumulation_steps

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    trainable_params = [p for p in prompt_learner.parameters() if p.requires_grad]
                    accelerator.clip_grad_norm_(trainable_params, 1.0)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                row = {
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": train_loss_accum,
                    "ortho_loss": float(ortho_loss.detach().float().item()),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                }

                accelerator.log(
                    {
                        "train_loss": row["train_loss"],
                        "ortho_loss": row["ortho_loss"],
                        "lr": row["lr"],
                    },
                    step=global_step,
                )
                train_loss_accum = 0.0

                if accelerator.is_main_process and args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0:
                    ckpt_path = os.path.join(args.output_dir, f"checkpoint-{global_step}.pt")
                    save_prompt_learner_checkpoint(prompt_learner, accelerator, ckpt_path, args)
                    row["checkpoint"] = ckpt_path

                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    val_loss = run_validation(
                        val_dataloader=val_dataloader,
                        unet=unet,
                        prompt_learner=prompt_learner,
                        noise_scheduler=noise_scheduler,
                        args=args,
                        accelerator=accelerator,
                        weight_dtype=weight_dtype,
                    )
                    if val_loss is not None:
                        row["val_loss"] = val_loss
                        accelerator.log({"val_loss": val_loss}, step=global_step)
                        if accelerator.is_main_process:
                            logger.info(f"[validation] step={global_step} val_loss={val_loss:.6f}")
                            if best_val_loss is None or val_loss < best_val_loss:
                                best_val_loss = val_loss
                                best_path = os.path.join(args.output_dir, "best_prompt_learner.pt")
                                save_prompt_learner_checkpoint(prompt_learner, accelerator, best_path, args)
                                row["best_checkpoint"] = best_path
                                row["best_val_loss"] = best_val_loss

                if accelerator.is_main_process and args.visualization_steps > 0 and global_step % args.visualization_steps == 0:
                    manifest = visualize_checkpoint(
                        step_label=f"step_{global_step:06d}",
                        args=args,
                        accelerator=accelerator,
                        prompt_learner=prompt_learner,
                        weight_dtype=weight_dtype,
                    )
                    if manifest:
                        row["visual_full_grid"] = manifest.get("full_grid", "")
                        row["visual_downsample_grid"] = manifest.get(f"downsample_{args.visual_downsample_size}_grid", "")

                history.append(row)
                if accelerator.is_main_process:
                    append_history(history, args.output_dir, best_val_loss)

            progress_bar.set_postfix({"loss": float(loss.detach().float().item())})

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()

    # ------------------------------------------------------------------
    # 5. Final save.
    # ------------------------------------------------------------------
    if accelerator.is_main_process:
        final_pt = os.path.join(args.output_dir, "final_prompt_learner.pt")
        final_npz = os.path.join(args.output_dir, "final_prompt_learner.npz")

        save_prompt_learner_checkpoint(prompt_learner, accelerator, final_pt, args)
        save_npz(prompt_learner, accelerator, final_npz)

        final_manifest = None
        if not args.no_visualize_final:
            final_manifest = visualize_checkpoint(
                step_label="final",
                args=args,
                accelerator=accelerator,
                prompt_learner=prompt_learner,
                weight_dtype=weight_dtype,
            )

        save_json(
            {
                "final_prompt_learner": final_pt,
                "final_npz": final_npz,
                "best_val_loss": best_val_loss,
                "final_visualization": final_manifest,
                "history": history,
            },
            os.path.join(args.output_dir, "summary.json"),
        )

        logger.info(f"Training complete. Saved final checkpoint: {final_pt}")
        logger.info(f"Training complete. Saved final npz: {final_npz}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
