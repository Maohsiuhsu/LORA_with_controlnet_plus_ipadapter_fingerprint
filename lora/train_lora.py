#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import math
import json
import argparse
import random
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image, ImageOps, ImageDraw
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import set_seed

from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import StableDiffusionPipeline, DDPMScheduler, DPMSolverMultistepScheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers, convert_unet_state_dict_to_peft
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

try:
    from safetensors.torch import load_file as safe_load_file
    SAFETENSORS_AVAILABLE = True
except Exception:
    safe_load_file = None
    SAFETENSORS_AVAILABLE = False


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# Directories containing derived/QC artifacts that must not be used as LoRA targets.
# The training target should be the raw grayscale patch image only.
DERIVED_IMAGE_DIR_NAMES = {"mask", "enh", "control", "meta", "caption"}


def is_derived_or_qc_image_path(path: Path, root_dir: Path) -> bool:
    """Return True for mask/enh/control/QC artifacts inside a dataset tree.

    This prevents accidental training on derived images if train_data_dir is
    pointed at an extraction root instead of the flat lora split folder.
    """
    try:
        parts = [x.lower() for x in path.relative_to(root_dir).parts]
    except Exception:
        parts = [x.lower() for x in path.parts]
    return any(part in DERIVED_IMAGE_DIR_NAMES for part in parts)

TYPE_TO_DEFAULT_PROMPT = {
    "palm": "device_unknown, device unknown scanner style, device unknown sensor appearance, palm capture, small grayscale fingerprint ridge patch, ridge-valley texture, monochrome scanner noise",
    "roll": "device_unknown, device unknown scanner style, device unknown sensor appearance, roll capture, small grayscale fingerprint ridge patch, ridge-valley texture, monochrome scanner noise",
    "plain": "device_unknown, device unknown scanner style, device unknown sensor appearance, plain capture, small grayscale fingerprint ridge patch, ridge-valley texture, monochrome scanner noise",
    "slap": "device_unknown, device unknown scanner style, device unknown sensor appearance, slap capture, small grayscale fingerprint ridge patch, ridge-valley texture, monochrome scanner noise",
    "generic": "device_unknown, device unknown scanner style, device unknown sensor appearance, unknown capture, small grayscale fingerprint ridge patch, ridge-valley texture, monochrome scanner noise",
    "aggregate": "device_unknown, device unknown scanner style, device unknown sensor appearance, unknown capture, small grayscale fingerprint ridge patch, ridge-valley texture, monochrome scanner noise",
}


def cast_trainable_params_to_fp32(params):
    n_cast = 0
    for p in params:
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
            n_cast += 1
    return n_cast


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def infer_weight_dtype(mixed_precision: str):
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16":
        return torch.bfloat16
    return torch.float32


def sanitize_filename(text: str, max_len: int = 80) -> str:
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "prompt"
    return text[:max_len]


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def maybe_unwrap(model, accelerator: Accelerator):
    try:
        return accelerator.unwrap_model(model)
    except Exception:
        return model


def get_trainable_params(unet, text_encoder=None, train_text_encoder: bool = False):
    params = [p for p in unet.parameters() if p.requires_grad]
    if train_text_encoder and text_encoder is not None:
        params += [p for p in text_encoder.parameters() if p.requires_grad]
    return params


def summarize_param_dtypes(params):
    stats = {}
    for p in params:
        key = str(p.dtype)
        stats[key] = stats.get(key, 0) + 1
    return stats


def infer_dataset_type_from_path(path: str) -> str:
    lower = path.lower()
    if "allinone" in lower or "aggregate" in lower or "device_type" in lower:
        return "aggregate"
    for t in ["palm", "roll", "plain", "slap"]:
        if f"/{t}/" in lower or lower.endswith(f"/{t}") or f"_{t}_" in lower:
            return t
    return "aggregate"


def collect_unique_captions(root_dir: str, limit: int = 8) -> List[str]:
    captions = []
    seen = set()
    root = Path(root_dir)
    if not root.exists():
        return captions

    # Prefer metadata.jsonl captions when present.
    jsonl_files = sorted(root.rglob("metadata.jsonl"))
    for meta_file in jsonl_files:
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    cap = str(obj.get("text", "")).strip()
                    if not cap or cap in seen:
                        continue
                    seen.add(cap)
                    captions.append(cap)
                    if len(captions) >= limit:
                        return captions
        except Exception:
            pass

    if len(captions) >= limit:
        return captions

    for txt in sorted(root.rglob("*.txt")):
        try:
            cap = txt.read_text(encoding="utf-8").splitlines()[0].strip()
        except Exception:
            continue
        if not cap or cap in seen:
            continue
        seen.add(cap)
        captions.append(cap)
        if len(captions) >= limit:
            break
    return captions


def count_caption_files(root_dir: str):
    root = Path(root_dir)
    total_images = 0
    caption_images = 0
    empty_caption = 0
    if not root.exists():
        return {"total_images": 0, "caption_images": 0, "empty_caption": 0, "metadata_jsonl_files": 0}

    meta_map = {}
    meta_files = sorted(root.rglob("metadata.jsonl"))
    for meta_file in meta_files:
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    file_name = str(obj.get("file_name", "")).strip()
                    text = str(obj.get("text", "")).strip()
                    if file_name and text:
                        meta_map[file_name] = text
                        meta_map[Path(file_name).name] = text
        except Exception:
            pass

    for p in sorted(root.rglob("*")):
        if not p.is_file() or not is_image_file(p):
            continue
        total_images += 1
        rel_key = str(p.relative_to(root)).replace(os.sep, "/")
        caption = meta_map.get(rel_key) or meta_map.get(p.name, "")
        txt = p.with_suffix(".txt")
        if txt.exists():
            try:
                first = txt.read_text(encoding="utf-8").splitlines()[0].strip()
            except Exception:
                first = ""
            caption = caption or first
        if caption:
            caption_images += 1
        else:
            empty_caption += 1
    return {"total_images": total_images, "caption_images": caption_images, "empty_caption": empty_caption, "metadata_jsonl_files": len(meta_files)}


def load_caption_lookup(root_dir: str) -> Dict[str, str]:
    root = Path(root_dir)
    lookup: Dict[str, str] = {}
    if not root.exists():
        return lookup

    for meta_file in sorted(root.rglob("metadata.jsonl")):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    file_name = str(obj.get("file_name", "")).strip()
                    text = str(obj.get("text", "")).strip()
                    if not file_name or not text:
                        continue
                    lookup[file_name.replace("\\", "/")] = text
                    lookup[Path(file_name).name] = text
        except Exception:
            continue

    return lookup


def normalize_token(text: str, fallback: str = "unknown") -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text if text else fallback


def sample_group_key(sample: Dict[str, str], mode: str = "device") -> str:
    mode = (mode or "device").lower()
    if mode == "none":
        return "all"
    if mode == "capture":
        return normalize_token(sample.get("capture", "unknown"))
    if mode == "condition":
        return f"{normalize_token(sample.get('capture', 'unknown'))}/{normalize_token(sample.get('device', 'unknown'))}"
    return normalize_token(sample.get("device", "unknown"))


def infer_labels_from_path_and_caption(image_path: str, root_dir: Path, caption: str = "") -> Tuple[str, str]:
    """Infer capture/device labels for balancing and validation breakdown.

    Priority: caption device token -> lora split filename safe_rel -> nested path.
    The lora split builder names files like 000001_sid_plain__m_original.png,
    so flat train/val folders still retain condition metadata.
    """
    p = Path(image_path)
    caption = caption or ""
    capture = "unknown"
    device = "unknown"

    m = re.search(r"device[_\s:-]+([A-Za-z0-9\-]+)", caption, flags=re.I)
    if m:
        device = normalize_token(m.group(1))

    stem = p.stem.lower()
    m = re.search(r"(?:^|_)(palm|roll|plain|slap)__([a-z0-9]+)(?:_|$)", stem)
    if m:
        capture = normalize_token(m.group(1))
        if device == "unknown":
            device = normalize_token(m.group(2))

    if capture == "unknown" or device == "unknown":
        try:
            rel_parts = p.relative_to(root_dir).parts
        except Exception:
            rel_parts = p.parts
        # Nested extraction output: <capture>/<device>/img/*.png
        for i, part in enumerate(rel_parts):
            tok = normalize_token(part)
            if tok in {"palm", "roll", "plain", "slap"}:
                capture = tok
                if i + 1 < len(rel_parts):
                    nxt = normalize_token(rel_parts[i + 1])
                    if nxt not in {"img", "caption", "meta", "train", "val"} and device == "unknown":
                        device = nxt
                break

    if capture == "unknown":
        m = re.search(r"_(palm|roll|plain|slap)(?:_|$)", stem)
        if m:
            capture = normalize_token(m.group(1))
    if device == "unknown":
        # Common original patch stem pattern: subject_device_capture_bal00000.
        m = re.search(r"_([a-z0-9]+)_(palm|roll|plain|slap)(?:_|$)", stem)
        if m:
            device = normalize_token(m.group(1))
            if capture == "unknown":
                capture = normalize_token(m.group(2))
    return capture, device


def make_weighted_sampler(dataset: "FingerprintPatchDataset", group_mode: str):
    if group_mode == "none":
        return None
    counts = Counter(sample_group_key(s, group_mode) for s in dataset.samples)
    if len(counts) <= 1:
        return None
    weights = [1.0 / max(1, counts[sample_group_key(s, group_mode)]) for s in dataset.samples]
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(weights), replacement=True)


def build_group_mapping(dataset: "FingerprintPatchDataset", group_mode: str) -> Tuple[Dict[str, int], List[str]]:
    group_names = sorted({sample_group_key(s, group_mode) for s in dataset.samples})
    return {name: i for i, name in enumerate(group_names)}, group_names


def build_device_sample_prompts(dataset: "FingerprintPatchDataset", max_prompts: int = 8) -> List[str]:
    """Backward-compatible monitor prompts: one prompt per device."""
    by_device = defaultdict(list)
    for s in dataset.samples:
        dev = normalize_token(s.get("device", "unknown"))
        cap = s.get("caption", "")
        if cap:
            by_device[dev].append(cap)
    prompts = []
    for dev in sorted(by_device.keys()):
        candidates = sorted(set(by_device[dev]), key=lambda x: (len(x), x))
        prompts.append(candidates[0])
        if len(prompts) >= max_prompts:
            break
    return prompts


def build_condition_sample_prompts(dataset: "FingerprintPatchDataset", max_prompts: int = 64) -> List[str]:
    """Monitor prompts for the target axis: capture/type x device.

    This is preferred for aggregate SD302 LoRA because one device can appear
    under multiple capture types. Device-only monitoring hides failures such as
    plain/m working while roll/m or slap/m fail.
    """
    by_condition = defaultdict(list)
    for s in dataset.samples:
        cond = sample_group_key(s, "condition")
        cap = s.get("caption", "")
        if cap:
            by_condition[cond].append(cap)
    prompts = []
    for cond in sorted(by_condition.keys()):
        candidates = sorted(set(by_condition[cond]), key=lambda x: (len(x), x))
        prompts.append(candidates[0])
        if len(prompts) >= max_prompts:
            break
    return prompts


def dataset_qc_summary(dataset: "FingerprintPatchDataset") -> Dict:
    device_counts = Counter(sample_group_key(s, "device") for s in dataset.samples)
    condition_counts = Counter(sample_group_key(s, "condition") for s in dataset.samples)
    empty_caption = sum(1 for s in dataset.samples if not s.get("caption", ""))
    unknown_condition = sum(
        1 for s in dataset.samples
        if normalize_token(s.get("capture", "unknown")) == "unknown" or normalize_token(s.get("device", "unknown")) == "unknown"
    )
    return {
        "n_samples": len(dataset.samples),
        "n_empty_caption": empty_caption,
        "n_unknown_condition": unknown_condition,
        "device_counts": dict(sorted(device_counts.items())),
        "condition_counts": dict(sorted(condition_counts.items())),
    }


def validate_dataset_or_raise(dataset: "FingerprintPatchDataset", split_name: str, fail_on_empty_caption: bool = False, fail_on_unknown_condition: bool = False):
    """Hard-fail dataset mistakes that silently destroy device/capture conditioning."""
    if fail_on_empty_caption:
        bad = [s for s in dataset.samples if not str(s.get("caption", "")).strip()]
        if bad:
            examples = [Path(s["image_path"]).name for s in bad[:8]]
            raise ValueError(
                f"{split_name}: found {len(bad)} samples with empty caption. "
                f"Examples: {examples}. Disable --fail_on_empty_caption only for generic non-device training."
            )

    if fail_on_unknown_condition:
        bad = [
            s for s in dataset.samples
            if normalize_token(s.get("capture", "unknown")) == "unknown" or normalize_token(s.get("device", "unknown")) == "unknown"
        ]
        if bad:
            examples = [
                {
                    "file": Path(s["image_path"]).name,
                    "capture": s.get("capture", "unknown"),
                    "device": s.get("device", "unknown"),
                    "caption": s.get("caption", "")[:120],
                }
                for s in bad[:5]
            ]
            raise ValueError(
                f"{split_name}: found {len(bad)} samples with unknown capture/device. "
                f"Examples: {examples}. Check metadata.jsonl, filename pattern, or split layout."
            )


class FingerprintPatchDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        size: int = 88,
        caption_dropout: float = 0.0,
        require_txt: bool = True,
        default_caption: str = "",
        enforce_default_caption: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.size = size
        self.caption_dropout = caption_dropout
        self.require_txt = require_txt
        self.default_caption = default_caption.strip()
        self.enforce_default_caption = enforce_default_caption
        self.samples: List[Dict[str, str]] = []
        self.caption_lookup = load_caption_lookup(str(self.root_dir))
        self.group_mode = "device"
        self.group_to_index: Dict[str, int] = {"all": 0}

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset dir not found: {root_dir}")

        for p in sorted(self.root_dir.rglob("*")):
            if not p.is_file() or not is_image_file(p):
                continue
            if is_derived_or_qc_image_path(p, self.root_dir):
                continue

            rel_key = str(p.relative_to(self.root_dir)).replace(os.sep, "/")
            txt_path = ""
            has_caption_ref = rel_key in self.caption_lookup or p.name in self.caption_lookup
            if not has_caption_ref:
                txt_flat = p.with_suffix(".txt")
                if txt_flat.exists():
                    txt_path = str(txt_flat)
                    has_caption_ref = True
                else:
                    parent = p.parent
                    if parent.name == "img":
                        caption_dir = parent.parent / "caption"
                        txt_nested = (caption_dir / p.name).with_suffix(".txt")
                        if txt_nested.exists():
                            txt_path = str(txt_nested)
                            has_caption_ref = True

            if require_txt and (not has_caption_ref) and (not self.default_caption):
                continue

            sample = {"image_path": str(p), "txt_path": txt_path, "caption_key": rel_key}
            caption = self.resolve_caption(sample)
            capture, device = infer_labels_from_path_and_caption(str(p), self.root_dir, caption)
            sample.update({
                "caption": caption,
                "capture": capture,
                "device": device,
                "condition": f"{capture}/{device}",
            })
            self.samples.append(sample)

        if len(self.samples) == 0:
            raise ValueError(f"No valid image-text pairs found under: {root_dir}")

        self.resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC

    def resolve_caption(self, item: Dict[str, str]) -> str:
        txt_path = item.get("txt_path", "")
        caption_key = item.get("caption_key", "")
        caption = ""
        if caption_key:
            caption = self.caption_lookup.get(caption_key.replace("\\", "/"), "") or self.caption_lookup.get(Path(caption_key).name, "")
        if txt_path and os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                first = f.readline().strip()
                if first:
                    caption = first
        if self.enforce_default_caption:
            caption = self.default_caption
        elif not caption and self.default_caption:
            caption = self.default_caption
        return caption

    def set_group_index_mapping(self, group_mode: str, group_to_index: Dict[str, int]):
        self.group_mode = group_mode
        self.group_to_index = dict(group_to_index) if group_to_index else {"all": 0}

    def group_counts(self, group_mode: str) -> Counter:
        return Counter(sample_group_key(s, group_mode) for s in self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_path = item["image_path"]

        pil = Image.open(img_path).convert("L").resize((self.size, self.size), self.resample)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = np.stack([arr, arr, arr], axis=0)
        image = torch.from_numpy(arr)
        image = image * 2.0 - 1.0

        caption = item.get("caption", "")
        if self.caption_dropout > 0 and random.random() < self.caption_dropout:
            caption = self.default_caption if self.default_caption else ""

        group_name = sample_group_key(item, self.group_mode)
        group_index = self.group_to_index.get(group_name, 0)

        return {
            "pixel_values": image,
            "caption": caption,
            "image_path": img_path,
            "device": item.get("device", "unknown"),
            "capture": item.get("capture", "unknown"),
            "condition": item.get("condition", "unknown/unknown"),
            "group_index": torch.tensor(group_index, dtype=torch.long),
        }


def tokenize_captions(captions, tokenizer, max_length):
    return tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def build_lr_scheduler(optimizer, args):
    if args.lr_scheduler == "constant":
        def lr_lambda(current_step):
            if current_step < args.lr_warmup_steps:
                return float(current_step) / float(max(1, args.lr_warmup_steps))
            return 1.0
    else:
        def lr_lambda(current_step):
            if current_step < args.lr_warmup_steps:
                return float(current_step) / float(max(1, args.lr_warmup_steps))
            progress = float(current_step - args.lr_warmup_steps) / float(
                max(1, args.max_train_steps - args.lr_warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_lora_weight_path(stage1_lora_path: str) -> str:
    if os.path.isdir(stage1_lora_path):
        candidate = os.path.join(stage1_lora_path, "pytorch_lora_weights.safetensors")
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(f"No pytorch_lora_weights.safetensors found in folder: {stage1_lora_path}")
    if os.path.isfile(stage1_lora_path):
        return stage1_lora_path
    raise FileNotFoundError(f"stage1_lora_path not found: {stage1_lora_path}")


def load_raw_lora_state_dict(weight_path: str):
    ext = os.path.splitext(weight_path)[1].lower()
    if ext == ".safetensors":
        if not SAFETENSORS_AVAILABLE:
            raise ImportError("safetensors is required to load .safetensors. Please install safetensors.")
        return safe_load_file(weight_path)
    return torch.load(weight_path, map_location="cpu")


def extract_unet_lora_state_dict(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    unet_state_dict = {}
    for k, v in raw_state_dict.items():
        if not isinstance(k, str):
            continue
        new_k = k.replace("unet.", "", 1) if k.startswith("unet.") else k
        if "lora" in new_k.lower():
            unet_state_dict[new_k] = v
    if len(unet_state_dict) == 0:
        sample_keys = list(raw_state_dict.keys())[:30]
        raise ValueError(f"Could not extract UNet LoRA weights from checkpoint. Sample keys: {sample_keys}")
    return unet_state_dict


def get_active_adapter_name(unet) -> str:
    peft_config = getattr(unet, "peft_config", None)
    if peft_config is None:
        raise RuntimeError("UNet has no peft_config. LoRA may not have been attached correctly.")
    if isinstance(peft_config, dict) and len(peft_config) > 0:
        return list(peft_config.keys())[0]
    raise RuntimeError("UNet peft_config is empty. LoRA may not have been attached correctly.")


def attach_and_load_stage1_lora(unet, args, accelerator: Accelerator):
    """Attach a trainable UNet LoRA.

    If --stage1_lora_path is provided, this continues from that LoRA.
    If it is omitted or empty, this trains a fresh small-patch LoRA directly
    from the pretrained base model, which is the intended mode when the small
    fingerprint patch LoRA is used as stage1.
    """
    unet_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha if args.lora_alpha > 0 else args.rank,
        init_lora_weights="gaussian",
        target_modules=args.target_modules,
    )
    unet.add_adapter(unet_lora_config)

    stage1_path = (args.stage1_lora_path or "").strip()
    if stage1_path:
        weight_path = resolve_lora_weight_path(stage1_path)
        if accelerator.is_main_process:
            print(f"[info] loading previous LoRA from: {weight_path}")

        raw_state_dict = load_raw_lora_state_dict(weight_path)
        unet_state_dict = extract_unet_lora_state_dict(raw_state_dict)
        peft_state_dict = convert_unet_state_dict_to_peft(unet_state_dict)

        adapter_name = get_active_adapter_name(unet)
        incompatible_keys = set_peft_model_state_dict(unet, peft_state_dict, adapter_name=adapter_name)

        if accelerator.is_main_process and incompatible_keys is not None:
            unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
            missing_keys = getattr(incompatible_keys, "missing_keys", None)
            if unexpected_keys:
                print(f"[warn] unexpected keys (first 10): {unexpected_keys[:10]}")
            if missing_keys:
                print(f"[warn] missing keys (first 10): {missing_keys[:10]}")
    else:
        if accelerator.is_main_process:
            print("[info] no --stage1_lora_path provided; training a fresh device-style LoRA from the base model")

    # Freeze everything except LoRA/adapter tensors.
    unet.requires_grad_(False)
    trainable_names = []
    for name, param in unet.named_parameters():
        lower_name = name.lower()
        if ("lora" in lower_name) or ("adapter" in lower_name):
            param.requires_grad = True
            trainable_names.append(name)
        else:
            param.requires_grad = False

    if len(trainable_names) == 0:
        raise RuntimeError("No trainable LoRA parameters were found. Check rank/target_modules/diffusers+peft versions.")

    if accelerator.is_main_process:
        print(f"[info] trainable UNet LoRA param tensors = {len(trainable_names)}")

    try:
        cast_training_params(unet, dtype=torch.float32)
    except Exception:
        try:
            cast_training_params([unet], dtype=torch.float32)
        except Exception:
            pass

def save_lora_weights_compat(unet, save_dir: str, accelerator: Accelerator, extra: Optional[dict] = None):
    ensure_dir(save_dir)
    unwrapped_unet = maybe_unwrap(unet, accelerator)
    adapter_name = get_active_adapter_name(unwrapped_unet)
    unet_lora_state_dict = get_peft_model_state_dict(unwrapped_unet, adapter_name=adapter_name)
    unet_lora_state_dict = {k: v.detach().float().cpu() for k, v in unet_lora_state_dict.items()}
    unet_lora_state_dict = convert_state_dict_to_diffusers(unet_lora_state_dict)
    StableDiffusionPipeline.save_lora_weights(save_directory=save_dir, unet_lora_layers=unet_lora_state_dict, safe_serialization=True)
    if extra is not None:
        save_json(extra, os.path.join(save_dir, "meta.json"))


def compute_batch_loss(batch, vae, unet, text_encoder, tokenizer, noise_scheduler, accelerator: Accelerator, weight_dtype: torch.dtype, train_text_encoder: bool = False, return_per_sample: bool = False):
    pixel_values = batch["pixel_values"].to(accelerator.device, dtype=torch.float32, non_blocking=True)
    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
    latents = latents.to(dtype=weight_dtype)
    noise = torch.randn_like(latents)
    bsz = latents.shape[0]
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device, dtype=torch.long)
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

    tokenized = tokenize_captions(batch["caption"], tokenizer=tokenizer, max_length=tokenizer.model_max_length)
    input_ids = tokenized.input_ids.to(accelerator.device, non_blocking=True)

    with accelerator.autocast():
        if train_text_encoder:
            encoder_hidden_states = text_encoder(input_ids)[0]
        else:
            with torch.no_grad():
                encoder_hidden_states = text_encoder(input_ids)[0]

        model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample
        per_sample = F.mse_loss(model_pred.float(), noise.float(), reduction="none")
        per_sample = per_sample.flatten(1).mean(dim=1)
        if return_per_sample:
            return per_sample
        return per_sample.mean()


@torch.no_grad()
def run_validation(
    val_dataloader,
    vae,
    unet,
    text_encoder,
    tokenizer,
    noise_scheduler,
    accelerator: Accelerator,
    weight_dtype: torch.dtype,
    max_val_batches: Optional[int] = None,
    train_text_encoder: bool = False,
    group_names: Optional[List[str]] = None,
    output_dir: str = "",
    step: Optional[int] = None,
):
    unet.eval()
    if train_text_encoder:
        text_encoder.eval()

    group_names = group_names or ["all"]
    local_stats = torch.zeros((len(group_names), 2), device=accelerator.device, dtype=torch.float64)  # loss_sum, count
    loss_sum = 0.0
    loss_count = 0.0
    progress = tqdm(val_dataloader, disable=not accelerator.is_local_main_process, desc="Validation", leave=False)

    for i, batch in enumerate(progress):
        if max_val_batches is not None and i >= max_val_batches:
            break
        per_sample = compute_batch_loss(batch, vae, unet, text_encoder, tokenizer, noise_scheduler, accelerator, weight_dtype, train_text_encoder, return_per_sample=True)
        gathered = accelerator.gather_for_metrics(per_sample.detach())
        loss_sum += gathered.sum().item()
        loss_count += gathered.numel()

        group_idx = batch.get("group_index", None)
        if group_idx is not None:
            group_idx = group_idx.to(accelerator.device)
            for gi, lv in zip(group_idx.detach().view(-1), per_sample.detach().double().view(-1)):
                g = int(gi.item())
                if 0 <= g < local_stats.shape[0]:
                    local_stats[g, 0] += lv
                    local_stats[g, 1] += 1.0

        mean_so_far = loss_sum / max(1.0, loss_count)
        if accelerator.is_local_main_process:
            progress.set_postfix(val_loss=f"{mean_so_far:.6f}")

    if hasattr(accelerator, "reduce"):
        stats = accelerator.reduce(local_stats, reduction="sum")
    else:
        stats = local_stats

    mean_loss = float(loss_sum / max(1.0, loss_count))
    breakdown = {}
    if accelerator.is_main_process:
        for idx, name in enumerate(group_names):
            cnt = float(stats[idx, 1].item())
            if cnt > 0:
                breakdown[name] = {"loss": float(stats[idx, 0].item() / cnt), "count": int(cnt)}
        if output_dir:
            fname = "validation_breakdown_initial.json" if step is None else f"validation_breakdown_step_{int(step):06d}.json"
            save_json({"step": step, "val_loss": mean_loss, "groups": breakdown}, os.path.join(output_dir, fname))
    return mean_loss, breakdown


def load_sample_prompts(args) -> List[str]:
    prompts: List[str] = []

    if args.sample_prompts_file:
        with open(args.sample_prompts_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(line)

    if args.sample_prompts:
        prompts.extend([p for p in args.sample_prompts if p and p.strip()])

    if not prompts and getattr(args, "_auto_condition_prompts", None):
        prompts.extend(args._auto_condition_prompts)

    if not prompts and getattr(args, "_auto_device_prompts", None):
        prompts.extend(args._auto_device_prompts)

    if not prompts and args.auto_sample_prompts_from_dataset:
        prompts.extend(collect_unique_captions(args.train_data_dir, limit=args.max_auto_sample_prompts))

    if not prompts:
        prompts = [args.default_caption if args.default_caption else TYPE_TO_DEFAULT_PROMPT[args.train_type]]

    deduped, seen = [], set()
    for p in prompts:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped


def make_image_grid(images: List[Image.Image], rows: int, cols: int, pad: int = 4) -> Image.Image:
    if len(images) == 0:
        raise ValueError("No images provided for grid.")
    w, h = images[0].size
    grid_w = cols * w + pad * (cols - 1)
    grid_h = rows * h + pad * (rows - 1)
    grid = Image.new("RGB", (grid_w, grid_h), color=(255, 255, 255))
    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        x = c * (w + pad)
        y = r * (h + pad)
        grid.paste(img.convert("RGB"), (x, y))
    return grid


def annotate_image(img: Image.Image, text: str) -> Image.Image:
    canvas = ImageOps.expand(img.convert("RGB"), border=(0, 18, 0, 0), fill=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, img.height + 2), text, fill=(0, 0, 0))
    return canvas


@torch.no_grad()
def generate_monitor_samples(args, accelerator: Accelerator, vae, unet, text_encoder, tokenizer, sample_scheduler_config, weight_dtype: torch.dtype, step: int, stage_tag: str, val_loss: Optional[float] = None, train_loss: Optional[float] = None):
    if (not args.enable_samples) or (not accelerator.is_main_process):
        return None

    sample_prompts = load_sample_prompts(args)
    sample_dir = os.path.join(args.output_dir, "samples", f"step_{step:06d}_{stage_tag}")
    ensure_dir(sample_dir)

    unwrapped_unet = maybe_unwrap(unet, accelerator)
    unwrapped_text_encoder = maybe_unwrap(text_encoder, accelerator)
    prev_unet_mode = unwrapped_unet.training
    prev_te_mode = unwrapped_text_encoder.training
    unwrapped_unet.eval()
    unwrapped_text_encoder.eval()

    sample_scheduler = DPMSolverMultistepScheduler.from_config(sample_scheduler_config)
    sample_pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=unwrapped_text_encoder,
        tokenizer=tokenizer,
        unet=unwrapped_unet,
        scheduler=sample_scheduler,
        safety_checker=None,
        feature_extractor=None,
        image_encoder=None,
        requires_safety_checker=False,
    )
    sample_pipe = sample_pipe.to(accelerator.device)
    sample_pipe.set_progress_bar_config(disable=True)

    all_images: List[Image.Image] = []
    image_records: List[dict] = []
    prompt_records: List[dict] = []

    sample_h = args.sample_height if args.sample_height > 0 else args.resolution
    sample_w = args.sample_width if args.sample_width > 0 else args.resolution
    seed_cursor = args.sample_seed + step * 1000
    autocast_enabled = weight_dtype in (torch.float16, torch.bfloat16)
    autocast_device = "cuda" if accelerator.device.type == "cuda" else "cpu"

    for prompt_idx, prompt in enumerate(sample_prompts):
        prompt_slug = sanitize_filename(prompt, max_len=48)
        seeds_for_prompt, generators = [], []
        for img_idx in range(args.sample_num_images_per_prompt):
            seed_value = seed_cursor + prompt_idx * 100 + img_idx
            seeds_for_prompt.append(seed_value)
            g = torch.Generator(device=accelerator.device).manual_seed(seed_value) if accelerator.device.type == "cuda" else torch.Generator().manual_seed(seed_value)
            generators.append(g)

        with torch.autocast(device_type=autocast_device, enabled=autocast_enabled, dtype=weight_dtype if autocast_enabled else None):
            result = sample_pipe(
                prompt=prompt,
                negative_prompt=args.sample_negative_prompt if args.sample_negative_prompt else None,
                num_inference_steps=args.sample_num_inference_steps,
                guidance_scale=args.sample_guidance_scale,
                num_images_per_prompt=args.sample_num_images_per_prompt,
                height=sample_h,
                width=sample_w,
                generator=generators,
            )

        for img_idx, img in enumerate(result.images):
            seed_value = seeds_for_prompt[img_idx]
            fname = f"p{prompt_idx:02d}_{prompt_slug}_seed{seed_value}.png"
            fpath = os.path.join(sample_dir, fname)
            img.convert("L").save(fpath)
            all_images.append(annotate_image(img, f"p{prompt_idx:02d} s{seed_value}"))
            image_records.append({"prompt_index": prompt_idx, "prompt": prompt, "seed": seed_value, "file": fname})

        prompt_records.append({
            "prompt_index": prompt_idx,
            "prompt": prompt,
            "prompt_slug": prompt_slug,
            "seeds": seeds_for_prompt,
            "num_images": args.sample_num_images_per_prompt,
        })

    grid_path = None
    if all_images:
        cols = min(args.sample_num_images_per_prompt, len(all_images))
        rows = math.ceil(len(all_images) / cols)
        grid = make_image_grid(all_images, rows=rows, cols=cols, pad=4)
        grid_path = os.path.join(sample_dir, f"grid_step_{step:06d}_{stage_tag}.png")
        grid.save(grid_path)

    meta = {
        "step": step,
        "stage_tag": stage_tag,
        "val_loss": None if val_loss is None else float(val_loss),
        "train_loss": None if train_loss is None else float(train_loss),
        "sample_seed_base": int(args.sample_seed),
        "sample_num_inference_steps": int(args.sample_num_inference_steps),
        "sample_guidance_scale": float(args.sample_guidance_scale),
        "sample_height": int(sample_h),
        "sample_width": int(sample_w),
        "sample_negative_prompt": args.sample_negative_prompt,
        "sample_num_images_per_prompt": int(args.sample_num_images_per_prompt),
        "grid_file": None if grid_path is None else os.path.basename(grid_path),
        "prompts": prompt_records,
        "images": image_records,
    }
    save_json(meta, os.path.join(sample_dir, "sample_meta.json"))

    del sample_pipe
    if accelerator.device.type == "cuda":
        torch.cuda.empty_cache()
    unwrapped_unet.train(prev_unet_mode)
    unwrapped_text_encoder.train(prev_te_mode)
    return meta


def parse_args():
    parser = argparse.ArgumentParser(description="Device-style LoRA training for 88x88 SD302 fingerprint patches. Can train fresh stage1 or continue from an existing LoRA.")
    parser.add_argument("--train_data_dir", type=str, required=True)
    parser.add_argument("--val_data_dir", type=str, required=True)
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--stage1_lora_path", type=str, default="", help="Optional. Provide only when continuing from a previous LoRA; omit for fresh small-patch stage1 training.")
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--train_type", type=str, default="aggregate", choices=["auto", "aggregate", "palm", "roll", "plain", "slap", "generic"])
    parser.add_argument("--default_caption", type=str, default="")
    parser.add_argument("--enforce_default_caption", action="store_true")
    parser.add_argument("--allow_aggregate_caption_fallback", action="store_true",
                        help="Allow aggregate runs to fall back to a generic default caption when txt is missing/empty.")
    parser.add_argument("--auto_max_train_steps", action="store_true",
                        help="If set, ensure max_train_steps is at least min_epochs * num_update_steps_per_epoch.")
    parser.add_argument("--min_epochs", type=float, default=2.0,
                        help="Used with --auto_max_train_steps to guarantee enough training coverage.")

    parser.add_argument("--resolution", type=int, default=88)
    parser.add_argument("--caption_dropout", type=float, default=0.0)
    parser.add_argument("--balanced_sampling_group", type=str, default="condition", choices=["none", "device", "capture", "condition"], help="Inverse-frequency weighted training sampler group. Default condition = capture/device.")
    parser.add_argument("--val_group_by", type=str, default="condition", choices=["device", "capture", "condition"], help="Validation loss breakdown group. Default condition = capture/device.")
    parser.add_argument("--fail_on_empty_caption", action="store_true", help="Abort if any train/val sample has no caption. Recommended for device-style LoRA.")
    parser.add_argument("--fail_on_unknown_condition", action="store_true", help="Abort if any train/val sample cannot be parsed into capture/device labels.")

    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=0)
    parser.add_argument("--target_modules", nargs="+", default=["to_k", "to_q", "to_v", "to_out.0"])
    parser.add_argument("--train_text_encoder", action="store_true")
    parser.add_argument("--text_encoder_learning_rate", type=float, default=1e-6)

    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--max_train_steps", type=int, default=5000)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["constant", "cosine"])
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    parser.add_argument("--enable_samples", action="store_true")
    parser.add_argument("--sample_prompts", nargs="*", default=[])
    parser.add_argument("--sample_prompts_file", type=str, default="")
    parser.add_argument("--auto_sample_prompts_from_dataset", action="store_true")
    parser.add_argument("--auto_condition_sample_prompts", action=argparse.BooleanOptionalAction, default=True, help="When sampling is enabled and prompts are not supplied, create one monitor prompt per capture/device condition from training captions.")
    parser.add_argument("--auto_device_sample_prompts", action=argparse.BooleanOptionalAction, default=False, help="Deprecated fallback: create one monitor prompt per device instead of per capture/device condition.")
    parser.add_argument("--max_auto_sample_prompts", type=int, default=64)
    parser.add_argument("--sample_negative_prompt", type=str, default="full finger, full hand, nail, skin, face, object, background, text, letters, numbers, watermark, color image, border, checkerboard, grid, oversmoothed, blurry")
    parser.add_argument("--sample_seed", type=int, default=1234)
    parser.add_argument("--sample_num_inference_steps", type=int, default=30)
    parser.add_argument("--sample_guidance_scale", type=float, default=4.0)
    parser.add_argument("--sample_num_images_per_prompt", type=int, default=4)
    parser.add_argument("--sample_height", type=int, default=0)
    parser.add_argument("--sample_width", type=int, default=0)
    parser.add_argument("--add_device_tokens", action="store_true",
                        help="Deprecated/disabled in this type-device LoRA script. Use ordinary caption text such as device_m instead.")
    parser.add_argument("--device_tokens_file", type=str, default="",
                        help="Deprecated; kept only for CLI compatibility.")
    parser.add_argument("--auto_add_device_tokens", action="store_true",
                        help="Deprecated/disabled in this type-device LoRA script.")
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision=args.mixed_precision)
    ensure_dir(args.output_dir)
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.train_type == "auto":
        args.train_type = infer_dataset_type_from_path(args.train_data_dir)

    if not args.default_caption:
        # For aggregate runs, prefer per-sample txt captions. Only set a fallback caption when the user
        # explicitly allows it. This prevents silently collapsing to an over-generic prompt.
        if args.train_type == "aggregate" and not args.allow_aggregate_caption_fallback and not args.enforce_default_caption:
            args.default_caption = ""
        else:
            args.default_caption = TYPE_TO_DEFAULT_PROMPT[args.train_type]

    train_caption_stats = count_caption_files(args.train_data_dir)
    val_caption_stats = count_caption_files(args.val_data_dir)

    if accelerator.is_main_process:
        save_json(vars(args), os.path.join(args.output_dir, "train_args.json"))
        print(f"[info] num_processes = {accelerator.num_processes}")
        print(f"[info] device = {accelerator.device}")
        print(f"[info] train_type = {args.train_type}")
        print(f"[info] default_caption = {args.default_caption}")
        print(f"[info] allow_aggregate_caption_fallback = {args.allow_aggregate_caption_fallback}")
        print(f"[info] rank = {args.rank}")
        print(f"[info] mixed_precision = {args.mixed_precision}")
        print(f"[info] train caption stats = {train_caption_stats}")
        print(f"[info] val caption stats   = {val_caption_stats}")
        if args.enable_samples:
            print("[info] sample prompts will be resolved after dataset labels are loaded")

    weight_dtype = infer_weight_dtype(args.mixed_precision)

    pipe = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=weight_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )

    tokenizer: CLIPTokenizer = pipe.tokenizer
    text_encoder: CLIPTextModel = pipe.text_encoder
    vae = pipe.vae
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    sample_scheduler_config = pipe.scheduler.config
    del pipe

    # Custom tokenizer/device-token training is intentionally disabled here.
    # This script saves a UNet LoRA. Tokenizer/text-encoder embeddings are not
    # bundled into pytorch_lora_weights.safetensors, so custom tokens often work
    # during training but fail or drift at inference. Use plain text captions such
    # as "device_m, device m style, plain capture" instead.
    if args.add_device_tokens or args.auto_add_device_tokens or args.device_tokens_file:
        if accelerator.is_main_process:
            print("[warn] --add_device_tokens/--auto_add_device_tokens are disabled in this script; using ordinary caption text only")
        args.add_device_tokens = False
        args.auto_add_device_tokens = False
        args.device_tokens_file = ""

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    vae.eval()
    if not args.train_text_encoder:
        text_encoder.eval()

    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)

    attach_and_load_stage1_lora(unet, args, accelerator)

    if args.train_text_encoder:
        text_encoder.requires_grad_(True)
        text_encoder.train()

    if args.mixed_precision == "fp16":
        n_cast = cast_trainable_params_to_fp32(p for p in unet.parameters() if p.requires_grad)
        if args.train_text_encoder:
            n_cast += cast_trainable_params_to_fp32(p for p in text_encoder.parameters() if p.requires_grad)
        if accelerator.is_main_process:
            print(f"[info] cast trainable parameter tensors to fp32 for fp16 training: {n_cast}")

    unet_params_to_optimize = [p for p in unet.parameters() if p.requires_grad]
    text_encoder_params_to_optimize = []
    if args.train_text_encoder and text_encoder is not None:
        text_encoder_params_to_optimize = [p for p in text_encoder.parameters() if p.requires_grad]

    params_to_optimize = unet_params_to_optimize + text_encoder_params_to_optimize
    if len(params_to_optimize) == 0:
        raise RuntimeError("No trainable parameters found after loading stage1 LoRA.")
    if accelerator.is_main_process:
        print(f"[info] trainable unet params         = {sum(p.numel() for p in unet_params_to_optimize)}")
        print(f"[info] trainable text encoder params = {sum(p.numel() for p in text_encoder_params_to_optimize)}")
        print(f"[info] trainable params total       = {sum(p.numel() for p in params_to_optimize)}")

    optimizer_param_groups = [{"params": unet_params_to_optimize, "lr": args.learning_rate, "weight_decay": args.weight_decay}]
    if text_encoder_params_to_optimize:
        optimizer_param_groups.append({"params": text_encoder_params_to_optimize, "lr": args.text_encoder_learning_rate, "weight_decay": args.weight_decay})

    optimizer = torch.optim.AdamW(optimizer_param_groups)

    require_txt_for_dataset = True
    if args.train_type == "aggregate" and (not args.allow_aggregate_caption_fallback) and (not args.enforce_default_caption):
        require_txt_for_dataset = True

    train_dataset = FingerprintPatchDataset(
        root_dir=args.train_data_dir,
        size=args.resolution,
        caption_dropout=args.caption_dropout,
        require_txt=require_txt_for_dataset,
        default_caption=args.default_caption,
        enforce_default_caption=args.enforce_default_caption,
    )
    val_dataset = FingerprintPatchDataset(
        root_dir=args.val_data_dir,
        size=args.resolution,
        caption_dropout=0.0,
        require_txt=require_txt_for_dataset,
        default_caption=args.default_caption,
        enforce_default_caption=args.enforce_default_caption,
    )

    validate_dataset_or_raise(
        train_dataset,
        "train",
        fail_on_empty_caption=args.fail_on_empty_caption,
        fail_on_unknown_condition=args.fail_on_unknown_condition,
    )
    validate_dataset_or_raise(
        val_dataset,
        "val",
        fail_on_empty_caption=args.fail_on_empty_caption,
        fail_on_unknown_condition=args.fail_on_unknown_condition,
    )

    val_group_to_index, val_group_names = build_group_mapping(val_dataset, args.val_group_by)
    val_dataset.set_group_index_mapping(args.val_group_by, val_group_to_index)
    train_group_mode = args.balanced_sampling_group if args.balanced_sampling_group != "none" else "none"
    train_group_to_index, train_group_names = build_group_mapping(train_dataset, train_group_mode)
    train_dataset.set_group_index_mapping(train_group_mode, train_group_to_index)

    train_sampler = make_weighted_sampler(train_dataset, args.balanced_sampling_group)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_dataloader = DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False)

    args._auto_condition_prompts = []
    args._auto_device_prompts = []
    if args.auto_condition_sample_prompts:
        args._auto_condition_prompts = build_condition_sample_prompts(train_dataset, max_prompts=args.max_auto_sample_prompts)
    elif args.auto_device_sample_prompts:
        args._auto_device_prompts = build_device_sample_prompts(train_dataset, max_prompts=args.max_auto_sample_prompts)

    if accelerator.is_main_process:
        dataset_qc = {
            "train": dataset_qc_summary(train_dataset),
            "val": dataset_qc_summary(val_dataset),
            "balanced_sampling_group": args.balanced_sampling_group,
            "train_group_names": train_group_names,
            "val_group_by": args.val_group_by,
            "val_group_names": val_group_names,
            "auto_condition_sample_prompts": args._auto_condition_prompts,
            "auto_device_sample_prompts": args._auto_device_prompts,
        }
        save_json(dataset_qc, os.path.join(args.output_dir, "dataset_qc.json"))
        print(f"[info] train samples = {len(train_dataset)}")
        print(f"[info] val samples   = {len(val_dataset)}")
        print(f"[info] train device counts = {dict(train_dataset.group_counts('device'))}")
        print(f"[info] val device counts   = {dict(val_dataset.group_counts('device'))}")
        print(f"[info] train sampler group = {args.balanced_sampling_group}; weighted_sampler={train_sampler is not None}")
        print(f"[info] validation group    = {args.val_group_by}; groups={val_group_names}")
        if args.enable_samples:
            print(f"[info] sample prompts = {len(load_sample_prompts(args))}")

    if args.train_text_encoder:
        unet, text_encoder, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
            unet, text_encoder, optimizer, train_dataloader, val_dataloader
        )
    else:
        unet, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
            unet, optimizer, train_dataloader, val_dataloader
        )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None or args.max_train_steps <= 0:
        args.max_train_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
    elif args.auto_max_train_steps:
        min_required_steps = math.ceil(max(1.0, args.min_epochs) * num_update_steps_per_epoch)
        if args.max_train_steps < min_required_steps:
            if accelerator.is_main_process:
                print(f"[info] auto_max_train_steps raised max_train_steps from {args.max_train_steps} to {min_required_steps}")
            args.max_train_steps = min_required_steps
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = build_lr_scheduler(optimizer, args)
    lr_scheduler = accelerator.prepare(lr_scheduler)

    if args.mixed_precision == "fp16":
        n_recast = cast_trainable_params_to_fp32(get_trainable_params(unet, text_encoder=text_encoder, train_text_encoder=args.train_text_encoder))
        if accelerator.is_main_process:
            print(f"[post-prepare] recast trainable parameter tensors to fp32: {n_recast}")

    params_to_clip = get_trainable_params(unet, text_encoder=text_encoder, train_text_encoder=args.train_text_encoder)
    if accelerator.is_main_process:
        print(f"[post-prepare] num batches each epoch = {len(train_dataloader)}")
        print(f"[post-prepare] num update steps each epoch = {num_update_steps_per_epoch}")
        print(f"[post-prepare] num train epochs = {args.num_train_epochs}")
        print(f"[post-prepare] max train steps = {args.max_train_steps}")
        print(f"[post-prepare] trainable dtype summary: {summarize_param_dtypes(params_to_clip)}")

    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process, desc="Training")

    global_step = 0
    best_val_loss = float("inf")
    history: List[Dict] = []
    optimizer.zero_grad(set_to_none=True)
    epoch = 0

    accelerator.wait_for_everyone()
    initial_val_loss, initial_val_breakdown = run_validation(
        val_dataloader=val_dataloader,
        vae=vae,
        unet=unet,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        noise_scheduler=noise_scheduler,
        accelerator=accelerator,
        weight_dtype=weight_dtype,
        max_val_batches=(None if args.max_val_batches <= 0 else args.max_val_batches),
        train_text_encoder=args.train_text_encoder,
        group_names=val_group_names,
        output_dir=args.output_dir,
        step=0,
    )
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        best_val_loss = initial_val_loss
        history.append({"step": 0, "val_loss": float(initial_val_loss), "val_loss_by_group": initial_val_breakdown, "tag": "initial"})
        print(f"[init] val_loss = {initial_val_loss:.6f}")

        init_dir = os.path.join(args.output_dir, "initial")
        save_lora_weights_compat(unet, init_dir, accelerator, extra={"step": 0, "val_loss": float(initial_val_loss), "tag": "initial"})

        best_dir = os.path.join(args.output_dir, "best")
        save_lora_weights_compat(unet, best_dir, accelerator, extra={"step": 0, "val_loss": float(initial_val_loss), "tag": "best_initial"})

        if args.enable_samples:
            meta = generate_monitor_samples(args, accelerator, vae, unet, text_encoder, tokenizer, sample_scheduler_config, weight_dtype, 0, "initial", val_loss=initial_val_loss, train_loss=None)
            history[-1]["sample_dir"] = None if meta is None else f"samples/step_{0:06d}_initial"

        save_json(history, os.path.join(args.output_dir, "train_history.json"))

    for epoch in range(args.num_train_epochs):
        unet.train()
        if args.train_text_encoder:
            text_encoder.train()

        for batch in train_dataloader:
            with accelerator.accumulate(unet):
                loss = compute_batch_loss(batch, vae, unet, text_encoder, tokenizer, noise_scheduler, accelerator, weight_dtype, args.train_text_encoder)
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                loss_scalar = accelerator.gather_for_metrics(loss.detach().reshape(1)).mean().item()
                lr_scalar = optimizer.param_groups[0]["lr"]
                if accelerator.is_local_main_process:
                    progress_bar.set_postfix(loss=float(loss_scalar), lr=lr_scalar)

                if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        save_lora_weights_compat(unet, ckpt_dir, accelerator, extra={"step": global_step, "train_loss": float(loss_scalar), "lr": float(lr_scalar)})
                        print(f"\n[checkpoint] saved to: {ckpt_dir}")

                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    accelerator.wait_for_everyone()
                    val_loss, val_breakdown = run_validation(
                        val_dataloader=val_dataloader,
                        vae=vae,
                        unet=unet,
                        text_encoder=text_encoder,
                        tokenizer=tokenizer,
                        noise_scheduler=noise_scheduler,
                        accelerator=accelerator,
                        weight_dtype=weight_dtype,
                        max_val_batches=(None if args.max_val_batches <= 0 else args.max_val_batches),
                        train_text_encoder=args.train_text_encoder,
                        group_names=val_group_names,
                        output_dir=args.output_dir,
                        step=global_step,
                    )
                    accelerator.wait_for_everyone()

                    if accelerator.is_main_process:
                        record = {"step": global_step, "epoch": epoch, "train_loss": float(loss_scalar), "val_loss": float(val_loss), "val_loss_by_group": val_breakdown, "lr": float(lr_scalar)}
                        if args.enable_samples:
                            meta = generate_monitor_samples(args, accelerator, vae, unet, text_encoder, tokenizer, sample_scheduler_config, weight_dtype, global_step, "val", val_loss=val_loss, train_loss=loss_scalar)
                            record["sample_dir"] = None if meta is None else f"samples/step_{global_step:06d}_val"
                        history.append(record)
                        save_json(history, os.path.join(args.output_dir, "train_history.json"))
                        print(f"\n[val] step={global_step} train_loss={loss_scalar:.6f} val_loss={val_loss:.6f}")

                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            best_dir = os.path.join(args.output_dir, "best")
                            save_lora_weights_compat(unet, best_dir, accelerator, extra={"step": global_step, "epoch": epoch, "train_loss": float(loss_scalar), "val_loss": float(val_loss), "lr": float(lr_scalar), "tag": "best"})
                            print(f"[best] updated best checkpoint at step {global_step}, val_loss={val_loss:.6f}")

                        unet.train()
                        if args.train_text_encoder:
                            text_encoder.train()

                if global_step >= args.max_train_steps:
                    break
        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    final_val_loss, final_val_breakdown = run_validation(
        val_dataloader=val_dataloader,
        vae=vae,
        unet=unet,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        noise_scheduler=noise_scheduler,
        accelerator=accelerator,
        weight_dtype=weight_dtype,
        max_val_batches=(None if args.max_val_batches <= 0 else args.max_val_batches),
        train_text_encoder=args.train_text_encoder,
        group_names=val_group_names,
        output_dir=args.output_dir,
        step=global_step,
    )
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        final_record = {"step": global_step, "epoch": epoch, "val_loss": float(final_val_loss), "val_loss_by_group": final_val_breakdown, "tag": "final"}
        if args.enable_samples:
            meta = generate_monitor_samples(args, accelerator, vae, unet, text_encoder, tokenizer, sample_scheduler_config, weight_dtype, global_step, "final", val_loss=final_val_loss, train_loss=None)
            final_record["sample_dir"] = None if meta is None else f"samples/step_{global_step:06d}_final"
        history.append(final_record)
        save_json(history, os.path.join(args.output_dir, "train_history.json"))

        final_dir = os.path.join(args.output_dir, "final")
        save_lora_weights_compat(unet, final_dir, accelerator, extra={"step": global_step, "epoch": epoch, "val_loss": float(final_val_loss), "best_val_loss": float(best_val_loss), "tag": "final"})
        print(f"[done] final weights saved to: {final_dir}")
        print(f"[summary] best_val_loss = {best_val_loss:.6f}")
        print(f"[summary] final_val_loss = {final_val_loss:.6f}")


if __name__ == "__main__":
    main()
