#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create PromptLearner TXT splits from EXTRACTED fingerprint patches using the
existing LoRA subject split.

Main purpose
------------
Use a large extracted / cleaned-extracted patch root as the image source, but
force PromptLearner train/val assignment to follow:

  <lora_split_root>/split_subjects_train.txt
  <lora_split_root>/split_subjects_val.txt

This avoids the leakage pattern caused by per-device random splits:
  - same subject appearing in PromptLearner train and val across devices
  - LoRA validation subjects appearing in PromptLearner train

Output layout
-------------
  <output_root>/<variant>/train/device_Q/img/*.png
  <output_root>/<variant>/train/device_Q/caption/*.txt
  <output_root>/<variant>/val/device_Q/img/*.png
  <output_root>/<variant>/val/device_Q/caption/*.txt

Prompt variants
---------------
A_lora_like:
  device q, optical 500 palm capture, small-area grayscale fingerprint patch || natural acquisition quality

B_device_style:
  device q, device_q, q-device style, optical 500 palm capture, small-area grayscale fingerprint patch || monochrome ridge-valley texture, sensor-captured texture, natural acquisition quality

C_weak_device:
  optical 500 palm capture, small-area grayscale fingerprint patch || monochrome ridge-valley texture, sensor-captured texture, natural acquisition quality

Recommended usage
-----------------
python promptlearner/prepare_splits.py \
  --input_root /path/to/extracted_or_clean_extracted \
  --metadata_jsonl /path/to/extracted_or_clean_extracted/metadata.jsonl \
  --lora_split_root /path/to/lora_dataset_subject_split \
  --output_root outputs/promptlearner_splits \
  --devices all \
  --prompt_variants all \
  --mode symlink \
  --image_dir_name img \
  --exclude_dir_names enh \
  --train_max_patches_per_subject_device 50 \
  --val_max_patches_per_subject_device 30 \
  --train_max_images_per_device 8000 \
  --val_max_images_per_device 1500 \
  --clear_output_root
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CAPTURE_TYPES = {"palm", "roll", "plain", "slap"}

DEVICES = [
    "A", "B", "C", "E", "F", "G", "U", "V",
    "J", "N", "Q",
    "K", "L", "M", "P",
    "R", "S",
]
DEVICE_SET = set(DEVICES)

DEVICE_TO_CAPTURE = {
    "J": "palm", "N": "palm", "Q": "palm",
    "K": "plain", "L": "plain", "M": "plain", "P": "plain",
    "A": "roll", "B": "roll", "C": "roll", "E": "roll", "F": "roll", "G": "roll", "U": "roll", "V": "roll",
    "R": "slap", "S": "slap",
}

TEXT_KEYS = ("text", "caption", "prompt")
FILE_KEYS = ("file_name", "filename", "image", "image_path", "path")
DEVICE_KEYS = ("device", "device_id", "scanner", "scanner_id")
SUBJECT_KEYS = ("subject_id", "subject", "person_id", "identity", "sid")
CAPTURE_KEYS = ("capture_type", "capture", "type")
QUALITY_KEYS = (
    "quality_score", "score", "patch_score", "qc_score", "quality",
    "ridge_quality", "foreground_score", "fg_score",
)

VARIANT_ORDER = ["A_lora_like", "B_device_style", "C_weak_device"]


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_EXTS


def normalize_path_key(x: object) -> str:
    return str(x or "").strip().replace("\\", "/")


def clean_space(s: object) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def clean_join(parts: Sequence[str], sep: str = ", ") -> str:
    out: List[str] = []
    seen = set()
    for p in parts:
        p = re.sub(r"\s+", " ", str(p or "").strip(" ,|"))
        if not p:
            continue
        low = p.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(p)
    return sep.join(out)


def normalize_dir_names(items: Iterable[str]) -> set:
    out = set()
    for x in items or []:
        for y in str(x).split(","):
            y = y.strip().lower()
            if y:
                out.add(y)
    return out


def get_first_str(obj: Optional[dict], keys: Iterable[str]) -> str:
    if not obj:
        return ""
    for k in keys:
        if k in obj and obj[k] is not None:
            s = str(obj[k]).strip()
            if s:
                return s
    return ""


def get_first_float(obj: Optional[dict], keys: Iterable[str]) -> Optional[float]:
    if not obj:
        return None
    for k in keys:
        if k not in obj or obj[k] is None:
            continue
        try:
            return float(obj[k])
        except Exception:
            continue
    return None


def normalize_subject_id(s: object) -> str:
    s = str(s or "").strip()
    if not s:
        return ""
    s = s.replace("\\", "/")
    # If a path is accidentally passed, keep its stem.
    if "/" in s or "." in Path(s).name:
        s = Path(s).stem
    s = re.sub(r"__dup_[0-9a-fA-F]+$", "", s)
    return s.strip()


def parse_devices_arg(value: str) -> List[str]:
    value = str(value or "all").strip()
    if value.lower() in {"", "all", "*"}:
        return list(DEVICES)

    out = []
    for part in re.split(r"[,\s]+", value):
        part = part.strip().upper()
        if not part:
            continue
        d = normalize_device(part)
        if not d:
            raise ValueError(f"Unsupported device: {part}. Valid devices: {DEVICES}")
        if d not in out:
            out.append(d)
    return out


def parse_variants_arg(value: str) -> List[str]:
    value = str(value or "all").strip()
    if value.lower() in {"", "all", "*"}:
        return list(VARIANT_ORDER)

    aliases = {
        "a": "A_lora_like",
        "a_lora_like": "A_lora_like",
        "lora_like": "A_lora_like",
        "b": "B_device_style",
        "b_device_style": "B_device_style",
        "device_style": "B_device_style",
        "c": "C_weak_device",
        "c_weak_device": "C_weak_device",
        "weak_device": "C_weak_device",
    }
    out = []
    for part in re.split(r"[,\s]+", value):
        key = part.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unsupported prompt variant: {part}. Use A,B,C or all.")
        v = aliases[key]
        if v not in out:
            out.append(v)
    return out


def normalize_device(x: object) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip().upper()
    if len(s) == 1 and s in DEVICE_SET:
        return s

    m = re.search(r"\bdevice[_\s:-]*([A-Za-z])\b", s, flags=re.IGNORECASE)
    if m:
        d = m.group(1).upper()
        if d in DEVICE_SET:
            return d
    return None


def save_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def read_subject_file(path: Path) -> Set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Subject file not found: {path}")
    out = set()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = normalize_subject_id(line.strip())
            if s:
                out.add(s)
    return out


# -----------------------------------------------------------------------------
# LoRA split loading
# -----------------------------------------------------------------------------

def find_subject_file(root: Path, candidates: Sequence[str]) -> Path:
    for name in candidates:
        p = root / name
        if p.is_file():
            return p
    hits: List[Path] = []
    for name in candidates:
        hits.extend(root.rglob(name))
    if hits:
        return sorted(hits)[0]
    raise FileNotFoundError(f"Could not find any of {list(candidates)} under {root}")


def load_lora_subject_split(lora_split_root: Path) -> Tuple[Set[str], Set[str], dict]:
    train_file = find_subject_file(lora_split_root, ["split_subjects_train.txt", "subjects_train.txt", "train_subjects.txt"])
    val_file = find_subject_file(lora_split_root, ["split_subjects_val.txt", "subjects_val.txt", "val_subjects.txt"])

    train_subjects = read_subject_file(train_file)
    val_subjects = read_subject_file(val_file)
    overlap = sorted(train_subjects & val_subjects)
    if overlap:
        raise RuntimeError(f"LoRA split itself has train/val subject overlap: {overlap[:20]}")
    if not train_subjects or not val_subjects:
        raise RuntimeError(f"LoRA subject files are empty: train={len(train_subjects)}, val={len(val_subjects)}")

    info = {
        "train_file": str(train_file),
        "val_file": str(val_file),
        "n_train_subjects": len(train_subjects),
        "n_val_subjects": len(val_subjects),
        "n_overlap": len(overlap),
    }
    return train_subjects, val_subjects, info


# -----------------------------------------------------------------------------
# Metadata loading and sample inference
# -----------------------------------------------------------------------------

def load_metadata_records(metadata_jsonl: str) -> Tuple[List[dict], Dict[str, List[dict]]]:
    if not metadata_jsonl:
        return [], defaultdict(list)

    p = Path(metadata_jsonl)
    if not p.is_file():
        raise FileNotFoundError(f"metadata_jsonl not found: {metadata_jsonl}")

    records: List[dict] = []
    lookup: Dict[str, List[dict]] = defaultdict(list)

    with p.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                raise ValueError(f"Failed to parse metadata_jsonl line {line_idx}: {e}") from e

            file_name = get_first_str(obj, FILE_KEYS)
            if not file_name:
                continue

            obj["_jsonl_line"] = line_idx
            obj["_file_name_norm"] = normalize_path_key(file_name)
            records.append(obj)

            key = normalize_path_key(file_name)
            lookup[key].append(obj)
            lookup[Path(key).name].append(obj)
            lookup[Path(key).stem].append(obj)

    return records, lookup


def relative_key(path: Path, input_root: Path) -> str:
    try:
        return normalize_path_key(str(path.relative_to(input_root)))
    except Exception:
        return path.name


def lookup_metadata(path: Path, input_root: Path, metadata_lookup: Dict[str, List[dict]]) -> Optional[dict]:
    if not metadata_lookup:
        return None

    rel = relative_key(path, input_root)
    for key in [rel, path.name, path.stem]:
        candidates = metadata_lookup.get(key, [])
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            basename = path.name
            exact = [c for c in candidates if Path(c.get("_file_name_norm", "")).name == basename]
            if len(exact) == 1:
                return exact[0]
            # Ambiguous basename. Do not guess.
            return None
    return None


def should_scan_image(path: Path, input_root: Path, image_dir_name: str, exclude_dir_names: set) -> Tuple[bool, str]:
    try:
        rel_parts = path.relative_to(input_root).parts
    except Exception:
        rel_parts = path.parts

    all_parts_lower = [p.lower() for p in path.parts]
    rel_parts_lower = [p.lower() for p in rel_parts]

    if any(p in exclude_dir_names for p in all_parts_lower):
        return False, "excluded_dir"

    image_dir_name = (image_dir_name or "").strip().lower()
    if image_dir_name:
        if input_root.name.lower() == image_dir_name:
            return True, "ok"
        if image_dir_name not in rel_parts_lower:
            return False, "not_under_image_dir"

    return True, "ok"


def infer_device_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    for pat in [r"\bdevice\s+([A-Za-z])\b", r"\bdevice[_\s:-]+([A-Za-z])\b"]:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            d = normalize_device(m.group(1))
            if d:
                return d
    return None


def infer_device_from_path(path: Path) -> Optional[str]:
    stem = path.stem
    patterns = [
        r"(?:^|[_\-])device[_\-]?([A-Za-z])(?:[_\-]|$)",
        r"(?:^|[_\-])sd302[a-z]?[_\-]?([A-Za-z])(?:[_\-]|$)",
        r"(?:^|[_\-])(?:palm|plain|roll|slap)__([A-Za-z])(?:[_\-]|$)",
        r"^[0-9]+[_\-]([A-Za-z])[_\-](?:palm|plain|roll|slap)(?:[_\-]|$)",
        r"(?:^|[_\-])([A-Za-z])[_\-](?:palm|plain|roll|slap)(?:[_\-]|$)",
    ]
    for pat in patterns:
        m = re.search(pat, stem, flags=re.IGNORECASE)
        if m:
            d = normalize_device(m.group(1))
            if d:
                return d

    for part in reversed(path.parts):
        m = re.fullmatch(r"device[_\-]?([A-Za-z])", part, flags=re.IGNORECASE)
        if m:
            d = normalize_device(m.group(1))
            if d:
                return d
        d = normalize_device(part)
        if d:
            return d

    return None


def infer_device(path: Path, input_root: Path, meta: Optional[dict]) -> Optional[str]:
    if meta:
        for k in DEVICE_KEYS:
            if k in meta:
                d = normalize_device(meta.get(k))
                if d:
                    return d

        text = get_first_str(meta, TEXT_KEYS)
        d = infer_device_from_text(text)
        if d:
            return d

        file_name = get_first_str(meta, FILE_KEYS)
        if file_name:
            d = infer_device_from_path(Path(file_name))
            if d:
                return d

    return infer_device_from_path(path)


def infer_subject_id(path: Path, meta: Optional[dict], subject_regex: str = "") -> str:
    if subject_regex:
        pat = re.compile(subject_regex)
        for target in [str(path), path.name, path.stem]:
            m = pat.search(target)
            if m:
                return normalize_subject_id(m.group(1))

    if meta:
        s = get_first_str(meta, SUBJECT_KEYS)
        if s:
            return normalize_subject_id(s)

    stem = re.sub(r"__dup_[0-9a-fA-F]+$", "", path.stem)

    # Common: 001234_Q_palm_bal00000 or 001234-q-palm-...
    m = re.match(r"^([A-Za-z0-9]+)[_\-](?:[A-Za-z])[_\-](?:palm|plain|roll|slap)(?:[_\-]|$)", stem, re.I)
    if m:
        return normalize_subject_id(m.group(1))

    # Common: 001234_palm__q_original
    m = re.match(r"^([A-Za-z0-9]+)[_\-](?:palm|plain|roll|slap)__?[A-Za-z](?:[_\-]|$)", stem, re.I)
    if m:
        return normalize_subject_id(m.group(1))

    # Numeric first token.
    m = re.match(r"^(\d+)[_\-]", stem)
    if m:
        return normalize_subject_id(m.group(1))

    # First token fallback.
    m = re.match(r"^([A-Za-z0-9]+)[_\-]", stem)
    if m:
        return normalize_subject_id(m.group(1))

    # Numeric directory fallback.
    for part in reversed(path.parts):
        if re.fullmatch(r"\d{2,}", part):
            return normalize_subject_id(part)

    return normalize_subject_id(stem)


def infer_capture(path: Path, meta: Optional[dict], device: Optional[str] = None) -> str:
    if meta:
        s = get_first_str(meta, CAPTURE_KEYS).lower()
        if s in CAPTURE_TYPES:
            return s

    stem = path.stem.lower()
    for t in ["palm", "roll", "plain", "slap"]:
        if re.search(rf"(?:^|[_\-]){t}(?:[_\-]|$)", stem):
            return t

    for part in path.parts:
        low = part.lower()
        if low in CAPTURE_TYPES:
            return low

    if device and device.upper() in DEVICE_TO_CAPTURE:
        return DEVICE_TO_CAPTURE[device.upper()]

    return "unknown"


def quality_value(meta: Optional[dict]) -> Optional[float]:
    return get_first_float(meta, QUALITY_KEYS)


# -----------------------------------------------------------------------------
# Prompt parsing and variant generation
# -----------------------------------------------------------------------------

def remove_device_token(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"\bdevice\s*[:_\-]?\s*[A-Za-z]\s*,?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdevice_[A-Za-z]\b\s*,?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b[A-Za-z]-device style\b\s*,?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"^(,\s*)+", "", s)
    s = re.sub(r"(,\s*)+$", "", s)
    return s.strip()


def patchify_prompt(text: str, base_phrase: str) -> str:
    s = str(text or "").strip()
    if not s:
        return s
    if base_phrase.lower() in s.lower():
        return s
    target = base_phrase
    if " fingerprint," in s:
        return s.replace(" fingerprint,", f" {target},", 1)
    if s.lower().endswith(" fingerprint"):
        return s[: -len(" fingerprint")] + f" {target}"
    return f"{s}, {target}"


def split_style_around_base(cleaned_caption_without_device: str, base_phrase: str) -> Tuple[str, str]:
    cleaned = str(cleaned_caption_without_device or "").strip(" ,")
    base_phrase = base_phrase.strip()
    if not cleaned:
        return "", ""

    low = cleaned.lower()
    base_low = base_phrase.lower()
    idx = low.find(base_low)
    if idx < 0:
        return cleaned, ""

    before = cleaned[:idx].strip(" ,")
    after = cleaned[idx + len(base_phrase):].strip(" ,")
    return before, after


def normalize_sensor_phrase(sensor_phrase: str, base_phrase: str = "small-area grayscale fingerprint patch") -> str:
    s = clean_space(sensor_phrase).strip(" ,")
    s = re.sub(re.escape(base_phrase), "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bfingerprint\s+patch\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bfingerprint\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" ,")
    return s


def strip_capture_word_from_sensor_phrase(sensor_phrase: str, capture: str) -> str:
    s = clean_space(sensor_phrase).strip(" ,")
    cap = clean_space(capture).lower()
    if cap in CAPTURE_TYPES:
        s = re.sub(rf"\b{re.escape(cap)}\b\s*$", "", s, flags=re.IGNORECASE)
    return clean_space(s).strip(" ,")


def compose_sensor_capture_phrase(sensor_phrase: str, capture: str) -> str:
    cap = clean_space(capture).lower()
    sensor_core = strip_capture_word_from_sensor_phrase(sensor_phrase, cap)
    if cap in CAPTURE_TYPES:
        if sensor_core:
            return f"{sensor_core} {cap} capture"
        return f"{cap} capture"
    if sensor_core:
        return f"{sensor_core} capture"
    return "sensor capture"


def make_caption_text(
    variant: str,
    device: str,
    capture: str,
    original_caption: str,
    base_phrase: str,
    split_marker: bool,
    default_quality: str,
    include_original_quality: bool,
) -> str:
    device_u = device.upper()
    device_l = device.lower()
    capture_l = (capture or DEVICE_TO_CAPTURE.get(device_u, "unknown")).lower()

    patched_original = patchify_prompt(original_caption, base_phrase)
    cleaned_no_device = remove_device_token(patched_original)
    sensor_phrase, quality_phrase = split_style_around_base(cleaned_no_device, base_phrase)
    sensor_phrase = normalize_sensor_phrase(sensor_phrase, base_phrase=base_phrase)
    quality_phrase = quality_phrase.strip(" ,")

    if not sensor_phrase:
        sensor_phrase = "sensor"

    sensor_capture_phrase = compose_sensor_capture_phrase(sensor_phrase, capture_l)

    if include_original_quality and quality_phrase:
        quality = quality_phrase
    else:
        quality = default_quality.strip(" ,")

    acquisition_style = "monochrome ridge-valley texture, sensor-captured texture, natural acquisition quality"

    if variant == "A_lora_like":
        left = clean_join([
            f"device {device_l}",
            sensor_capture_phrase,
            base_phrase,
        ])
        right = clean_join([quality])

    elif variant == "B_device_style":
        left = clean_join([
            f"device {device_l}",
            f"device_{device_l}",
            f"{device_l}-device style",
            sensor_capture_phrase,
            base_phrase,
        ])
        right = clean_join([acquisition_style, quality])

    elif variant == "C_weak_device":
        left = clean_join([
            sensor_capture_phrase,
            base_phrase,
        ])
        right = clean_join([acquisition_style, quality])

    else:
        raise ValueError(f"Unsupported prompt variant: {variant}")

    if split_marker and right:
        return f"{left} || {right}"
    return clean_join([left, right])


# -----------------------------------------------------------------------------
# Sample gathering, LoRA assignment, caps
# -----------------------------------------------------------------------------

def gather_samples(
    input_root: Path,
    metadata_lookup: Dict[str, List[dict]],
    image_dir_name: str,
    exclude_dir_names: set,
    allow_missing_metadata: bool,
    base_phrase: str,
    target_devices: Sequence[str],
    lora_train_subjects: Set[str],
    lora_val_subjects: Set[str],
    subject_regex: str,
    allow_subjects_not_in_lora_split: bool,
) -> Tuple[List[dict], List[dict]]:
    samples: List[dict] = []
    skipped: List[dict] = []
    target_set = set(target_devices)

    for p in sorted(input_root.rglob("*")):
        if not is_image(p):
            continue

        ok, reason = should_scan_image(
            path=p,
            input_root=input_root,
            image_dir_name=image_dir_name,
            exclude_dir_names=exclude_dir_names,
        )
        if not ok:
            skipped.append({"path": str(p), "reason": reason})
            continue

        meta = lookup_metadata(p, input_root, metadata_lookup)
        if meta is None and metadata_lookup and not allow_missing_metadata:
            skipped.append({"path": str(p), "reason": "metadata_not_found_or_ambiguous"})
            continue

        original_caption = get_first_str(meta or {}, TEXT_KEYS)
        if not original_caption and not allow_missing_metadata:
            skipped.append({"path": str(p), "reason": "caption_missing"})
            continue

        device = infer_device(p, input_root, meta)
        if device is None:
            skipped.append({"path": str(p), "reason": "device_not_inferred"})
            continue

        if device not in target_set:
            skipped.append({"path": str(p), "reason": "device_not_selected", "device": device})
            continue

        subject_id = infer_subject_id(p, meta, subject_regex=subject_regex)
        if not subject_id:
            skipped.append({"path": str(p), "reason": "subject_not_inferred", "device": device})
            continue

        if subject_id in lora_train_subjects:
            split = "train"
        elif subject_id in lora_val_subjects:
            split = "val"
        else:
            if allow_subjects_not_in_lora_split:
                skipped.append({"path": str(p), "reason": "subject_not_in_lora_split_allowed_skip", "device": device, "subject_id": subject_id})
                continue
            skipped.append({"path": str(p), "reason": "subject_not_in_lora_split", "device": device, "subject_id": subject_id})
            continue

        capture = infer_capture(p, meta, device=device)
        q = quality_value(meta)

        if not original_caption:
            original_caption = f"device {device.lower()}, {base_phrase}"

        samples.append({
            "path": p,
            "device": device,
            "subject_id": subject_id,
            "split": split,
            "capture": capture,
            "original_caption": original_caption,
            "quality_value": q if q is not None else "",
            "metadata_line": meta.get("_jsonl_line", "") if meta else "",
            "metadata_file_name": meta.get("_file_name_norm", "") if meta else "",
        })

    return samples, skipped


def sample_sort_key_for_cap(s: dict, rng: random.Random, cap_strategy: str) -> Tuple:
    # Smaller key is selected first.
    if cap_strategy == "top_quality":
        q = s.get("quality_value", "")
        try:
            qv = float(q)
        except Exception:
            qv = float("-inf")
        return (-qv, rng.random(), str(s["path"]))
    if cap_strategy == "random":
        return (rng.random(), str(s["path"]))
    # quality_then_random: quality if available, otherwise random.
    q = s.get("quality_value", "")
    try:
        qv = float(q)
        return (-qv, rng.random(), str(s["path"]))
    except Exception:
        return (0.0, rng.random(), str(s["path"]))


def apply_subject_device_caps(
    samples: List[dict],
    train_cap: int,
    val_cap: int,
    cap_strategy: str,
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for s in samples:
        grouped[(s["split"], s["device"], s["subject_id"])].append(s)

    selected: List[dict] = []
    cap_rows: List[dict] = []
    for (split, device, subject_id), items in sorted(grouped.items()):
        cap = train_cap if split == "train" else val_cap
        if cap <= 0:
            kept = list(items)
        else:
            sorted_items = sorted(items, key=lambda x: sample_sort_key_for_cap(x, rng, cap_strategy))
            kept = sorted_items[: min(cap, len(sorted_items))]
        selected.extend(kept)
        cap_rows.append({
            "split": split,
            "device": device,
            "subject_id": subject_id,
            "n_before": len(items),
            "n_after": len(kept),
            "cap": cap,
        })
    return selected, cap_rows


def limit_per_device_split(samples: List[dict], train_max: int, val_max: int, seed: int) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed + 17017)
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for s in samples:
        grouped[(s["split"], s["device"])].append(s)

    out: List[dict] = []
    rows: List[dict] = []
    for (split, device), items in sorted(grouped.items()):
        max_n = train_max if split == "train" else val_max
        if max_n <= 0 or len(items) <= max_n:
            kept = list(items)
        else:
            # Subject-balanced round-robin. Avoid a few subjects dominating after global cap.
            by_subj: Dict[str, List[dict]] = defaultdict(list)
            for x in items:
                by_subj[x["subject_id"]].append(x)
            for sid in by_subj:
                rng.shuffle(by_subj[sid])
            subjects = sorted(by_subj.keys())
            rng.shuffle(subjects)
            kept = []
            while len(kept) < max_n:
                progressed = False
                for sid in subjects:
                    if by_subj[sid]:
                        kept.append(by_subj[sid].pop())
                        progressed = True
                        if len(kept) >= max_n:
                            break
                if not progressed:
                    break
        out.extend(kept)
        rows.append({
            "split": split,
            "device": device,
            "n_before": len(items),
            "n_after": len(kept),
            "max_n": max_n,
        })
    return out, rows


# -----------------------------------------------------------------------------
# Materialization
# -----------------------------------------------------------------------------

def safe_link_or_copy(src: Path, dst: Path, mode: str) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        return

    if mode == "copy":
        shutil.copy2(src, dst)
        return

    if mode != "symlink":
        raise ValueError(f"Unknown mode: {mode}")

    try:
        rel = os.path.relpath(src, start=dst.parent)
        os.symlink(rel, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_output_image_name(src: Path, used_names: set) -> str:
    candidate = src.name
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    h = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:10]
    candidate = f"{src.stem}__dup_{h}{src.suffix}"
    used_names.add(candidate)
    return candidate


def materialize_txt_split(
    samples: List[dict],
    device_root: Path,
    mode: str,
    variant: str,
    base_phrase: str,
    split_marker: bool,
    default_quality: str,
    include_original_quality: bool,
) -> List[dict]:
    img_dir = device_root / "img"
    cap_dir = device_root / "caption"
    ensure_dir(img_dir)
    ensure_dir(cap_dir)

    used_names = set()
    rows: List[dict] = []

    for s in sorted(samples, key=lambda x: str(x["path"])):
        src = s["path"]
        out_name = make_output_image_name(src, used_names)
        dst_img = img_dir / out_name
        dst_txt = cap_dir / f"{dst_img.stem}.txt"

        caption = make_caption_text(
            variant=variant,
            device=s["device"],
            capture=s["capture"],
            original_caption=s["original_caption"],
            base_phrase=base_phrase,
            split_marker=split_marker,
            default_quality=default_quality,
            include_original_quality=include_original_quality,
        )

        safe_link_or_copy(src, dst_img, mode=mode)
        dst_txt.write_text(caption.strip() + "\n", encoding="utf-8")

        rows.append({
            "source_path": str(src),
            "out_image": str(dst_img),
            "out_caption": str(dst_txt),
            "variant": variant,
            "split": s["split"],
            "device": s["device"],
            "subject_id": s["subject_id"],
            "capture": s["capture"],
            "quality_value": s.get("quality_value", ""),
            "original_caption": s["original_caption"],
            "prompt_caption": caption,
            "metadata_line": s.get("metadata_line", ""),
            "metadata_file_name": s.get("metadata_file_name", ""),
        })

    return rows


def write_subject_lists(output_root: Path, samples: List[dict]) -> None:
    train_subjects = sorted({s["subject_id"] for s in samples if s["split"] == "train"})
    val_subjects = sorted({s["subject_id"] for s in samples if s["split"] == "val"})
    (output_root / "prompt_subjects_train.txt").write_text("\n".join(train_subjects) + "\n", encoding="utf-8")
    (output_root / "prompt_subjects_val.txt").write_text("\n".join(val_subjects) + "\n", encoding="utf-8")

    by_device = defaultdict(lambda: {"train": set(), "val": set()})
    for s in samples:
        by_device[s["device"]][s["split"]].add(s["subject_id"])
    for device, d in by_device.items():
        dev_dir = output_root / "device_subjects" / f"device_{device}"
        ensure_dir(dev_dir)
        (dev_dir / "train_subjects.txt").write_text("\n".join(sorted(d["train"])) + "\n", encoding="utf-8")
        (dev_dir / "val_subjects.txt").write_text("\n".join(sorted(d["val"])) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create PromptLearner TXT splits from extracted patches using LoRA subject split."
    )
    parser.add_argument("--input_root", type=str, required=True, help="Extracted / clean extracted patch root.")
    parser.add_argument("--metadata_jsonl", type=str, default="", help="Optional metadata.jsonl with file_name/text captions.")
    parser.add_argument("--lora_split_root", type=str, required=True, help="Root containing LoRA split_subjects_train.txt and split_subjects_val.txt.")
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--devices", type=str, default="all", help="Comma/space separated devices. Default: all.")
    parser.add_argument("--prompt_variants", type=str, default="all", help="A,B,C or all. Default: all.")
    parser.add_argument("--mode", type=str, default="symlink", choices=["symlink", "copy"])
    parser.add_argument("--image_dir_name", type=str, default="img", help='Only scan images under this folder name. Set "" to scan all image dirs.')
    parser.add_argument("--exclude_dir_names", nargs="*", default=["enh"], help="Folder names to ignore. Default: enh")
    parser.add_argument("--base_phrase", type=str, default="small-area grayscale fingerprint patch")
    parser.add_argument("--no_split_marker", action="store_true", help='Do not write TXT captions as "prefix || suffix".')
    parser.add_argument("--default_quality", type=str, default="natural acquisition quality")
    parser.add_argument("--no_include_original_quality", action="store_true", help="Ignore per-image quality phrase from metadata.")
    parser.add_argument("--allow_missing_metadata", action="store_true", help="Allow images without metadata/caption; fallback caption is base phrase. Not recommended for final experiments unless filenames are reliable.")
    parser.add_argument("--allow_subjects_not_in_lora_split", action="store_true", help="Skip subjects not in LoRA split instead of failing. Default behavior is already skip+record; this flag only suppresses final failure.")
    parser.add_argument("--subject_regex", type=str, default="", help="Optional regex with one capturing group to extract subject id from path.")
    parser.add_argument("--train_max_patches_per_subject_device", type=int, default=50, help="0 means no per-subject cap.")
    parser.add_argument("--val_max_patches_per_subject_device", type=int, default=30, help="0 means no per-subject cap.")
    parser.add_argument("--train_max_images_per_device", type=int, default=8000, help="0 means no device-level cap.")
    parser.add_argument("--val_max_images_per_device", type=int, default=1500, help="0 means no device-level cap.")
    parser.add_argument("--cap_strategy", type=str, default="random", choices=["random", "top_quality", "quality_then_random"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_train_images_per_device", type=int, default=1)
    parser.add_argument("--min_val_images_per_device", type=int, default=1)
    parser.add_argument("--clear_output_root", action="store_true")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    lora_split_root = Path(args.lora_split_root)

    if not input_root.is_dir():
        raise ValueError(f"input_root does not exist: {input_root}")
    if not lora_split_root.is_dir():
        raise ValueError(f"lora_split_root does not exist: {lora_split_root}")

    target_devices = parse_devices_arg(args.devices)
    prompt_variants = parse_variants_arg(args.prompt_variants)

    if output_root.exists() and args.clear_output_root:
        shutil.rmtree(output_root)
    ensure_dir(output_root)

    lora_train_subjects, lora_val_subjects, lora_info = load_lora_subject_split(lora_split_root)
    _, metadata_lookup = load_metadata_records(args.metadata_jsonl)
    exclude_dir_names = normalize_dir_names(args.exclude_dir_names)

    samples_raw, skipped = gather_samples(
        input_root=input_root,
        metadata_lookup=metadata_lookup,
        image_dir_name=args.image_dir_name,
        exclude_dir_names=exclude_dir_names,
        allow_missing_metadata=args.allow_missing_metadata,
        base_phrase=args.base_phrase,
        target_devices=target_devices,
        lora_train_subjects=lora_train_subjects,
        lora_val_subjects=lora_val_subjects,
        subject_regex=args.subject_regex,
        allow_subjects_not_in_lora_split=args.allow_subjects_not_in_lora_split,
    )

    if len(samples_raw) == 0:
        save_csv(output_root / "skipped_images.csv", skipped, ["path", "reason", "device", "subject_id", "caption"])
        raise ValueError(
            "No usable images found after LoRA subject split assignment. "
            f"Filter: image_dir_name={args.image_dir_name!r}, excluded={sorted(exclude_dir_names)}, devices={target_devices}. "
            f"See: {output_root / 'skipped_images.csv'}"
        )

    samples_capped, cap_subject_rows = apply_subject_device_caps(
        samples=samples_raw,
        train_cap=int(args.train_max_patches_per_subject_device),
        val_cap=int(args.val_max_patches_per_subject_device),
        cap_strategy=args.cap_strategy,
        seed=int(args.seed),
    )
    samples_final, cap_device_rows = limit_per_device_split(
        samples=samples_capped,
        train_max=int(args.train_max_images_per_device),
        val_max=int(args.val_max_images_per_device),
        seed=int(args.seed),
    )

    by_device_split: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for s in samples_final:
        by_device_split[(s["device"], s["split"])].append(s)

    # Blocking count check before materialization.
    count_failures = []
    for device in target_devices:
        n_train = len(by_device_split.get((device, "train"), []))
        n_val = len(by_device_split.get((device, "val"), []))
        if n_train < int(args.min_train_images_per_device):
            count_failures.append(f"device {device}: train images {n_train} < {args.min_train_images_per_device}")
        if n_val < int(args.min_val_images_per_device):
            count_failures.append(f"device {device}: val images {n_val} < {args.min_val_images_per_device}")
    if count_failures:
        raise RuntimeError("Insufficient images after filtering/caps:\n  - " + "\n  - ".join(count_failures[:50]))

    materialized_rows: List[dict] = []
    captions_preview: List[dict] = []

    for variant in prompt_variants:
        for device in target_devices:
            for split in ["train", "val"]:
                items = by_device_split.get((device, split), [])
                device_root = output_root / variant / split / f"device_{device}"
                rows = materialize_txt_split(
                    items,
                    device_root,
                    args.mode,
                    variant=variant,
                    base_phrase=args.base_phrase,
                    split_marker=not args.no_split_marker,
                    default_quality=args.default_quality,
                    include_original_quality=not args.no_include_original_quality,
                )
                materialized_rows.extend(rows)
                for r in rows[:3]:
                    captions_preview.append({
                        "variant": variant,
                        "device": device,
                        "split": split,
                        "source_path": r["source_path"],
                        "original_caption": r["original_caption"],
                        "promptlearner_caption": r["prompt_caption"],
                    })

    write_subject_lists(output_root, samples_final)

    summary_rows: List[dict] = []
    for device in target_devices:
        for split in ["train", "val"]:
            group = by_device_split.get((device, split), [])
            subjects = sorted({s["subject_id"] for s in group})
            captures = Counter(s["capture"] for s in group)
            summary_rows.append({
                "device": device,
                "split": split,
                "n_images": len(group),
                "n_subjects": len(subjects),
                "captures": json.dumps(dict(sorted(captures.items())), ensure_ascii=False),
                "subjects_preview": ",".join(subjects[:20]),
            })

    # Leakage sanity check from generated assignment.
    prompt_train_subjects = {s["subject_id"] for s in samples_final if s["split"] == "train"}
    prompt_val_subjects = {s["subject_id"] for s in samples_final if s["split"] == "val"}
    prompt_overlap = sorted(prompt_train_subjects & prompt_val_subjects)
    prompt_train_lora_val_overlap = sorted(prompt_train_subjects & lora_val_subjects)
    prompt_val_outside_lora_val = sorted(prompt_val_subjects - lora_val_subjects)

    if prompt_overlap:
        raise RuntimeError(f"Internal PromptLearner train/val subject overlap after split: {prompt_overlap[:20]}")
    if prompt_train_lora_val_overlap:
        raise RuntimeError(f"Prompt train contains LoRA val subjects after split: {prompt_train_lora_val_overlap[:20]}")
    if prompt_val_outside_lora_val:
        raise RuntimeError(f"Prompt val contains subjects outside LoRA val split: {prompt_val_outside_lora_val[:20]}")

    skipped_reason_counts = Counter(str(x.get("reason", "unknown")) for x in skipped)

    payload = {
        "input_root": str(input_root),
        "metadata_jsonl": args.metadata_jsonl,
        "lora_split_root": str(lora_split_root),
        "lora_info": lora_info,
        "output_root": str(output_root),
        "devices_requested": target_devices,
        "prompt_variants": prompt_variants,
        "mode": args.mode,
        "image_dir_name": args.image_dir_name,
        "exclude_dir_names": sorted(exclude_dir_names),
        "base_phrase": args.base_phrase,
        "caption_format": "prefix || suffix" if not args.no_split_marker else "single caption string",
        "default_quality": args.default_quality,
        "include_original_quality": not args.no_include_original_quality,
        "cap_strategy": args.cap_strategy,
        "train_max_patches_per_subject_device": args.train_max_patches_per_subject_device,
        "val_max_patches_per_subject_device": args.val_max_patches_per_subject_device,
        "train_max_images_per_device": args.train_max_images_per_device,
        "val_max_images_per_device": args.val_max_images_per_device,
        "n_samples_raw_assigned": len(samples_raw),
        "n_samples_after_subject_device_cap": len(samples_capped),
        "n_samples_final": len(samples_final),
        "n_materialized_rows_all_variants": len(materialized_rows),
        "n_skipped": len(skipped),
        "skipped_reason_counts": dict(sorted(skipped_reason_counts.items())),
        "leakage_checks": {
            "prompt_train_subjects": len(prompt_train_subjects),
            "prompt_val_subjects": len(prompt_val_subjects),
            "prompt_train_val_overlap": len(prompt_overlap),
            "prompt_train_intersects_lora_val": len(prompt_train_lora_val_overlap),
            "prompt_val_outside_lora_val": len(prompt_val_outside_lora_val),
        },
    }

    save_json(output_root / "split_summary.json", payload)
    save_csv(output_root / "split_summary.csv", summary_rows, [
        "device", "split", "n_images", "n_subjects", "captures", "subjects_preview",
    ])
    save_csv(output_root / "caption_preview.csv", captions_preview, [
        "variant", "device", "split", "source_path", "original_caption", "promptlearner_caption",
    ])
    save_csv(output_root / "materialized_manifest.csv", materialized_rows, [
        "variant", "split", "device", "subject_id", "capture", "quality_value",
        "source_path", "out_image", "out_caption", "original_caption", "prompt_caption",
        "metadata_line", "metadata_file_name",
    ])
    save_csv(output_root / "cap_subject_device_summary.csv", cap_subject_rows, [
        "split", "device", "subject_id", "n_before", "n_after", "cap",
    ])
    save_csv(output_root / "cap_device_summary.csv", cap_device_rows, [
        "split", "device", "n_before", "n_after", "max_n",
    ])
    save_csv(output_root / "skipped_images.csv", skipped, [
        "path", "reason", "device", "subject_id", "caption",
    ])

    print(f"[done] output_root      : {output_root}")
    print(f"[done] split_summary   : {output_root / 'split_summary.csv'}")
    print(f"[done] manifest        : {output_root / 'materialized_manifest.csv'}")
    print(f"[done] caption_preview : {output_root / 'caption_preview.csv'}")
    print(f"[done] skipped_images  : {output_root / 'skipped_images.csv'}")
    print(f"[lora] train subjects  : {len(lora_train_subjects)}")
    print(f"[lora] val subjects    : {len(lora_val_subjects)}")
    print(f"[data] raw assigned    : {len(samples_raw)}")
    print(f"[data] final selected  : {len(samples_final)}")
    print(f"[filter] devices       : {target_devices}")
    print(f"[filter] variants      : {prompt_variants}")
    print(f"[filter] image_dir_name : {args.image_dir_name!r}")
    print(f"[filter] excluded dirs : {sorted(exclude_dir_names)}")
    print("[PASS] LoRA subject split enforced: Prompt train ∩ LoRA val = 0, Prompt train ∩ Prompt val = 0.")
    print("[next] Run audit_promptlearner_split_leakage.py with --require_prompt_val_subset_lora_val --strict.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
