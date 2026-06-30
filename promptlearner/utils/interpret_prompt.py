#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from transformers import CLIPTextModel, CLIPTokenizer


def _resolve_token_embedding(embedder: torch.nn.Module) -> torch.Tensor:
    """
    Support both:
      - CLIPTextEmbeddings module with .token_embedding.weight
      - token embedding nn.Embedding with .weight
    """
    if hasattr(embedder, "token_embedding") and hasattr(embedder.token_embedding, "weight"):
        return embedder.token_embedding.weight
    if hasattr(embedder, "weight"):
        return embedder.weight
    raise TypeError("embedder must be CLIP embeddings module or token embedding layer")


def interpret_ctx(ctx, tokenizer, embedder, topk: int = 1, print_info: bool = False):
    """
    Interpret context vectors by nearest tokens in CLIP token embedding space.

    Args:
        ctx: Tensor or array with shape (L, D) or (1, L, D)
        tokenizer: CLIPTokenizer
        embedder: CLIPTextEmbeddings or token embedding layer
        topk: number of nearest tokens per context vector
    Returns:
        ranks, ctx_words, dists
    """
    with torch.no_grad():
        if not torch.is_tensor(ctx):
            ctx = torch.as_tensor(ctx)

        if ctx.ndim == 3:
            if ctx.shape[0] != 1:
                raise ValueError(f"Expected ctx shape (1, L, D) if 3D, got {tuple(ctx.shape)}")
            ctx = ctx[0]

        if ctx.ndim != 2:
            raise ValueError(f"Expected ctx shape (L, D), got {tuple(ctx.shape)}")

        if not ctx.dtype.is_floating_point:
            ctx = ctx.float()

        token_embedding = _resolve_token_embedding(embedder).detach().to(
            device=ctx.device,
            dtype=ctx.dtype,
        )

        topk = max(1, min(int(topk), token_embedding.shape[0]))
        distance = torch.cdist(ctx.float(), token_embedding.float())
        sorted_idxs = torch.argsort(distance, dim=1)[:, :topk]

        if print_info:
            print(f"Size of token embedding: {tuple(token_embedding.shape)}")
            print(f"Size of context: {tuple(ctx.shape)}")
            print(f"Return the top-{topk} matched words")
            print(f"Size of distance matrix: {tuple(distance.shape)}")

        ranks, ctx_words, dists = [], [], []
        for m, idxs in enumerate(sorted_idxs):
            words = [tokenizer.convert_ids_to_tokens(idx.item()) for idx in idxs]
            dist = [f"{distance[m, idx].item():.4f}" for idx in idxs]
            ranks.append(m + 1)
            ctx_words.append(words)
            dists.append(dist)

    return ranks, ctx_words, dists


def load_ctx_file(fpath: str):
    """
    Flexible loader for:
      - .pt / .pth  (Tensor or dict)
      - .npz        (expects 'ctx' / 'means' / 'stds')
      - compact dict keys: ctx, means, prompt, prompt_embeds, model_state_dict.ctx
    """
    suffix = Path(fpath).suffix.lower()

    if suffix == ".npz":
        arr = np.load(fpath, allow_pickle=True)
        for key in ["ctx", "means", "prompt", "prompt_embeds"]:
            if key in arr:
                return torch.from_numpy(arr[key])
        raise KeyError(f"{fpath} does not contain a supported key")

    obj = torch.load(fpath, map_location="cpu")

    if torch.is_tensor(obj):
        return obj

    if isinstance(obj, dict):
        for key in ["ctx", "means", "prompt", "prompt_embeds"]:
            if key in obj:
                value = obj[key]
                if isinstance(value, np.ndarray):
                    return torch.from_numpy(value)
                if torch.is_tensor(value):
                    return value

        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            sd = obj["model_state_dict"]
            if "ctx" in sd:
                return sd["ctx"]

    raise ValueError(f"Unable to extract ctx tensor from: {fpath}")


def reduce_ctx_for_cli(ctx: torch.Tensor, prompt_idx: int | None = None) -> torch.Tensor:
    """
    Common shapes:
      (1, p, l, d)
      (p, l, d)
      (1, l, d)
      (l, d)

    CLI default behavior:
      - if prompt_idx is given, choose that prompt
      - else average prompt bank only when a bank exists
    """
    if not torch.is_tensor(ctx):
        ctx = torch.as_tensor(ctx)

    if ctx.ndim == 4:
        if ctx.shape[0] != 1:
            raise ValueError(f"Expected first dim=1 for shape (1,p,l,d), got {tuple(ctx.shape)}")
        ctx = ctx[0]

    if ctx.ndim == 3:
        if prompt_idx is None:
            ctx = ctx.mean(dim=0)
        else:
            if prompt_idx < 0 or prompt_idx >= ctx.shape[0]:
                raise IndexError(f"prompt_idx {prompt_idx} out of range for {tuple(ctx.shape)}")
            ctx = ctx[prompt_idx]

    if ctx.ndim != 2:
        raise ValueError(f"Expected final ctx shape (L, D), got {tuple(ctx.shape)}")
    return ctx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fpath", type=str, help="Path to learned prompt / compact checkpoint / npz")
    parser.add_argument("--model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--prompt_idx", type=int, default=None, help="Select one prompt from a prompt bank")
    parser.add_argument("--print_info", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.fpath):
        raise FileNotFoundError(f"File not found: {args.fpath}")

    tokenizer = CLIPTokenizer.from_pretrained(args.model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        args.model_name_or_path,
        subfolder="text_encoder",
        torch_dtype=torch.float32,
    )
    embedder = text_encoder.text_model.embeddings

    ctx = load_ctx_file(args.fpath)
    ctx = reduce_ctx_for_cli(ctx, prompt_idx=args.prompt_idx)
    ctx = ctx.to(args.device).float()

    ranks, words, dists = interpret_ctx(
        ctx,
        tokenizer=tokenizer,
        embedder=embedder.to(args.device),
        topk=args.topk,
        print_info=args.print_info,
    )

    for r, ws, ds in zip(ranks, words, dists):
        print(f"[ctx {r}]")
        for w, d in zip(ws, ds):
            print(f"  {w:<20} dist={d}")


if __name__ == "__main__":
    main()
