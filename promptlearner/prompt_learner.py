#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer

try:
    from .utils.interpret_prompt import interpret_ctx
except Exception:
    try:
        from utils.interpret_prompt import interpret_ctx
    except Exception:
        interpret_ctx = None


def _get_clip_text_model(text_encoder: torch.nn.Module) -> torch.nn.Module:
    return text_encoder.text_model if hasattr(text_encoder, "text_model") else text_encoder


def _get_clip_embeddings(text_encoder: torch.nn.Module) -> torch.nn.Module:
    text_model = _get_clip_text_model(text_encoder)
    if hasattr(text_model, "embeddings"):
        return text_model.embeddings
    if hasattr(text_encoder, "embeddings"):
        return text_encoder.embeddings
    raise AttributeError(
        "Cannot locate CLIP embeddings. Expected either "
        "`text_encoder.text_model.embeddings` or `text_encoder.embeddings`."
    )


class PromptLearner(nn.Module):
    """
    Multi-prompt learner for Stable Diffusion / CLIP text encoder.

    Trainable parameter:
        self.ctx: [1, n_prompts, n_ctx, ctx_dim]

    Forward returns CLIP-encoded prompt hidden states:
        [B, n_prompts, 77, ctx_dim]
    """

    def __init__(
        self,
        pretrained_model_name_or_path: Optional[str] = None,
        tokenizer=None,
        text_encoder_instance=None,
        n_ctx: int = 16,
        n_prompts: int = 4,
        dtype: torch.dtype = torch.float32,
        customize_prefix: str = "",
        customize_suffix: str = "",
        reparam_samples: int = 8,
        std_floor: float = 1e-4,
    ) -> None:
        super().__init__()
        self.pretrained_model_name_or_path = (
            pretrained_model_name_or_path
            or getattr(text_encoder_instance, "name_or_path", "")
            or getattr(getattr(text_encoder_instance, "config", None), "_name_or_path", "")
            or ""
        )
        self.n_ctx = int(n_ctx)
        self.n_prompts = int(n_prompts)
        self.n_tokens = 77
        self.customize_prefix = customize_prefix or ""
        self.customize_suffix = customize_suffix or ""
        self.reparam_samples = int(reparam_samples)
        self.std_floor = float(std_floor)
        self.dtype = dtype

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            if pretrained_model_name_or_path is None:
                raise ValueError("pretrained_model_name_or_path is required when tokenizer is not provided.")
            self.tokenizer = CLIPTokenizer.from_pretrained(
                pretrained_model_name_or_path,
                subfolder="tokenizer",
            )

        if text_encoder_instance is not None:
            self.text_encoder = text_encoder_instance
        else:
            if pretrained_model_name_or_path is None:
                raise ValueError("pretrained_model_name_or_path is required when text_encoder_instance is not provided.")
            self.text_encoder = CLIPTextModel.from_pretrained(
                pretrained_model_name_or_path,
                subfolder="text_encoder",
                torch_dtype=torch.float32,
            )

        self.text_encoder.requires_grad_(False)
        self.text_encoder.eval()

        self._text_model = _get_clip_text_model(self.text_encoder)
        self.embeddings_module = _get_clip_embeddings(self.text_encoder)
        self.token_embedding = self.embeddings_module.token_embedding
        self.position_embedding = self.embeddings_module.position_embedding

        self.ctx_dim = int(self.text_encoder.config.hidden_size)

        self.pad_token_id = int(self.tokenizer.pad_token_id)
        self.bos_token_id = int(self.tokenizer.bos_token_id)
        self.eos_token_id = int(self.tokenizer.eos_token_id)

        # Initialize ctx on the same device as CLIP token embeddings.
        with torch.no_grad():
            weight = self.token_embedding.weight.detach().float()
            mean = weight.mean(dim=0)
            noise = torch.randn(
                self.n_prompts,
                self.n_ctx,
                self.ctx_dim,
                device=mean.device,
                dtype=mean.dtype,
            )
            init = mean + 0.02 * noise
            init = init.to(dtype=torch.float32)

        self.ctx = nn.Parameter(init.unsqueeze(0))  # [1, n_prompts, n_ctx, dim]

        self.means: Optional[torch.Tensor] = None
        self.stds: Optional[torch.Tensor] = None
        self.prompt_texts: List[str] = []

    def train(self, mode: bool = True):
        """Keep the frozen CLIP text encoder in eval mode even when PromptLearner trains."""
        super().train(mode)
        self.text_encoder.eval()
        return self

    # ---------------------------------------------------------
    # Token helpers
    # ---------------------------------------------------------
    def _token_ids_no_special(self, text: Optional[str]) -> List[int]:
        text = (text or "").strip()
        if len(text) == 0:
            return []
        token_ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max(0, self.n_tokens - 2 - self.n_ctx),
        )["input_ids"]
        return list(token_ids)

    def _build_prompt_token_ids(self, prefix: Optional[str], suffix: Optional[str]) -> List[int]:
        prefix_ids = self._token_ids_no_special(prefix)
        suffix_ids = self._token_ids_no_special(suffix)

        ctx_placeholder_ids = [self.eos_token_id] * self.n_ctx
        token_ids = [self.bos_token_id] + prefix_ids + ctx_placeholder_ids + suffix_ids + [self.eos_token_id]

        if len(token_ids) > self.n_tokens:
            token_ids = token_ids[: self.n_tokens]
            token_ids[-1] = self.eos_token_id

        if len(token_ids) < self.n_tokens:
            token_ids = token_ids + [self.pad_token_id] * (self.n_tokens - len(token_ids))

        return token_ids

    def _ctx_insert_start(self, prefix: Optional[str]) -> int:
        prefix_ids = self._token_ids_no_special(prefix)
        return 1 + len(prefix_ids)

    def _build_attention_mask_from_prompt(
        self,
        prefix: Optional[str] = None,
        suffix: Optional[str] = None,
        device: Optional[torch.device] = None,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """
        Build attention mask by semantic prompt length, not by token id.

        Required because SD1.5 CLIP tokenizer often has:
            pad_token_id == eos_token_id == 49407

        If we use token_ids != pad_token_id, learned ctx placeholder positions
        that use eos_token_id will be incorrectly masked as padding.
        """
        prefix = self.customize_prefix if prefix is None else prefix
        suffix = self.customize_suffix if suffix is None else suffix

        prefix_ids = self._token_ids_no_special(prefix)
        suffix_ids = self._token_ids_no_special(suffix)

        # BOS + prefix + learned ctx + suffix + EOS
        valid_len = 1 + len(prefix_ids) + self.n_ctx + len(suffix_ids) + 1
        valid_len = min(valid_len, self.n_tokens)

        mask = torch.zeros(self.n_tokens, dtype=torch.bool, device=device)
        mask[:valid_len] = True

        return mask.unsqueeze(0).expand(int(batch_size), -1)

    # ---------------------------------------------------------
    # Encoding helpers
    # ---------------------------------------------------------
    def _encode_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode custom token embeddings through CLIP text transformer.
        This avoids relying on transformers versions that may not support
        CLIPTextModel(inputs_embeds=...) cleanly.
        """
        text_model = getattr(self, "_text_model", _get_clip_text_model(self.text_encoder))
        hidden_states = inputs_embeds

        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        position_embeddings = text_model.embeddings.position_embedding(position_ids)
        hidden_states = hidden_states + position_embeddings.to(dtype=dtype)

        causal_attention_mask = torch.full(
            (bsz, 1, seq_len, seq_len),
            fill_value=torch.finfo(dtype).min,
            device=device,
            dtype=dtype,
        )
        causal_attention_mask = torch.triu(causal_attention_mask, diagonal=1)

        encoder_attention_mask = None
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
            mask = ~attention_mask[:, None, None, :]
            mask = mask.expand(bsz, 1, seq_len, seq_len)

            encoder_attention_mask = torch.zeros(
                (bsz, 1, seq_len, seq_len),
                device=device,
                dtype=dtype,
            )
            encoder_attention_mask = encoder_attention_mask.masked_fill(
                mask,
                torch.finfo(dtype).min,
            )

        encoder_outputs = text_model.encoder(
            inputs_embeds=hidden_states,
            attention_mask=encoder_attention_mask,
            causal_attention_mask=causal_attention_mask,
            return_dict=True,
        )

        last_hidden_state = (
            encoder_outputs.last_hidden_state
            if hasattr(encoder_outputs, "last_hidden_state")
            else encoder_outputs[0]
        )
        last_hidden_state = text_model.final_layer_norm(last_hidden_state)
        return last_hidden_state

    def _compute_ortho_loss(self) -> torch.Tensor:
        ctx = self.ctx[0]  # [n_prompts, n_ctx, dim]
        pooled = ctx.mean(dim=1)
        pooled = F.normalize(pooled, dim=-1)
        gram = pooled @ pooled.t()
        eye = torch.eye(self.n_prompts, device=gram.device, dtype=gram.dtype)
        off_diag = gram - eye
        return (off_diag ** 2).mean()

    # ---------------------------------------------------------
    # Prompt construction
    # ---------------------------------------------------------
    def concat_custom(
        self,
        cls_ctx: torch.Tensor,
        prefix: Optional[str] = None,
        suffix: Optional[str] = None,
    ) -> torch.Tensor:
        """
        cls_ctx: [B, n_prompts, n_ctx, dim]
        returns embeddings before CLIP transformer: [B, n_prompts, 77, dim]
        """
        device = cls_ctx.device
        B, N, _, _ = cls_ctx.shape

        prefix = self.customize_prefix if prefix is None else prefix
        suffix = self.customize_suffix if suffix is None else suffix

        token_ids = torch.tensor(
            self._build_prompt_token_ids(prefix, suffix),
            dtype=torch.long,
            device=device,
        )

        base_embeds = self.token_embedding(token_ids)  # [77, dim]
        base_embeds = base_embeds.unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).contiguous()

        start = self._ctx_insert_start(prefix)
        end = min(start + self.n_ctx, self.n_tokens)
        if end > start:
            ctx_len = end - start
            base_embeds[:, :, start:end, :] = cls_ctx[:, :, :ctx_len, :]

        return base_embeds

    def interpret(self, prompt_idx: Optional[int] = None, topk: int = 1) -> str:
        with torch.no_grad():
            if prompt_idx is None:
                ctx = self.ctx[0].mean(dim=0)
            else:
                prompt_idx = int(prompt_idx)
                if prompt_idx < 0 or prompt_idx >= self.n_prompts:
                    raise IndexError(
                        f"prompt index out of range: {prompt_idx}, valid range=[0, {self.n_prompts - 1}]"
                    )
                ctx = self.ctx[0, prompt_idx]

            if interpret_ctx is None:
                prefix = (self.customize_prefix or "").strip()
                suffix = (self.customize_suffix or "").strip()
                pieces = [p for p in [prefix, "<learned_ctx>", suffix] if len(p) > 0]
                return " ".join(pieces).strip()

            eow = "</w>"
            _, words, _ = interpret_ctx(
                ctx,
                tokenizer=self.tokenizer,
                embedder=self.embeddings_module,
                topk=topk,
            )

            rendered = [w[0] for w in words]
            if self.customize_prefix:
                rendered = [self.customize_prefix + eow] + rendered
            if self.customize_suffix:
                rendered = rendered + [eow + self.customize_suffix + eow]

            return "".join(rendered).replace(eow, " ").strip()

    # ---------------------------------------------------------
    # Core methods
    # ---------------------------------------------------------
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        interpret: bool = False,
    ):
        """
        Args:
            input_ids: Optional tensor used only to infer batch size.
            batch_size: Preferred explicit batch-size argument for training.
            interpret: If True, also return a text interpretation.
        """
        if batch_size is None:
            if input_ids is None:
                batch_size = 1
            else:
                batch_size = int(input_ids.shape[0])
        else:
            batch_size = int(batch_size)

        cls_ctx = self.ctx.expand(batch_size, -1, -1, -1)
        prompt_embeds = self.concat_custom(cls_ctx)

        flat_embeds = prompt_embeds.reshape(batch_size * self.n_prompts, self.n_tokens, self.ctx_dim)
        flat_token_ids = torch.tensor(
            self._build_prompt_token_ids(self.customize_prefix, self.customize_suffix),
            dtype=torch.long,
            device=flat_embeds.device,
        ).unsqueeze(0).expand(batch_size * self.n_prompts, -1)

        attention_mask = self._build_attention_mask_from_prompt(
            prefix=self.customize_prefix,
            suffix=self.customize_suffix,
            device=flat_embeds.device,
            batch_size=batch_size * self.n_prompts,
        )
        hidden_states = self._encode_inputs_embeds(
            input_ids=flat_token_ids,
            inputs_embeds=flat_embeds,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states.reshape(batch_size, self.n_prompts, self.n_tokens, self.ctx_dim)

        ortho_loss = self._compute_ortho_loss()
        if interpret:
            caption = self.interpret(prompt_idx=None)
            return hidden_states, caption, ortho_loss
        return hidden_states, ortho_loss

    # ---------------------------------------------------------
    # Fit / sample utilities
    # ---------------------------------------------------------
    def fit(
        self,
        prefix: Optional[str] = None,
        suffix: Optional[str] = None,
        num_jitter_samples: int = 8,
        jitter_std: float = 0.01,
    ) -> None:
        """
        Fit a per-prompt Gaussian in CLIP hidden space by jittering ctx.

        Saves:
            self.means: [n_prompts, 77, dim]
            self.stds : [n_prompts, 77, dim]
            self.prompt_texts: length n_prompts
        """
        prefix = self.customize_prefix if prefix is None else prefix
        suffix = self.customize_suffix if suffix is None else suffix
        num_jitter_samples = max(1, int(num_jitter_samples))
        jitter_std = float(jitter_std)

        cls_ctx = self.ctx[0].detach()  # [n_prompts, n_ctx, dim]
        device = cls_ctx.device

        all_encoded = []
        for _ in range(num_jitter_samples):
            if jitter_std > 0:
                noisy_ctx = cls_ctx + jitter_std * torch.randn_like(cls_ctx)
            else:
                noisy_ctx = cls_ctx

            cls_prompts = self.concat_custom(noisy_ctx.unsqueeze(0), prefix=prefix, suffix=suffix)
            flat_embeds = cls_prompts.reshape(self.n_prompts, self.n_tokens, self.ctx_dim)
            flat_token_ids = torch.tensor(
                self._build_prompt_token_ids(prefix, suffix),
                dtype=torch.long,
                device=device,
            ).unsqueeze(0).expand(self.n_prompts, -1)
            attention_mask = self._build_attention_mask_from_prompt(
                prefix=prefix,
                suffix=suffix,
                device=device,
                batch_size=self.n_prompts,
            )

            with torch.no_grad():
                encoded = self._encode_inputs_embeds(
                    input_ids=flat_token_ids,
                    inputs_embeds=flat_embeds,
                    attention_mask=attention_mask,
                )
            all_encoded.append(encoded.detach().float())

        encoded_stack = torch.stack(all_encoded, dim=0)  # [S, n_prompts, 77, dim]
        means = encoded_stack.mean(dim=0)
        if encoded_stack.shape[0] > 1:
            stds = encoded_stack.std(dim=0, unbiased=False)
        else:
            stds = torch.zeros_like(means)
        stds = stds.clamp_min(self.std_floor)

        self.means = means.cpu()
        self.stds = stds.cpu()
        self.prompt_texts = [self.interpret(i) for i in range(self.n_prompts)]

    def sample(
        self,
        cls_idx: int = 0,
        interpret: bool = False,
        reparam_epsilon: Optional[Union[float, np.ndarray, torch.Tensor]] = None,
        sample_mode: str = "gaussian",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """
        cls_idx is treated as prompt index.

        sample_mode:
            - 'gaussian': random sample ~ N(mu, sigma)
            - 'mean': deterministic mean only
            - 'epsilon': deterministic mu + eps * sigma
        """
        if self.means is None or self.stds is None:
            raise RuntimeError("Call fit() before sample().")

        prompt_idx = int(cls_idx)
        if prompt_idx < 0 or prompt_idx >= self.means.shape[0]:
            raise IndexError(
                f"prompt index out of range: {prompt_idx}, valid range=[0, {self.means.shape[0] - 1}]"
            )

        mu = self.means[prompt_idx].float()
        sigma = self.stds[prompt_idx].float().clamp_min(self.std_floor)

        mode = sample_mode.lower().strip()
        if mode == "mean":
            prompt = mu
        elif mode == "epsilon":
            if reparam_epsilon is None:
                raise ValueError("reparam_epsilon must be provided when sample_mode='epsilon'.")
            if torch.is_tensor(reparam_epsilon):
                eps = reparam_epsilon.detach().float().cpu()
            else:
                eps = torch.as_tensor(reparam_epsilon, dtype=torch.float32)
            prompt = mu + eps * sigma
        elif mode == "gaussian":
            prompt = mu + torch.randn_like(mu) * sigma
        else:
            raise ValueError(f"Unsupported sample_mode: {sample_mode}")

        prompt = prompt.unsqueeze(0).to(device=device, dtype=dtype)

        if interpret:
            caption = self.prompt_texts[prompt_idx] if self.prompt_texts else self.interpret(prompt_idx)
            return prompt, caption
        return prompt

    # ---------------------------------------------------------
    # Compact checkpoint helpers
    # ---------------------------------------------------------
    def export_state_dict(self) -> dict:
        payload = {
            "ctx": self.ctx.detach().cpu(),
            "n_ctx": self.n_ctx,
            "n_prompts": self.n_prompts,
            "ctx_dim": self.ctx_dim,
            "n_tokens": self.n_tokens,
            "customize_prefix": self.customize_prefix,
            "customize_suffix": self.customize_suffix,
            "reparam_samples": self.reparam_samples,
            "std_floor": self.std_floor,
            "pretrained_model_name_or_path": self.pretrained_model_name_or_path,
        }
        if self.means is not None:
            payload["means"] = self.means.cpu()
        if self.stds is not None:
            payload["stds"] = self.stds.cpu()
        if self.prompt_texts:
            payload["prompt_texts"] = list(self.prompt_texts)
        return payload

    def load_compact_state_dict(self, state: dict, strict: bool = True) -> None:
        if "ctx" not in state:
            raise KeyError("Compact state_dict must contain 'ctx'.")

        ctx = state["ctx"]
        if not torch.is_tensor(ctx):
            ctx = torch.as_tensor(ctx)
        ctx = ctx.float()

        if strict:
            expected = tuple(self.ctx.shape)
            got = tuple(ctx.shape)
            if expected != got:
                raise ValueError(f"ctx shape mismatch, expected {expected}, got {got}")

        with torch.no_grad():
            self.ctx.copy_(ctx.to(device=self.ctx.device, dtype=self.ctx.dtype))

        self.means = None
        self.stds = None
        self.prompt_texts = []

        if "means" in state:
            self.means = torch.as_tensor(state["means"]).float().cpu()
        if "stds" in state:
            self.stds = torch.as_tensor(state["stds"]).float().cpu()
        if "prompt_texts" in state:
            self.prompt_texts = [str(x) for x in state["prompt_texts"]]
