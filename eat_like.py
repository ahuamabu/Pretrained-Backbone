from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EATLikeConfig:
    in_chans: int = 1
    spec_height: int = 40
    patch_f: int = 8
    patch_t: int = 10
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attn_dropout: float = 0.0
    mask_ratio: float = 0.8
    top_k: int = 4
    mask_prob_random: float = 0.6
    mask_prob_freq: float = 0.2
    mask_prob_time: float = 0.2


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dropout: float, attn_dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_f: int, patch_t: int) -> None:
        super().__init__()
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(patch_f, patch_t), stride=(patch_f, patch_t))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        grid_f, grid_t = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)
        return x, grid_f, grid_t


class EATLikeEncoder(nn.Module):
    def __init__(self, cfg: EATLikeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg.in_chans, cfg.embed_dim, cfg.patch_f, cfg.patch_t)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed: Optional[nn.Parameter] = None
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.embed_dim,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    attn_dropout=cfg.attn_dropout,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def _build_or_resize_pos_embed(self, num_patches: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        total = num_patches + 1
        if self.pos_embed is None or self.pos_embed.size(1) != total:
            pe = torch.zeros(1, total, self.cfg.embed_dim, device=device, dtype=dtype)
            nn.init.trunc_normal_(pe, std=0.02)
            self.pos_embed = nn.Parameter(pe)
        return self.pos_embed

    def patchify(self, spec: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        f = spec.size(2)
        t = spec.size(3)
        pad_f = (self.cfg.patch_f - f % self.cfg.patch_f) % self.cfg.patch_f
        pad_t = (self.cfg.patch_t - t % self.cfg.patch_t) % self.cfg.patch_t
        if pad_f > 0 or pad_t > 0:
            spec = F.pad(spec, (0, pad_t, 0, pad_f))
        return self.patch_embed(spec)

    def _random_patch_mask(self, b: int, n: int, device: torch.device, mask_ratio: float) -> torch.Tensor:
        num_keep = max(1, int(n * (1 - mask_ratio)))
        noise = torch.rand(b, n, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        mask = torch.ones(b, n, device=device, dtype=torch.bool)
        mask[:, :num_keep] = False
        mask = torch.gather(mask, 1, ids_restore)
        return mask

    def _freq_band_mask(self, b: int, grid_f: int, grid_t: int, device: torch.device, mask_ratio: float) -> torch.Tensor:
        mask = torch.zeros(b, grid_f, grid_t, device=device, dtype=torch.bool)
        rows = max(1, int(round(grid_f * mask_ratio)))
        rows = min(rows, max(1, grid_f - 1))
        for i in range(b):
            start = 0 if grid_f == rows else random.randint(0, grid_f - rows)
            mask[i, start:start + rows, :] = True
        return mask.flatten(1)

    def _time_band_mask(self, b: int, grid_f: int, grid_t: int, device: torch.device, mask_ratio: float) -> torch.Tensor:
        mask = torch.zeros(b, grid_f, grid_t, device=device, dtype=torch.bool)
        cols = max(1, int(round(grid_t * mask_ratio)))
        cols = min(cols, max(1, grid_t - 1))
        for i in range(b):
            start = 0 if grid_t == cols else random.randint(0, grid_t - cols)
            mask[i, :, start:start + cols] = True
        return mask.flatten(1)

    def build_mask(self, tokens: torch.Tensor, grid_f: int, grid_t: int, mask_ratio: float) -> torch.Tensor:
        b, n, _ = tokens.shape
        probs = [self.cfg.mask_prob_random, self.cfg.mask_prob_freq, self.cfg.mask_prob_time]
        total = sum(probs)
        if total <= 0:
            probs = [1.0, 0.0, 0.0]
            total = 1.0
        probs = [p / total for p in probs]

        mask = torch.zeros(b, n, device=tokens.device, dtype=torch.bool)
        for i in range(b):
            strategy = random.choices(["random", "freq", "time"], weights=probs, k=1)[0]
            if strategy == "random":
                mask[i:i + 1] = self._random_patch_mask(1, n, tokens.device, mask_ratio)
            elif strategy == "freq":
                mask[i:i + 1] = self._freq_band_mask(1, grid_f, grid_t, tokens.device, mask_ratio)
            else:
                mask[i:i + 1] = self._time_band_mask(1, grid_f, grid_t, tokens.device, mask_ratio)
        return mask

    def apply_mask(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked_tokens = tokens.clone()
        mask_token = self.mask_token.expand(tokens.size(0), tokens.size(1), tokens.size(2))
        masked_tokens[mask] = mask_token[mask]
        return masked_tokens

    def forward_features(
        self,
        spec: torch.Tensor,
        mask_ratio: float = 0.0,
        return_layers: bool = False,
    ) -> tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        tokens, grid_f, grid_t = self.patchify(spec)
        b, n, _ = tokens.shape
        pos = self._build_or_resize_pos_embed(n, tokens.device, tokens.dtype)
        if mask_ratio > 0.0:
            mask = self.build_mask(tokens, grid_f, grid_t, mask_ratio)
            tokens = self.apply_mask(tokens, mask)
        else:
            mask = torch.zeros(b, n, device=tokens.device, dtype=torch.bool)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        x = x + pos
        layers: List[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            if return_layers:
                layers.append(self.norm(x))
        x = self.norm(x)
        return x, layers, mask

    def clip_embedding(self, spec: torch.Tensor) -> torch.Tensor:
        x, _, _ = self.forward_features(spec, mask_ratio=0.0, return_layers=False)
        return x[:, 0]


class EATSSLStudentTeacher(nn.Module):
    def __init__(self, cfg: EATLikeConfig, ema_decay: float = 0.9998) -> None:
        super().__init__()
        self.student = EATLikeEncoder(cfg)
        self.teacher = copy.deepcopy(self.student)
        self.teacher.requires_grad_(False)
        self.cfg = cfg
        self.ema_decay = ema_decay
        self.pred_head = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.cls_head = nn.Linear(cfg.embed_dim, cfg.embed_dim)

    @torch.no_grad()
    def update_teacher(self) -> None:
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.data.mul_(self.ema_decay).add_(ps.data, alpha=1.0 - self.ema_decay)

    def forward_ssl(self, spec_student: torch.Tensor, spec_teacher: torch.Tensor) -> dict:
        student_x, _, mask = self.student.forward_features(
            spec_student,
            mask_ratio=self.cfg.mask_ratio,
            return_layers=False,
        )
        with torch.no_grad():
            _, teacher_layers, _ = self.teacher.forward_features(
                spec_teacher,
                mask_ratio=0.0,
                return_layers=True,
            )
        top_k = min(self.cfg.top_k, len(teacher_layers))
        teacher_tokens = torch.stack([layer[:, 1:, :] for layer in teacher_layers[-top_k:]], dim=0).mean(dim=0)
        student_tokens = self.pred_head(student_x[:, 1:, :])
        cls_student = self.cls_head(student_x[:, 0])
        cls_teacher = teacher_tokens.mean(dim=1)
        return {
            "student_tokens": student_tokens,
            "teacher_tokens": teacher_tokens,
            "mask": mask,
            "cls_student": cls_student,
            "cls_teacher": cls_teacher,
        }

    def extract_clip(self, spec: torch.Tensor) -> torch.Tensor:
        return self.student.clip_embedding(spec)
