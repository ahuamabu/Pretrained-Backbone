from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from net.eat_like import EATLikeConfig, EATSSLStudentTeacher
from net.frontend import LeafFrontend


@dataclass
class ASDModelConfig:
    num_classes: int = 2
    n_filters: int = 40
    sample_rate: int = 16000
    frontend_adaptive_pcen: bool = False
    patch_f: int = 8
    patch_t: int = 10
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    mask_ratio: float = 0.8
    top_k: int = 4
    ema_decay: float = 0.9998
    mask_prob_random: float = 0.6
    mask_prob_freq: float = 0.2
    mask_prob_time: float = 0.2


class LeafEATBackbone(nn.Module):
    def __init__(self, cfg: ASDModelConfig) -> None:
        super().__init__()
        self.frontend = LeafFrontend(
            n_filters=cfg.n_filters,
            sample_rate=cfg.sample_rate,
            adaptive_pcen=cfg.frontend_adaptive_pcen,
        )
        eat_cfg = EATLikeConfig(
            in_chans=1,
            spec_height=cfg.n_filters,
            patch_f=cfg.patch_f,
            patch_t=cfg.patch_t,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            mask_ratio=cfg.mask_ratio,
            top_k=cfg.top_k,
            mask_prob_random=cfg.mask_prob_random,
            mask_prob_freq=cfg.mask_prob_freq,
            mask_prob_time=cfg.mask_prob_time,
        )
        self.ssl_model = EATSSLStudentTeacher(eat_cfg, ema_decay=cfg.ema_decay)

    def wave_to_spec(self, wav: torch.Tensor) -> torch.Tensor:
        spec = self.frontend(wav)
        return spec.unsqueeze(1)

    def forward_ssl(self, wav_student: torch.Tensor, wav_teacher: torch.Tensor) -> Dict[str, torch.Tensor]:
        spec_student = self.wave_to_spec(wav_student)
        spec_teacher = self.wave_to_spec(wav_teacher)
        return self.ssl_model.forward_ssl(spec_student, spec_teacher)

    def extract_clip_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        spec = self.wave_to_spec(wav)
        return self.ssl_model.extract_clip(spec)

    def freeze_frontend(self) -> None:
        self.frontend.freeze_all()

    def freeze_all_except_pcen(self) -> None:
        self.frontend.freeze_except_pcen()
        for p in self.ssl_model.parameters():
            p.requires_grad = False

    def freeze_encoder_only(self) -> None:
        for p in self.ssl_model.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        for p in self.ssl_model.parameters():
            p.requires_grad = True


class LeafEATClassifier(nn.Module):
    def __init__(self, cfg: ASDModelConfig) -> None:
        super().__init__()
        self.backbone = LeafEATBackbone(cfg)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.num_classes),
        )

    @property
    def frontend(self) -> LeafFrontend:
        return self.backbone.frontend

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        z = self.backbone.extract_clip_embedding(wav)
        return self.head(z)

    def extract_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        return self.backbone.extract_clip_embedding(wav)


def build_model(num_classes: int = 2, adaptive_pcen: bool = False) -> LeafEATClassifier:
    cfg = ASDModelConfig(num_classes=num_classes, frontend_adaptive_pcen=adaptive_pcen)
    return LeafEATClassifier(cfg)
