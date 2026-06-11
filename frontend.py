from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# LEAF / LEAF-APCEN inspired frontend
# -------------------------

def mel_filter_params(
    n_filters: int,
    min_freq: float,
    max_freq: float,
    sample_rate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    min_mel = 1127 * np.log1p(min_freq / 700.0)
    max_mel = 1127 * np.log1p(max_freq / 700.0)
    peaks_mel = torch.linspace(min_mel, max_mel, n_filters + 2)
    peaks_hz = 700 * (torch.expm1(peaks_mel / 1127))
    center_freqs = peaks_hz[1:-1] * (2 * np.pi / sample_rate)
    bandwidths = peaks_hz[2:] - peaks_hz[:-2]
    sigmas = (sample_rate / 2.0) / bandwidths
    return center_freqs, sigmas


def gabor_filters(size: int, center_freqs: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    t = torch.arange(-(size // 2), (size + 1) // 2, device=center_freqs.device)
    denominator = 1.0 / (np.sqrt(2 * np.pi) * sigmas)
    gaussian = torch.exp(torch.outer(1.0 / (2.0 * sigmas**2), -t**2))
    sinusoid = torch.exp(1j * torch.outer(center_freqs, t))
    return denominator[:, None] * sinusoid * gaussian


def gauss_windows(size: int, sigmas: torch.Tensor) -> torch.Tensor:
    t = torch.arange(0, size, device=sigmas.device)
    numerator = t * (2 / (size - 1)) - 1
    return torch.exp(-0.5 * (numerator / sigmas[:, None]) ** 2)


class GaborFilterbank(nn.Module):
    def __init__(
        self,
        n_filters: int,
        min_freq: float,
        max_freq: float,
        sample_rate: int,
        filter_size: int,
        pool_size: int,
        pool_stride: int,
        pool_init: float = 0.4,
    ) -> None:
        super().__init__()
        self.n_filters = n_filters
        self.filter_size = filter_size
        self.pool_size = pool_size
        self.pool_stride = pool_stride
        center_freqs, bandwidths = mel_filter_params(
            n_filters=n_filters,
            min_freq=min_freq,
            max_freq=max_freq,
            sample_rate=sample_rate,
        )
        self.center_freqs = nn.Parameter(center_freqs)
        self.bandwidths = nn.Parameter(bandwidths)
        self.pooling_widths = nn.Parameter(torch.full((n_filters,), float(pool_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        center_freqs = self.center_freqs.clamp(min=0.0, max=np.pi)
        z = np.sqrt(2 * np.log(2)) / np.pi
        bandwidths = self.bandwidths.clamp(min=4 * z, max=self.filter_size * z)
        filters = gabor_filters(self.filter_size, center_freqs, bandwidths)
        filters = torch.cat((filters.real, filters.imag), dim=0).unsqueeze(1)
        x = F.conv1d(x, filters, padding=self.filter_size // 2)
        x = x**2
        x = x[:, :self.n_filters] + x[:, self.n_filters:]
        pooling_widths = self.pooling_widths.clamp(min=2.0 / self.pool_size, max=0.5)
        windows = gauss_windows(self.pool_size, pooling_widths).unsqueeze(1)
        x = F.conv1d(
            x,
            windows,
            stride=self.pool_stride,
            padding=self.filter_size // 2,
            groups=self.n_filters,
        )
        return x


class SimplifyPCEN(nn.Module):
    def __init__(
        self,
        num_bands: int,
        s: float = 0.04,
        alpha: float = 0.48,
        r: float = 0.5,
        eps: float = 1e-6,
        learn_logs: bool = False,
        clamp: Optional[float] = 1e-5,
    ) -> None:
        super().__init__()
        if learn_logs:
            alpha = np.log(alpha)
            r = np.log(r)
        else:
            r = 1.0 / r
        self.learn_logs = learn_logs
        self.s = s
        self.alpha = nn.Parameter(torch.full((num_bands,), float(alpha)))
        self.r = nn.Parameter(torch.full((num_bands,), float(r)))
        self.eps = torch.as_tensor(eps)
        self.clamp = clamp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.clamp is not None:
            x = x.clamp(min=self.clamp)
        if self.learn_logs:
            s = self.s.exp() if isinstance(self.s, torch.Tensor) else np.exp(self.s)
            alpha = self.alpha.exp()
            r = self.r.exp()
        else:
            s = self.s
            alpha = self.alpha.clamp(max=1)
            r = 1.0 / self.r.clamp(min=1)
        alpha = alpha[:, None]
        r = r[:, None]
        smoother = [x[..., 0]]
        for frame in range(1, x.shape[-1]):
            smoother.append((1 - s) * smoother[-1] + s * x[..., frame])
        smoother = torch.stack(smoother, dim=-1)
        return (x**r) / ((smoother + self.eps) ** alpha)


class PCENController(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        hidden: int = 32,
        r_min: float = 0.2,
        r_max: float = 1.0,
        num_layers: int = 1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )
        self.r_min = r_min
        self.r_max = r_max

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if feats.dim() == 3:
            b, f, t = feats.shape
            x = feats.reshape(b * f, t, 1)
        else:
            raise ValueError("feats must be [B, F, T]")
        h0 = x.new_zeros(self.gru.num_layers * (2 if self.gru.bidirectional else 1), x.size(0), self.gru.hidden_size)
        out, _ = self.gru(x, h0)
        logits = self.head(out[:, -1, :])
        alpha_hat, r_hat = torch.chunk(logits, 2, dim=-1)
        alpha = torch.sigmoid(alpha_hat).reshape(b, f, 1)
        r = (self.r_min + (self.r_max - self.r_min) * torch.sigmoid(r_hat)).reshape(b, f, 1)
        return alpha, r


class SimplifyAdaptivePCEN(nn.Module):
    def __init__(
        self,
        eps: float = 1e-6,
        init_s: float = 0.04,
        clamp: Optional[float] = 1e-5,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.init_s = init_s
        self.clamp = clamp
        self.controller = PCENController(hidden=32, r_min=0.2, r_max=1.0)

    def forward(self, x_t: torch.Tensor, x_prev: Optional[torch.Tensor], m_prev: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.clamp is not None:
            x_t = x_t.clamp(min=self.clamp)
        if x_prev is None:
            x_prev = x_t
        if m_prev is None:
            m_prev = x_t
        alpha, r = self.controller(torch.cat([x_prev, x_t], dim=-1))
        m_t = (1 - self.init_s) * m_prev + self.init_s * x_t
        out = (x_t**r) / ((m_t + self.eps) ** alpha)
        return out, m_t, alpha, r


class LeafFrontend(nn.Module):
    def __init__(
        self,
        n_filters: int = 40,
        min_freq: float = 60.0,
        max_freq: float = 7800.0,
        sample_rate: int = 16000,
        window_len_ms: float = 25.0,
        hop_ms: float = 10.0,
        adaptive_pcen: bool = False,
    ) -> None:
        super().__init__()
        filter_size = int(sample_rate * window_len_ms / 1000)
        filter_size += 1 - (filter_size % 2)
        hop = int(sample_rate * hop_ms / 1000)
        self.filterbank = GaborFilterbank(
            n_filters=n_filters,
            min_freq=min_freq,
            max_freq=max_freq,
            sample_rate=sample_rate,
            filter_size=filter_size,
            pool_size=filter_size,
            pool_stride=hop,
        )
        self.adaptive_pcen = adaptive_pcen
        if adaptive_pcen:
            self.compression = SimplifyAdaptivePCEN(eps=1e-12, init_s=0.04, clamp=1e-5)
        else:
            self.compression = SimplifyPCEN(
                num_bands=n_filters,
                s=0.04,
                alpha=0.48,
                r=0.5,
                eps=1e-12,
                learn_logs=False,
                clamp=1e-5,
            )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        feats = self.filterbank(wav)
        if self.adaptive_pcen:
            feats, _, _, _ = self.compression(feats, None, None)
        else:
            feats = self.compression(feats)
        return feats

    def freeze_except_pcen(self) -> None:
        for p in self.filterbank.parameters():
            p.requires_grad = False
        for p in self.compression.parameters():
            p.requires_grad = True

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def pcen_parameters(self):
        return self.compression.parameters()

    def pcen_state(self) -> Dict[str, torch.Tensor]:
        return {name: p.detach().clone() for name, p in self.compression.named_parameters()}
