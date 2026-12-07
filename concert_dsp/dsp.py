"""STFT/iSTFT and simple, explainable spectral processing.

All waveforms are float32 in [channels, samples], without destructive normalization.
"""
from __future__ import annotations
import numpy as np
import torch

SR = 44100
N_FFT = 2048
HOP = 512

def _as_tensor(audio):
    x = torch.as_tensor(audio, dtype=torch.float32)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2:
        raise ValueError('audio must have shape [channels, samples]')
    if x.shape[-1] < 2:
        raise ValueError('audio too short')
    return x

def stft(audio, n_fft=N_FFT, hop=HOP):
    x = _as_tensor(audio)
    win = torch.hann_window(n_fft, periodic=True, dtype=x.dtype, device=x.device)
    return torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                      window=win, center=True, return_complex=True)

def istft(spec, length, n_fft=N_FFT, hop=HOP):
    win = torch.hann_window(n_fft, periodic=True, dtype=spec.real.dtype, device=spec.device)
    return torch.istft(spec, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                       window=win, center=True, length=length)

def reconstruct_mask_one(audio):
    """Identity mask check: uses original complex phase and exactly original length."""
    x = _as_tensor(audio)
    y = istft(stft(x), length=x.shape[-1]); err = x-y
    return y.numpy(), dict(samples_in=int(x.shape[-1]), samples_out=int(y.shape[-1]),
                           rmse=float(torch.sqrt(torch.mean(err**2))),
                           max_abs_error=float(torch.max(torch.abs(err))))

def mask_estimate_noise(audio, sr=SR, noise_start=0.0, noise_seconds=0.35,
                        strength=1.15, mask_floor=0.20):
    """Simple spectral subtraction-like mask. Assumes an initial noise-only region.

    This is NOT a crowd identification model: it may suppress music and crowd singing.
    The same parameters must be frozen across all ablation conditions.
    """
    x = _as_tensor(audio)
    if not 0 <= mask_floor <= 1: raise ValueError('mask_floor must be 0..1')
    X = stft(x)
    mag = X.abs()
    first = max(0, round(noise_start*sr/HOP))
    count = max(1, round(noise_seconds*sr/HOP))
    last = min(first+count, mag.shape[-1])
    if first >= last: raise ValueError('noise segment is outside audio')
    # Time-varying crowd like cheering can defeat this stationary estimate.
    noise_profile = torch.mean(mag[:, :, first:last], dim=-1, keepdim=True)
    preliminary = 1.0 - (strength * noise_profile / mag.clamp_min(1e-8))
    mask = preliminary.clamp(min=mask_floor, max=1.0)
    clean = istft(X * mask, length=x.shape[-1])
    return clean.numpy(), dict(mask_min=float(mask.min()), mask_mean=float(mask.mean()),
                               mask_max=float(mask.max()), noise_window_s=noise_seconds)
