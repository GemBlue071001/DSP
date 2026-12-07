"""Consistent scale-invariant SDR; one shared gain across stereo channels."""
import numpy as np

def si_sdr(reference, estimate, eps=1e-8):
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if ref.shape != est.shape: raise ValueError(f'shape mismatch: {ref.shape} vs {est.shape}')
    if ref.ndim == 1: ref=ref[None, :]; est=est[None, :]
    if ref.ndim != 2: raise ValueError('expected [channels, samples]')
    # Subtract mean per channel; one projection scalar for whole stereo pair.
    ref = ref - ref.mean(axis=-1, keepdims=True)
    est = est - est.mean(axis=-1, keepdims=True)
    target_energy = float(np.sum(ref*ref))
    if target_energy < eps: return float('nan')  # silent target -> report separately
    alpha = float(np.sum(est*ref)) / (target_energy+eps)
    projected = alpha*ref
    noise = est-projected
    return float(10*np.log10((np.sum(projected**2)+eps)/(np.sum(noise**2)+eps)))

def snr_db(signal, noise, eps=1e-12):
    sig=np.asarray(signal, dtype=np.float64)
    n=np.asarray(noise,dtype=np.float64)
    return float(10*np.log10((np.sum(sig**2)+eps)/(np.sum(n**2)+eps)))
