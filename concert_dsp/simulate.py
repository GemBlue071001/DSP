"""Deterministic *toy DSP test*, not a real concert/song dataset."""
from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve
from .metrics import snr_db

SR=44100

def _echo(x, sr):
    ir=np.zeros(round(.145*sr)+1, dtype=np.float64)
    ir[0]=1.
    ir[round(.037*sr)]=.20
    ir[round(.078*sr)]=.11
    ir[round(.145*sr)]=.06
    return np.asarray([fftconvolve(channel,ir)[:len(channel)] for channel in x])

def generate_scene(seconds=4, sr=SR, crowd_snr_db=None, seed=42):
    """Produces stereo mixture and clean reverberant source references.

    SNR is measured over the entire scene before a COMMON anti-clipping scale.
    First 0.4s is crowd-only for the toy noise-estimation baseline.
    """
    rng=np.random.default_rng(seed)
    n=int(seconds*sr); t=np.arange(n)/sr
    active=np.clip((t-.42)*7,0,1)*np.clip((seconds-.2-t)*5,0,1)
    syllable=(0.65+0.35*np.cos(2*np.pi*1.8*t)**2)
    f0=205+4*np.sin(2*np.pi*4.3*t)
    phase=2*np.pi*np.cumsum(f0)/sr
    singer=.27*active*syllable*sum((1/k)*np.sin(k*phase) for k in range(1,7))
    accompaniment=.12*active*sum(np.sin(2*np.pi*f*t) for f in (110,164.81,220,329.63))
    kicks=np.zeros_like(t)
    for beat in np.arange(.55,seconds-.2,.46):
        d=np.maximum(t-beat,0)
        kicks += .28*np.exp(-25*d)*np.sin(2*np.pi*(70*d+34*d*d))*(t>=beat)
    accompaniment += active*kicks
    vocals=_echo(np.stack([singer, np.roll(singer, 9)*.92]),sr)
    instrumental=_echo(np.stack([accompaniment,np.roll(accompaniment, 23)*.90]),sr)
    music=vocals+instrumental
    if crowd_snr_db is None:
        crowd=np.zeros_like(music)
    else:
        # Crowd ambience + claps. This does not imitate realistic sing-along fully.
        white=rng.normal(size=n)
        colored=np.convolve(white, np.array([1.,.7,.4,.2]), mode='same')
        cheer=.035*colored
        for clap in np.arange(.85,seconds-.1,.53):
            onset=int((clap+rng.uniform(-.05,.05))*sr)
            if onset>=n:continue
            length=min(int(.09*sr),n-onset)
            cheer[onset:onset+length]+=rng.normal(size=length)*.25*np.exp(-np.linspace(0,7,length))
        crowd0=_echo(np.stack([cheer, np.roll(cheer, 51)*.92]),sr)
        factor=np.sqrt(np.sum(music**2)/(np.sum(crowd0**2)*10**(crowd_snr_db/10)))
        crowd=crowd0*factor
    mix=music+crowd
    scale=.90/max(1., float(np.max(np.abs(mix))))
    vocals*=scale; instrumental*=scale; crowd*=scale; mix*=scale
    result=dict(mixture=mix.astype('float32'), vocals=vocals.astype('float32'),
                instrumental=instrumental.astype('float32'), crowd=crowd.astype('float32'))
    result['metadata']=dict(seed=seed, seconds=seconds, sample_rate=sr,
                            requested_crowd_snr_db=crowd_snr_db,
                            measured_crowd_snr_db=(snr_db(vocals+instrumental,crowd)
                                                    if crowd_snr_db is not None else None),
                            global_scale=scale,
                            note='Toy synthesized sources; clean references share same echo with music in mixture.')
    return result
