from pathlib import Path
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from math import gcd

def read_audio(path, sample_rate=44100):
    x,sr=sf.read(str(path),always_2d=True,dtype='float32')
    x=x.T
    if sr!=sample_rate:
        g=gcd(sr,sample_rate)
        x=resample_poly(x,sample_rate//g,sr//g,axis=-1).astype('float32')
    if x.shape[0]==1: x=np.repeat(x,2,axis=0)
    if x.shape[0]!=2: raise ValueError('Only mono/stereo supported')
    return x

def write_audio(path,audio,sr=44100):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    x=np.asarray(audio,dtype=np.float32)
    if x.ndim==1:x=x[None,:]
    if not np.isfinite(x).all():raise ValueError('NaN/inf output')
    sf.write(str(path),x.T,sr,subtype='FLOAT')
