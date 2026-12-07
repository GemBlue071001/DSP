"""Small spectrogram U-Net predicting TWO INDEPENDENT magnitude masks.

Mask sum is not constrained to 1: crowd/noise need not be retained in either stem.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .dsp import N_FFT,HOP

def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU())
class SmallUNet(nn.Module):
    def __init__(self,channels=2,base=16):
        super().__init__()
        self.channels=channels
        self.e1=block(channels,base)
        self.e2=block(base,base*2)
        self.middle=block(base*2,base*4)
        self.d2=block(base*4+base*2,base*2)
        self.d1=block(base*2+base,base)
        self.final=nn.Conv2d(base,channels*2,1)
    def forward(self,spectrogram_magnitude):
        # input [B,C,F,T]; output [B,2,C,F,T]
        x=torch.log1p(spectrogram_magnitude.clamp_min(0))
        a=self.e1(x); b=self.e2(F.avg_pool2d(a,2,ceil_mode=True))
        m=self.middle(F.avg_pool2d(b,2,ceil_mode=True))
        m=F.interpolate(m,size=b.shape[-2:],mode='bilinear',align_corners=False)
        m=self.d2(torch.cat([m,b],dim=1))
        m=F.interpolate(m,size=a.shape[-2:],mode='bilinear',align_corners=False)
        m=self.d1(torch.cat([m,a],dim=1))
        masks=torch.sigmoid(self.final(m))
        return masks.reshape(x.shape[0],2,self.channels,*x.shape[-2:])

def separate_tensor(model,mix, n_fft=N_FFT,hop=HOP):
    """mix: [B,C,L] -> [B,2,C,L] (safe to use in train with grad)."""
    B,C,L=mix.shape
    win=torch.hann_window(n_fft,device=mix.device)
    X=torch.stft(mix.reshape(B*C,L),n_fft,hop_length=hop,
                 window=win,center=True,return_complex=True)
    Fbins,T=X.shape[-2:]
    X=X.reshape(B,C,Fbins,T)
    masks=model(X.abs())
    stems=[]
    for j in range(2):
        s=torch.istft((X*masks[:,j]).reshape(B*C,Fbins,T),n_fft,hop_length=hop,
                      window=win,center=True,length=L).reshape(B,C,L)
        stems.append(s)
    return torch.stack(stems,dim=1)
