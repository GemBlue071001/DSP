import numpy as np
import torch
from concert_dsp.dsp import reconstruct_mask_one,mask_estimate_noise
from concert_dsp.simulate import generate_scene
from concert_dsp.metrics import si_sdr
from concert_dsp.unet import SmallUNet,separate_tensor

def test_identity_reconstruction():
    rng=np.random.default_rng(1)
    x=(rng.normal(size=(2,44100))*0.15).astype('float32')
    y,report=reconstruct_mask_one(x)
    assert y.shape==x.shape
    assert report['rmse']<1e-5
    assert report['max_abs_error']<1e-4

def test_simulated_crowd_snr_and_mix():
    for snr in (-5,0,5):
        s=generate_scene(seconds=1.5,crowd_snr_db=snr)
        assert abs(s['metadata']['measured_crowd_snr_db']-snr)<1e-5
        assert np.max(np.abs(s['mixture']-s['vocals']-s['instrumental']-s['crowd']))<1e-5

def test_mask_validity():
    s=generate_scene(seconds=1.5,crowd_snr_db=0)
    y,meta=mask_estimate_noise(s['mixture'])
    assert y.shape==s['mixture'].shape
    assert np.isfinite(y).all()
    assert .20<=meta['mask_min']<=meta['mask_max']<=1.0

def test_unet_shapes_and_grad():
    model=SmallUNet(base=8)
    mix=torch.randn(1,2,4096)*.03
    est=separate_tensor(model,mix)
    assert est.shape==(1,2,2,4096)
    loss=est.square().mean();loss.backward()
    assert model.final.weight.grad is not None

def test_si_sdr_consistent_scaling():
    ref=np.sin(np.linspace(0,40,2000)).astype('float32')
    e=ref+np.cos(np.linspace(0,13,2000)).astype('float32')*.1
    assert abs(si_sdr(ref,e)-si_sdr(ref,e*2))<1e-4
