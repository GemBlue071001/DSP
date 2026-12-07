import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from concert_dsp.io import read_audio
from concert_dsp.prepare_scenes import create_scenes
from concert_dsp.train import MUSDBDataset, train


def make_song(root, name, samples=4096):
    song = root / name
    song.mkdir(parents=True)
    t = np.arange(samples) / 44100
    for i, stem in enumerate(('vocals', 'bass', 'drums', 'other')):
        a = np.stack([0.05 * np.sin((i + 1) * 300 * t)] * 2, axis=-1)
        sf.write(song / (stem + '.wav'), a, 44100, subtype='FLOAT')
    return song


def test_stems_and_scene_alignment(tmp_path):
    song = make_song(tmp_path / 'test', 'heldout', 10000)
    crowd = tmp_path / 'crowd.wav'
    rng = np.random.default_rng(7)
    sf.write(crowd, rng.normal(0, .1, (11000, 2)), 44100, subtype='FLOAT')
    out = create_scenes(song, crowd, tmp_path / 'scenes', seconds=.15, lead=.04)
    vocals = []
    for name, level in [('no_crowd', None), ('snr_m5', -5), ('snr_p0', 0), ('snr_p5', 5)]:
        d = out / name
        mix = read_audio(d / 'mixture.wav')
        v = read_audio(d / 'vocals_ref.wav'); inst = read_audio(d / 'instrumental_ref.wav')
        noise = read_audio(d / 'crowd_ref.wav')
        assert np.allclose(mix, v + inst + noise, atol=1e-6)
        meta = json.loads((d / 'scene_metadata.json').read_text())
        if level is not None: assert abs(meta['measured_snr_db'] - level) < 1e-6
        vocals.append(v)
    assert all(np.array_equal(vocals[0], x) for x in vocals[1:])


def test_dataset_rejects_unaligned_stems(tmp_path):
    song = make_song(tmp_path / 'train', 'song')
    sf.write(song / 'other.wav', np.zeros((2000, 2)), 44100)
    with pytest.raises(ValueError, match='lengths'):
        MUSDBDataset(tmp_path, clip_seconds=.05)


def test_training_resume_and_instrumental_target(tmp_path):
    for name in ('a', 'b'): make_song(tmp_path / 'data' / 'train', name)
    ds = MUSDBDataset(tmp_path / 'data', clip_seconds=.05, samples_per_song=1)
    mix, refs = ds[0]
    assert torch.allclose(mix, refs.sum(0), atol=1e-7)
    assert not torch.equal(refs[0], refs[1])
    args = argparse.Namespace(data_root=str(tmp_path / 'data'), limit_songs=0,
        clip_seconds=.05, samples_per_song=1, seed=42, batch_size=1,
        cpu=True, base=4, lr=.001, output=str(tmp_path / 'model'), epochs=1, resume=None)
    old_threads = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        train(args)
        checkpoint = Path(args.output) / 'unet_last.pt'
        args.resume = str(checkpoint); args.epochs = 2
        train(args)
    finally:
        torch.set_num_threads(old_threads)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert saved['epoch'] == 2 and len(saved['history']) == 2
    assert set(json.loads((Path(args.output) / 'split.json').read_text())['train']).isdisjoint(
        json.loads((Path(args.output) / 'split.json').read_text())['validation'])
    assert (Path(args.output) / 'unet_best.pt').exists()

def test_bsroformer_requests_learned_target(tmp_path):
    from concert_dsp.infer_bsroformer import run
    out = tmp_path / 'bs'
    run(argparse.Namespace(input='example.wav', output_dir=str(out), dry_run=True))
    data = json.loads((out / 'bsroformer_metadata.json').read_text())
    commands = {item['stem']: item['command'] for item in data['checkpoint_paths']}
    assert commands['vocals'][commands['vocals'].index('--single_stem') + 1] == 'Vocals'
    assert commands['instrumental'][commands['instrumental'].index('--single_stem') + 1] == 'Other'
