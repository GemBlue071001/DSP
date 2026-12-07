"""Construct four aligned concert scenes from held-out MUSDB stems and a crowd WAV."""
import argparse
import json
from pathlib import Path

import numpy as np
from .io import read_audio, write_audio
from .metrics import snr_db
from .simulate import _echo, SR

CONDITIONS = [('no_crowd', None), ('snr_m5', -5), ('snr_p0', 0), ('snr_p5', 5)]


def create_scenes(song_dir, crowd_file, output, seconds=10, offset=0, lead=0.4):
    if seconds <= 0 or offset < 0 or lead < 0:
        raise ValueError('seconds must be positive; offset and lead must be nonnegative')
    song = Path(song_dir)
    start, size, lead_samples = round(offset * SR), round(seconds * SR), round(lead * SR)
    stems = [read_audio(song / (name + '.wav')) for name in ('vocals', 'bass', 'drums', 'other')]
    if len({x.shape for x in stems}) != 1 or start + size > stems[0].shape[-1]:
        raise ValueError('Stem lengths must match and contain the requested crop')
    stems = [np.pad(x[:, start:start + size], ((0, 0), (lead_samples, 0))) for x in stems]
    vocal = _echo(stems[0], SR)
    instrumental = _echo(stems[1] + stems[2] + stems[3], SR)
    music = vocal + instrumental
    crowd = read_audio(crowd_file)
    n = music.shape[-1]
    if crowd.shape[-1] < n:
        raise ValueError('Crowd WAV must cover the complete scene including lead-in')
    crowd = _echo(crowd[:, :n], SR)
    if np.sum(music ** 2) < 1e-12 or np.sum(crowd ** 2) < 1e-12:
        raise ValueError('Music and crowd crops must not be silent')
    levels = {name: (np.zeros_like(crowd) if db is None else
              crowd * np.sqrt(np.sum(music ** 2) / (np.sum(crowd ** 2) * 10 ** (db / 10))))
              for name, db in CONDITIONS}
    peak = max(float(np.max(np.abs(music + noise))) for noise in levels.values())
    scale = min(1.0, 0.9 / max(peak, 1e-12))
    out = Path(output)
    for name, db in CONDITIONS:
        target = out / name
        noise = levels[name]
        for filename, audio in [('mixture', music + noise), ('vocals_ref', vocal),
                                ('instrumental_ref', instrumental), ('crowd_ref', noise)]:
            write_audio(target / (filename + '.wav'), audio * scale, SR)
        metadata = {'song': str(song), 'crowd_file': str(crowd_file), 'offset_s': offset,
                    'music_seconds': seconds, 'crowd_only_lead_s': lead,
                    'sample_rate': SR, 'requested_snr_db': db,
                    'measured_snr_db': None if db is None else snr_db(music, noise),
                    'common_scale': scale, 'reverb': 'fixed synthetic three-echo impulse response',
                    'snr_definition': 'energy of vocals+instrumental / crowd over entire scene'}
        (target / 'scene_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--song-dir', required=True, help='Held-out MUSDB18-HQ song directory')
    p.add_argument('--crowd', required=True, help='Licensed crowd-only recording')
    p.add_argument('--output', default='outputs/scenes')
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--offset', type=float, default=0)
    p.add_argument('--lead', type=float, default=0.4)
    a = p.parse_args()
    print(create_scenes(a.song_dir, a.crowd, a.output, a.seconds, a.offset, a.lead))
