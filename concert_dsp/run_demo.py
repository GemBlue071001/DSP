"""Quick DSP-only demonstration, NO pre-trained/source separation claims.

A known synthetic source is deliberately contaminated by crowd; it is NOT
U-Net or BS-RoFormer output. This isolates spectral crowd-mask behavior.
"""
from pathlib import Path
import json,csv,time
import numpy as np
from .simulate import generate_scene
from .dsp import reconstruct_mask_one,mask_estimate_noise
from .metrics import si_sdr
from .io import write_audio


def run_demo(out='outputs/demo'):
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    rows=[];stft_checks=[]
    for level in (None,-5,0,5):
        scene=generate_scene(crowd_snr_db=level)
        key='no_crowd' if level is None else ('snr_m'+str(-level) if level<0 else 'snr_p'+str(level))
        target=output/key;target.mkdir(parents=True,exist_ok=True)
        mix=scene['mixture']; crowd=scene['crowd']
        _,identity=reconstruct_mask_one(mix)
        identity['condition']=key;stft_checks.append(identity)
        write_audio(target/'mixture.wav',mix)
        write_audio(target/'vocals_ref.wav',scene['vocals'])
        write_audio(target/'instrumental_ref.wav',scene['instrumental'])
        write_audio(target/'crowd_ref.wav',crowd)
        (target/'scene_metadata.json').write_text(json.dumps(scene['metadata'],indent=2),encoding='utf-8')
        # Toy-only proxy to test a crowd filter independently of learned separators:
        # known clean source + an arbitrary 50% crowd leak into each output.
        for name in ('vocals','instrumental'):
            ref=scene[name]
            raw=ref+.5*crowd
            t0=time.perf_counter()
            clean, maskmeta=mask_estimate_noise(raw)
            time_s=time.perf_counter()-t0
            write_audio(target/(name+'_raw.wav'),raw)
            write_audio(target/(name+'_clean.wav'),clean)
            a=si_sdr(ref,raw); b=si_sdr(ref,clean)
            rows.append({'condition':key,'source':name,'si_sdr_before_db':round(a,3),
                         'si_sdr_after_db':round(b,3),'delta_db':round(b-a,3),
                         'postprocess_seconds':round(time_s,4)})
        (target/'README.txt').write_text('TOY ORACLE CONTAMINATION: raw = known reference + 0.5*crowd; NOT model output.\n'
                                  'The mask is only a simple DSP control. Raw/clean files are same aligned samples.\n')
    with open(output/'crowd_ablation.csv','w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'stft_identity.json').write_text(json.dumps(stft_checks,indent=2),encoding='utf-8')
    (output/'EXPERIMENT_LIMITATIONS.txt').write_text(
        'Engineering validation only. The scene comprises synthesized harmonic audio + noise/claps.\n'
        'The raw separated stems are ORACLE-generated and are not U-Net/BS-RoFormer predictions.\n'
        'These scores cannot establish real concert source separation performance.\n'
        'For a real report: train U-Net; run two pretrained BS-RoFormer models; run on MUSDB/concert\n'
        'references and compute these same scores. Do not remove failed/negative delta results.\n')
    print('STFT identity:',stft_checks[0])
    for r in rows:print(r)
    print('Wrote:',output.resolve())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs/demo'); a=p.parse_args()
    run_demo(a.output)
