"""Run real source models over ALL 4 supplied reference scenes, then ablate crowd mask.

Unlike run_demo.py this NEVER substitutes oracle proxy stems for model output.
Requires U-Net checkpoint or installed BS-RoFormer checkpoints.
"""
from __future__ import annotations
import argparse,csv,json,shutil,time
from pathlib import Path
from .postprocess import run as postprocess
from .metrics import si_sdr
from .io import read_audio
from .infer_unet import infer as infer_unet
from .infer_bsroformer import run as infer_bsroformer

CONDITIONS=['no_crowd','snr_m5','snr_p0','snr_p5']
def run(args):
    scenes=Path(args.scenes)
    out=Path(args.output_dir)
    rows=[]
    for condition in CONDITIONS:
        scene=scenes/condition
        if not all((scene/s).exists() for s in ('mixture.wav','vocals_ref.wav','instrumental_ref.wav')):
            raise FileNotFoundError(f'Missing scene mixture or reference: {scene}')
        target=out/args.backend/condition;target.mkdir(parents=True,exist_ok=True)
        for s in ('vocals_ref.wav','instrumental_ref.wav'):
            shutil.copyfile(scene/s,target/s)
        start=time.perf_counter()
        if args.backend=='unet':
            if not args.unet_checkpoint:raise ValueError('--unet-checkpoint required for backend=unet')
            infer_unet(argparse.Namespace(checkpoint=args.unet_checkpoint,input=str(scene/'mixture.wav'),
                                          output_dir=str(target),segment_seconds=3,cpu=args.cpu))
        else:
            infer_bsroformer(argparse.Namespace(input=str(scene/'mixture.wav'),output_dir=str(target),dry_run=False))
        separate_s=time.perf_counter()-start
        notes=postprocess(argparse.Namespace(folder=str(target),strength=1.15,mask_floor=.20,noise_seconds=.35))
        for stem in ('vocals','instrumental'):
            ref=read_audio(target/(stem+'_ref.wav'))
            raw=read_audio(target/(stem+'_raw.wav'))
            clean=read_audio(target/(stem+'_clean.wav'))
            if ref.shape!=raw.shape or ref.shape!=clean.shape:
                raise ValueError(f'Alignment mismatch; review model output delay/samples: {condition}/{stem}')
            a=si_sdr(ref,raw);b=si_sdr(ref,clean)
            rows.append({'backend':args.backend,'condition':condition,'source':stem,
                         'si_sdr_before_db':round(a,3),'si_sdr_after_db':round(b,3),
                         'delta_db':round(b-a,3),'separation_seconds':round(separate_s,3),
                         'postprocess_seconds':round(next(n['elapsed_s'] for n in notes if n['stem']==stem),3)})
    filename=out/(args.backend+'_experiment_metrics.csv');filename.parent.mkdir(exist_ok=True,parents=True)
    with open(filename,'w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print('SAVED',filename)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scenes',default='outputs/demo')
    p.add_argument('--output-dir',default='outputs/real_experiments')
    p.add_argument('--backend',required=True,choices=['unet','bsroformer'])
    p.add_argument('--unet-checkpoint',default=None)
    p.add_argument('--cpu',action='store_true')
    run(p.parse_args())
