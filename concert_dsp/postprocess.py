"""Apply the SAME fixed, non-learned crowd mask to outputs from either model."""
import argparse,json,time
from pathlib import Path
from .io import read_audio,write_audio
from .dsp import mask_estimate_noise

def run(args):
    folder=Path(args.folder);records=[]
    for stem in ('vocals','instrumental'):
        raw=folder/(stem+'_raw.wav')
        if not raw.exists():raise FileNotFoundError(raw)
        source=read_audio(raw)
        t0=time.perf_counter()
        clean,stats=mask_estimate_noise(source,strength=args.strength,
                                        mask_floor=args.mask_floor,
                                        noise_seconds=args.noise_seconds)
        spent=time.perf_counter()-t0
        write_audio(folder/(stem+'_clean.wav'),clean)
        records.append({'stem':stem,'elapsed_s':spent,'mask_parameters':stats})
    (folder/'postprocess_metadata.json').write_text(json.dumps(records,indent=2))
    return records
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',required=True)
    p.add_argument('--strength',type=float,default=1.15)
    p.add_argument('--mask-floor',type=float,default=.20)
    p.add_argument('--noise-seconds',type=float,default=.35)
    print(json.dumps(run(p.parse_args()),indent=2))
