"""Run separately-trained SmallUNet checkpoint on arbitrary length audio.
Saves named two-stem outputs; weights must have been TRAINED before these are meaningful.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from .io import read_audio,write_audio
from .unet import SmallUNet,separate_tensor
from .dsp import SR

def infer(args):
    t=time.perf_counter()
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ckpt.get('sample_rate')!=SR:raise ValueError('Checkpoint sample rate mismatch')
    model=SmallUNet(base=ckpt['base']).to(device)
    model.load_state_dict(ckpt['model']);model.eval()
    audio=read_audio(args.input,SR)
    segment=int(args.segment_seconds*SR);hop=segment//2
    if segment <= 1024: raise ValueError('segment must exceed 1024 samples')
    result=np.zeros((2,2,audio.shape[-1]),np.float64)
    weights=np.zeros(audio.shape[-1],np.float64)
    with torch.inference_mode():
        for start in range(0,audio.shape[-1],hop):
            stop=min(start+segment,audio.shape[-1]); size=stop-start
            chunk=np.zeros((2,segment),np.float32);chunk[:,:size]=audio[:,start:stop]
            tensor=torch.from_numpy(chunk[None]).to(device)
            out=separate_tensor(model,tensor)[0,:,:,:size].cpu().numpy()
            # Raised-cosine with nonzero endpoints to permit seamless reconstruction.
            window=np.maximum(.05,np.hanning(max(2,size)))
            result[:,:,start:stop]+=out*window[None,None,:]
            weights[start:stop]+=window
    result/=weights[None,None,:]
    outdir=Path(args.output_dir);outdir.mkdir(parents=True,exist_ok=True)
    write_audio(outdir/'vocals_raw.wav',result[0]);write_audio(outdir/'instrumental_raw.wav',result[1])
    meta={'model':'unet_small','checkpoint':str(args.checkpoint),'input':str(args.input),
          'target_rule':'two independent learned masks; no mixture residual',
          'seconds':audio.shape[-1]/SR,'processing_seconds':time.perf_counter()-t}
    (outdir/'inference_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--input',required=True);p.add_argument('--output-dir',default='outputs/unet')
    p.add_argument('--segment-seconds',type=float,default=3.)
    p.add_argument('--cpu',action='store_true');infer(p.parse_args())
