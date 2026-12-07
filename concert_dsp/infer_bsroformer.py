"""Strict 2-checkpoint BS-RoFormer adapter via the optional audio-separator CLI.

IMPORTANT: choosing the complementary stem of a VOCALS model would amount to a
mixture residual; therefore we run an explicit INSTRUMENTAL-target checkpoint.
Actual pretrained weights are NOT shipped with this project.
"""
from pathlib import Path
import argparse,subprocess,shutil,json,time,tempfile
from .io import read_audio,write_audio

VOCALS='bs_roformer_vocals_resurrection_unwa.ckpt'
INSTRUMENTAL='bs_roformer_instrumental_resurrection_unwa.ckpt'

def run(args):
    if not args.dry_run and not shutil.which('audio-separator'):
        raise RuntimeError('Install optional dependency first: pip install audio-separator')
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    manifest=[];start=time.perf_counter()
    # The instrumental checkpoint YAML names its learned target 'other'.
    for stem,model,native_stem in [('vocals',VOCALS,'Vocals'),('instrumental',INSTRUMENTAL,'Other')]:
        # A fresh directory prevents accidentally reading an earlier run's WAV.
        temp = tempfile.TemporaryDirectory(prefix='bsroformer_')
        dedicated=Path(temp.name)
        cmd=['audio-separator',str(Path(args.input).resolve()),
             '--model_filename',model,'--single_stem',native_stem,
             '--output_dir',str(dedicated.resolve()),'--output_format','WAV',
             '--sample_rate','44100']
        manifest.append({'stem':stem,'model_filename':model,'command':cmd,
                         'checkpoint_native_STFT':True})
        print(' '.join(cmd),flush=True)
        if args.dry_run:
            temp.cleanup()
            continue
        subprocess.run(cmd,check=True)
        files=list(dedicated.glob('*.wav'))
        if len(files)!=1:
            raise RuntimeError(f'{stem}: expected exactly one output, got {[p.name for p in files]}')
        if f'({native_stem.lower()})' not in files[0].name.lower():
            raise RuntimeError(f'Unexpected target filename: {files[0].name}')
        audio=read_audio(files[0])
        write_audio(output/(stem+'_raw.wav'),audio)
        temp.cleanup()
    meta={'architecture':'BS-RoFormer','policy':'dedicated target model for each stem; never residual',
          'weights_included':False,'checkpoint_paths':manifest,
          'processing_seconds':None if args.dry_run else time.perf_counter()-start}
    (output/'bsroformer_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    print(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output-dir',default='outputs/bsroformer')
    p.add_argument('--dry-run',action='store_true');run(p.parse_args())
