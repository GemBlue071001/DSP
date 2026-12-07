"""Small U-Net supervised training on MUSDB18-HQ layout.

MUSDB18-HQ contains vocals.wav, bass.wav, drums.wav, other.wav per song.
Instrumental target is sum of those three ORIGINAL clean sources, never mixture minus predictions.
Split songs by song identity; never train on the official test subset.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from .unet import SmallUNet, separate_tensor
from .dsp import SR

STEMS=['vocals','bass','drums','other']
class MUSDBDataset(Dataset):
    def __init__(self,root,split='train',clip_seconds=2,samples_per_song=12,limit_songs=0,seed=42):
        if split!='train':
            raise ValueError('Training/validation is derived from MUSDB train; do not use test.')
        root=Path(root)/split
        self.songs=[p for p in sorted(root.iterdir()) if p.is_dir() and all((p/(s+'.wav')).exists() for s in STEMS)] if root.exists() else []
        if limit_songs:self.songs=self.songs[:limit_songs]
        if clip_seconds * SR <= 1024 or samples_per_song < 1:
            raise ValueError('clip must exceed 1024 samples and samples_per_song must be positive')
        self.clip_length=int(SR*clip_seconds)
        self.samples_per_song=samples_per_song
        self.seed=seed
        if not self.songs: raise FileNotFoundError('MUSDB18-HQ missing (expected train/<song>/vocals.wav etc.)')
        for song in self.songs:
            lengths = []
            for stem in STEMS:
                info=sf.info(str(song/(stem+'.wav')))
                lengths.append(info.frames)
                if info.samplerate!=SR or info.channels!=2:
                    raise ValueError(f'Expected stereo 44100 Hz: {song}/{stem}.wav got {info.samplerate} {info.channels}')
            if len(set(lengths)) != 1 or lengths[0] == 0:
                raise ValueError(f'Stem lengths must match and be nonzero: {song}')
    def __len__(self): return len(self.songs)*self.samples_per_song
    def __getitem__(self,idx):
        song=self.songs[idx//self.samples_per_song]
        rng=random.Random(self.seed+idx)
        info=sf.info(str(song/'vocals.wav'))
        count=max(0,info.frames-self.clip_length)
        start=rng.randint(0,count) if count>0 else 0
        audio=[]
        for stem in STEMS:
            with sf.SoundFile(str(song/(stem+'.wav'))) as f:
                f.seek(start)
                chunk=f.read(self.clip_length,dtype='float32',always_2d=True).T
            if chunk.shape[-1]<self.clip_length:
                chunk=np.pad(chunk,((0,0),(0,self.clip_length-chunk.shape[-1])))
            audio.append(chunk)
        voc=audio[0]; inst=audio[1]+audio[2]+audio[3]
        mix=voc+inst
        return torch.from_numpy(mix),torch.from_numpy(np.stack([voc,inst]))

def train(args):
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    ds=MUSDBDataset(args.data_root,limit_songs=args.limit_songs,clip_seconds=args.clip_seconds,
                    samples_per_song=args.samples_per_song,seed=args.seed)
    if len(ds.songs)<2: raise ValueError('Need >=2 songs for song-disjoint train/validation.')
    # Splitting by *song*, not crops, prevents leakage across validation.
    songs=ds.songs; cutoff=min(len(songs)-1,max(1,int(round(len(songs)*.8))))
    train_ids=[i for i in range(len(ds)) if i//ds.samples_per_song<cutoff]
    val_ids=[i for i in range(len(ds)) if i//ds.samples_per_song>=cutoff]
    if not val_ids: raise ValueError('Not enough songs after split; increase --limit-songs')
    val_loader=DataLoader(torch.utils.data.Subset(ds,val_ids),batch_size=args.batch_size,num_workers=0)
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    model=SmallUNet(base=args.base).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError('epochs and batch size must be positive')
    signature = dict(songs=[p.name for p in songs], seed=args.seed, base=args.base,
                     clip_seconds=args.clip_seconds, samples_per_song=args.samples_per_song,
                     batch_size=args.batch_size, lr=args.lr)
    best=float('inf'); log=[]; start_epoch=0
    if args.resume:
        checkpoint=torch.load(args.resume,map_location=device,weights_only=False)
        if checkpoint.get('training_signature') != signature:
            raise ValueError('Resume settings or song list differ from checkpoint')
        model.load_state_dict(checkpoint['model'])
        opt.load_state_dict(checkpoint['optimizer'])
        start_epoch=checkpoint['epoch']; best=checkpoint['best_val_l1']
        log=checkpoint['history']
        if args.epochs <= start_epoch:
            raise ValueError('--epochs is the total target and must exceed checkpoint epoch')
    (output/'split.json').write_text(json.dumps({'train':[p.name for p in songs[:cutoff]],
                                                 'validation':[p.name for p in songs[cutoff:]],
                                                 'seed':args.seed},indent=2),encoding='utf-8')
    for epoch in range(start_epoch,args.epochs):
        generator=torch.Generator().manual_seed(args.seed+epoch)
        train_loader=DataLoader(torch.utils.data.Subset(ds,train_ids),batch_size=args.batch_size,
                                shuffle=True,num_workers=0,generator=generator)
        t0=time.perf_counter(); model.train(); tr=[]
        for mix,targets in train_loader:
            mix=mix.to(device);targets=targets.to(device)
            estimates=separate_tensor(model,mix)
            loss=torch.nn.functional.l1_loss(estimates,targets)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            tr.append(float(loss.detach()))
        model.eval();vl=[]
        with torch.no_grad():
            for mix,targets in val_loader:
                pred=separate_tensor(model,mix.to(device))
                vl.append(float(torch.nn.functional.l1_loss(pred,targets.to(device))))
        metric=sum(vl)/len(vl)
        row=dict(epoch=epoch+1,train_l1=sum(tr)/len(tr),val_l1=metric,elapsed_s=time.perf_counter()-t0)
        print(row,flush=True);log.append(row)
        improved=metric<best
        best=min(best,metric)
        checkpoint={'model':model.state_dict(),'optimizer':opt.state_dict(),'base':args.base,
                    'sample_rate':SR,'epoch':epoch+1,'val_l1':metric,'best_val_l1':best,
                    'seed':args.seed,'history':log,'training_signature':signature}
        torch.save(checkpoint,output/'unet_last.pt')
        if improved: torch.save(checkpoint,output/'unet_best.pt')
        (output/'training_history.json').write_text(json.dumps(log,indent=2),encoding='utf-8')
    print('saved',output/'unet_best.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',default='datasets/musdb18hq')
    p.add_argument('--output',default='outputs/train');p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--clip-seconds',type=float,default=2.);p.add_argument('--samples-per-song',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--limit-songs',type=int,default=0)
    p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--base',type=int,default=16);p.add_argument('--cpu',action='store_true')
    p.add_argument('--resume',default=None,help='unet_last.pt; --epochs is total target epochs')
    train(p.parse_args())
