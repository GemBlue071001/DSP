"""Measure metrics for a fixed set of stem/reference pairs. No reference, no SI-SDR."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from .metrics import si_sdr
from .io import read_audio

def evaluate(args):
    folder=Path(args.folder)
    rows=[]
    for stem in ('vocals','instrumental'):
        ref=read_audio(folder/(stem+'_ref.wav'))
        raw=read_audio(folder/(stem+'_raw.wav'))
        if ref.shape!=raw.shape:raise ValueError('Aligned length required')
        before=si_sdr(ref,raw)
        clean_file=folder/(stem+'_clean.wav')
        after=si_sdr(ref,read_audio(clean_file)) if clean_file.exists() else float('nan')
        rows.append({'stem':stem,'si_sdr_raw_db':before,'si_sdr_clean_db':after,
                     'delta_db':after-before})
    print(json.dumps(rows,indent=2,allow_nan=True))
    with open(folder/'metrics.csv','w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);evaluate(p.parse_args())
