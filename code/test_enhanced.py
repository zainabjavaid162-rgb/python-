#!/usr/bin/env python3
"""Evaluate the saved enhanced checkpoint and its frozen baseline on held-out pairs."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from dehaze_data import find_pairs
from dehaze_utils import build_model,count_parameters
from enhance import ResidualCalibrationHead,EnhancedDehazeNet,get_prediction,evaluate_row,means,csv_write,to_numpy

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',required=True)
    p.add_argument('--data_root',required=True)
    p.add_argument('--net_file',required=True)
    p.add_argument('--out_dir',required=True)
    p.add_argument('--device',default='auto')
    p.add_argument('--max_side',type=int,default=1024)
    p.add_argument('--threads',type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device))
    ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    base=build_model(a.net_file,**ck['model_cfg']).to(device).eval().to(memory_format=torch.channels_last)
    base.load_state_dict(ck['base_state'])
    head=ResidualCalibrationHead(ck['head_mode']).to(device).eval()
    head.load_state_dict(ck['head_state'])
    model=EnhancedDehazeNet(base,head).eval()
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'dehazed').mkdir(exist_ok=True)
    rows=[]
    for pair in find_pairs(Path(a.data_root)/'O-HAZY_test'):
        x,g,b,dt=get_prediction(pair,a.max_side,model.base,device)
        row,pred=evaluate_row(pair.id,x,g,b,model.head,dt,device)
        Image.fromarray(to_numpy(pred)).save(out/'dehazed'/f'{pair.id:02d}_enhanced.png')
        rows.append(row)
        print(f"Image {pair.id}: baseline {row['baseline_psnr']:.2f} dB / {row['baseline_ssim']:.4f}; enhanced {row['enhanced_psnr']:.2f} dB / {row['enhanced_ssim']:.4f}",flush=True)
    csv_write(out/'metrics.csv',rows)
    summary={'device':str(device),'max_side':a.max_side,'num_test_pairs':len(rows),
             'baseline_parameters':count_parameters(base),'enhanced_parameters':count_parameters(model),
             'test_mean':means(rows),'head_mode':ck['head_mode'],'selection':ck['selected']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
