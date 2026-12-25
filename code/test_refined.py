#!/usr/bin/env python3
"""Reproduce inference with a fixed, already-selected detail correction."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from PIL import Image
from dehaze_data import find_pairs
from dehaze_utils import build_model,ssim
from enhance import ResidualCalibrationHead,get_prediction,to_numpy
from ssim_refine import refine,metrics,write_csv

@torch.inference_mode()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for arg in ('data_root','ckpt','net_file','refinement','out_dir'):
  p.add_argument('--'+arg,required=True)
 p.add_argument('--device',default='auto');p.add_argument('--threads',type=int,default=8)
 a=p.parse_args();torch.set_num_threads(a.threads)
 d=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device))
 ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
 cfg=json.loads(Path(a.refinement).read_text())
 assert cfg['baseline_epoch']==ck['baseline_epoch'],'Refinement belongs to a different baseline checkpoint'
 selection=(cfg['radius'],cfg['output_detail'],cfg['input_detail'])
 base=build_model(a.net_file,**ck['model_cfg']).to(d).eval().to(memory_format=torch.channels_last)
 base.load_state_dict(ck['base_state'])
 head=ResidualCalibrationHead(ck['head_mode']).to(d).eval();head.load_state_dict(ck['head_state'])
 out=Path(a.out_dir);(out/'dehazed').mkdir(parents=True,exist_ok=True)
 rows=[]
 for pair in find_pairs(Path(a.data_root)/'O-HAZY_test'):
  x,g,b,_=get_prediction(pair,1024,base,d);y=head(b,x);z=refine(y,x,selection)
  row={'id':pair.id}
  for name,t in [('hazy',x),('baseline',b),('enhanced',y),('refined',z)]:
   row[name+'_psnr'],row[name+'_ssim']=metrics(t,g,ssim)
  rows.append(row);Image.fromarray(to_numpy(z)).save(out/'dehazed'/f'{pair.id:02d}_refined.png')
  print(row,flush=True)
 write_csv(out/'metrics.csv',rows)
 result={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}
 (out/'summary.json').write_text(json.dumps({'test_mean':result,'fixed_configuration':cfg},indent=2))
 print(result)
if __name__=='__main__':main()
