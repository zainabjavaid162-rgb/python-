#!/usr/bin/env python3
"""Validation-only residual detail refinement, preserving the existing trained color head.

Candidate selection uses only the four validation images. The test set is read
after the selected configuration is saved. A no-operation candidate is included.
"""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from dehaze_data import find_pairs
from dehaze_utils import build_model,psnr,ssim
from enhance import ResidualCalibrationHead,get_prediction,to_numpy

def parse():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data_root',required=True);p.add_argument('--ckpt',required=True);p.add_argument('--net_file',required=True);p.add_argument('--out_dir',required=True)
 p.add_argument('--device',default='auto');p.add_argument('--threads',type=int,default=8)
 return p.parse_args()

def blur(x,r):
 if r==0:return x
 return F.avg_pool2d(F.pad(x,(r,r,r,r),mode='reflect'),2*r+1,stride=1)

def refine(y,x,config):
 r,a,b=config
 if a==0 and b==0:return y
 return (y+a*(y-blur(y,r))+b*(x-blur(x,r))).clamp(0,1)

def fast_ssim(pred,gt):
 # Identical 11x11 separable Gaussian, valid output, as dehaze_utils.ssim.
 t=torch.arange(11,device=pred.device,dtype=pred.dtype)-5
 g=torch.exp(-t.square()/(2*1.5**2));g=g/g.sum();c=pred.shape[1]
 h=g.view(1,1,1,11).expand(c,1,1,11).contiguous()
 v=g.view(1,1,11,1).expand(c,1,11,1).contiguous()
 def filt(z):return F.conv2d(F.conv2d(z,h,groups=c),v,groups=c)
 mx,my=filt(pred),filt(gt)
 vx,vy=filt(pred.square())-mx.square(),filt(gt.square())-my.square()
 cov=filt(pred*gt)-mx*my
 return (((2*mx*my+.0001)*(2*cov+.0009))/((mx.square()+my.square()+.0001)*(vx+vy+.0009))).flatten(1).mean(1)

def metrics(y,g,fn=fast_ssim):
 return float(psnr(y,g).mean()),float(fn(y,g).mean())

def write_csv(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def sample_patches(x,y,g,rng,size=80,count=4):
 h,w=x.shape[-2:]
 pos=[(int(rng.integers(0,h-size+1)),int(rng.integers(0,w-size+1))) for _ in range(count)]
 return tuple(torch.cat([t[:,:,i:i+size,j:j+size] for i,j in pos],dim=0) for t in (x,y,g))

@torch.inference_mode()
def main():
 a=parse();torch.set_num_threads(a.threads)
 d=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device))
 out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
 ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
 model=build_model(a.net_file,**ck['model_cfg']).to(d).eval().to(memory_format=torch.channels_last);model.load_state_dict(ck['base_state'])
 head=ResidualCalibrationHead(ck['head_mode']).to(d).eval();head.load_state_dict(ck['head_state'])
 val_ids=set(ck['split']['val']);val=[p for p in find_pairs(Path(a.data_root)/'O-HAZY_train') if p.id in val_ids];assert len(val)==4
 configs=[(0,0.,0.)]+[(r,a,b) for r in (1,2,4) for a in (-.5,0.,.5) for b in (0.,.5,1.,2.) if (a,b)!=(0.,0.)]
 full=[];samples=[]
 print(f'[setup] {d}, {len(configs)} validation-only candidates, frozen epoch {ck["baseline_epoch"]}',flush=True)
 for p in val:
  x,g,b,dt=get_prediction(p,1024,model,d);y=head(b,x)
  # Compare fast metric against the original implementation on a small crop.
  if p==val[0]:
   z1=fast_ssim(y[:,:,:96,:96],g[:,:,:96,:96]);z2=ssim(y[:,:,:96,:96],g[:,:,:96,:96])
   print(f"[metric check] separable approximation {float(z1):.6f}, original metric {float(z2):.6f}; exact original metric is used for every finalist",flush=True)
  full.append((p.id,x.cpu(),g.cpu(),b.cpu(),y.cpu()))
  samples.append(tuple(t.to(d) for t in sample_patches(x,y,g,np.random.default_rng(42+p.id))))
  print(f'[val] {p.id} forwarded in {dt:.1f}s; enhanced metrics {metrics(y,g)}',flush=True)
 rows=[]
 # Candidate sample selection solely on validation patches.
 for c in configs:
  val_pred=[metrics(refine(y,x,c),g) for x,y,g in samples]
  rows.append(dict(radius=c[0],output_detail=c[1],input_detail=c[2],sample_psnr=float(np.mean([v[0] for v in val_pred])),sample_ssim=float(np.mean([v[1] for v in val_pred])),full_psnr='',full_ssim=''))
 # Full evaluation of no-op + top four approximate-SSIM candidates.
 base_rec=rows[0]
 top=sorted(range(1,len(rows)),key=lambda i:rows[i]['sample_ssim'],reverse=True)[:4]
 for i in [0]+top:
  r=rows[i];c=configs[i]
  v=[metrics(refine(y.to(d),x.to(d),c),g.to(d),ssim) for _,x,g,_,y in full]
  r['full_psnr']=float(np.mean([q[0] for q in v]));r['full_ssim']=float(np.mean([q[1] for q in v]))
  print('[finalist]',r,flush=True)
 finalists=[i for i in [0]+top if rows[i]['full_psnr']>=base_rec['full_psnr']-.2]
 selected=max(finalists,key=lambda i:rows[i]['full_ssim'])
 c=configs[selected];r=rows[selected]
 write_csv(out/'selection.csv',rows)
 # Save before opening any held-out test pair.
 config=dict(radius=c[0],output_detail=c[1],input_detail=c[2],selection=r,unrefined_validation=base_rec,
             enhanced_checkpoint=str(Path(a.ckpt).name),baseline_epoch=ck['baseline_epoch'],
             validation_ids=sorted(val_ids),selection_rule='Highest exact validation SSIM among finalists with PSNR within 0.2 dB of unrefined enhanced model; no-op included.')
 (out/'refinement.json').write_text(json.dumps(config,indent=2))
 print('[selected]',config,flush=True)
 def score_row(id,x,g,b,y):
  z=refine(y,x,c);vals={}
  for k,t in [('hazy',x),('baseline',b),('enhanced',y),('refined',z)]:
   p,s=metrics(t,g,ssim);vals[k+'_psnr']=p;vals[k+'_ssim']=s
  return {'id':id,**vals},z
 vr=[]
 for i,x,g,b,y in full:
  rec,z=score_row(i,x.to(d),g.to(d),b.to(d),y.to(d));vr.append(rec)
 write_csv(out/'validation_metrics.csv',vr)
 # Do not perform redundant test inference if the no-op wins: previous results already constitute evidence.
 tr=[]
 if c!=(0,0.,0.):
  (out/'dehazed').mkdir(exist_ok=True)
  for p in find_pairs(Path(a.data_root)/'O-HAZY_test'):
   x,g,b,dt=get_prediction(p,1024,model,d);y=head(b,x)
   rec,z=score_row(p.id,x,g,b,y);tr.append(rec)
   Image.fromarray(to_numpy(z)).save(out/'dehazed'/f'{p.id:02d}_refined.png')
   print('[test]',rec,flush=True)
  write_csv(out/'metrics.csv',tr)
 def mean(rs):return {k:float(np.mean([r[k] for r in rs])) for k in rs[0] if k!='id'}
 summary={'selected':config,'validation':mean(vr),'testing':mean(tr) if tr else None,'test_count':len(tr),'device':str(d)}
 (out/'summary.json').write_text(json.dumps(summary,indent=2))
 print('[summary]',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
