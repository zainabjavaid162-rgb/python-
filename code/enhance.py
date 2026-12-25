#!/usr/bin/env python3
"""Train/evaluate an efficient learned residual color-calibration head.

A frozen dehaze_net predicts an RGB image. A tiny 1x1 calibration head learns
a residual from baseline and hazy pixel colors, optionally incorporating
image-level means/stds or squared color features. Ridge fitting uses pixels
sampled ONLY from the original 36 training pairs. A fixed hyperparameter grid
is ranked on the four original validation pairs; the five held-out test
pairs are evaluated only after selecting and saving the head. Both baseline
and enhanced results are evaluated at the original 1024px working resolution.

Usage:
  python enhance.py --data_root ../data --ckpt ../dehaze_runs/baseline/best.pth \
    --net_file dehazing_network.py --out_dir ../dehaze_runs/enhanced
"""
from pathlib import Path
import argparse, csv, json, time, math
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from dehaze_data import find_pairs, load_pair, to_tensor
from dehaze_utils import build_model, count_parameters, psnr, ssim, tensor_to_uint8

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_root',required=True)
    p.add_argument('--ckpt',required=True)
    p.add_argument('--net_file',required=True)
    p.add_argument('--out_dir',required=True)
    p.add_argument('--train_side',type=int,default=256)
    p.add_argument('--train_pixels',type=int,default=8192)
    p.add_argument('--val_pixels',type=int,default=16384)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--device',default='auto')
    return p.parse_args()

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize()

def local_features(base,x,mode):
    local=torch.cat((base-0.5,x-0.5),dim=1)
    if mode=='quadratic':
        local=torch.cat((local,local.square()),dim=1)
    return local

def context_features(base,x):
    return torch.cat([base.mean((2,3))-0.5,x.mean((2,3))-0.5,
                      base.std((2,3),unbiased=False),x.std((2,3),unbiased=False)],dim=1)

class ResidualCalibrationHead(nn.Module):
    """A trainable residual color calibration layer; no spatial resampling."""
    def __init__(self,mode):
        super().__init__()
        assert mode in ('local','context','quadratic')
        self.mode=mode
        self.local=nn.Conv2d(12 if mode=='quadratic' else 6,3,1,bias=True)
        self.context=nn.Linear(12,3,bias=False) if mode!='local' else None

    def forward(self,base,x):
        residual=self.local(local_features(base,x,self.mode))
        if self.context is not None:
            residual=residual+self.context(context_features(base,x))[:,:,None,None]
        return (base+residual).clamp(0,1)

    @classmethod
    def from_coefficients(cls,mode,coeff,alpha):
        head=cls(mode)
        n=head.local.in_channels
        c=torch.as_tensor(coeff*alpha,dtype=torch.float32)
        with torch.no_grad():
            head.local.weight.copy_(c[:n].T[:,:,None,None])
            head.local.bias.copy_(c[-1])
            if head.context is not None: head.context.weight.copy_(c[n:-1].T)
        return head

class EnhancedDehazeNet(nn.Module):
    """Original trained network plus a separately fitted residual head."""
    def __init__(self,base,head):
        super().__init__()
        self.base=base
        self.head=head
    def forward(self,x):
        return self.head(self.base(x).clamp(0,1),x)

def csv_write(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def float3(t):
    return t.squeeze(0).permute(1,2,0).reshape(-1,3).detach().cpu().numpy()

def collect_samples(base,x,gt,n,seed):
    b=float3(base); h=float3(x); g=float3(gt)
    rng=np.random.default_rng(seed)
    ix=rng.choice(len(b),min(n,len(b)),replace=False)
    stats=context_features(base,x).detach().cpu().numpy()[0]
    return b[ix].astype(np.float64),h[ix].astype(np.float64),g[ix].astype(np.float64),stats.astype(np.float64)

def feature_matrix(sample,mode):
    b,h,gt,stats=sample
    local=np.concatenate((b-.5,h-.5),axis=1)
    if mode=='quadratic':local=np.concatenate((local,local**2),axis=1)
    if mode!='local':local=np.concatenate((local,np.broadcast_to(stats,(len(b),len(stats)))),axis=1)
    return np.concatenate((local,np.ones((len(b),1))),axis=1)

def sample_psnr(pred,gt):
    return float(-10*np.log10(max(np.mean((np.clip(pred,0,1)-gt)**2),1e-10)))

@torch.inference_mode()
def get_prediction(pair,size,model,device):
    h,g=load_pair(pair,size)
    x=to_tensor(h)[None].to(device).contiguous(memory_format=torch.channels_last)
    gt=to_tensor(g)[None].to(device).contiguous(memory_format=torch.channels_last)
    sync(device); t=time.perf_counter()
    base=model(x).clamp(0,1)
    sync(device);dt=time.perf_counter()-t
    return x,gt,base,dt

def to_numpy(t):
    return tensor_to_uint8(t[0])

def exact_psnr(a,b):
    return float(psnr(a,b).item())

@torch.inference_mode()
def evaluate_row(id,x,gt,base,head,base_time,device):
    sync(device);t=time.perf_counter()
    enhanced=head(base,x)
    sync(device);head_time=time.perf_counter()-t
    row=dict(id=int(id),hazy_psnr=exact_psnr(x,gt),hazy_ssim=float(ssim(x,gt).item()),
             baseline_psnr=exact_psnr(base,gt),baseline_ssim=float(ssim(base,gt).item()),
             enhanced_psnr=exact_psnr(enhanced,gt),enhanced_ssim=float(ssim(enhanced,gt).item()),
             baseline_time_s=float(base_time),enhancement_extra_time_s=float(head_time),
             enhanced_total_time_s=float(base_time+head_time))
    return row,enhanced

def means(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}

def save_figures(out,rows,visuals,selection,baseline_val,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#9AA6AF','#3D708F','#21865B']
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2))
    ids=[str(r['id']) for r in rows]+['Mean']; xx=np.arange(len(ids));width=.24
    for ax,metric,title,unit in [(axs[0],'psnr','PSNR','dB'),(axs[1],'ssim','SSIM','')]:
        for i,method in enumerate(('hazy','baseline','enhanced')):
            vals=[r[f'{method}_{metric}'] for r in rows]
            ax.bar(xx+(i-1)*width,vals+[np.mean(vals)],width,label=method.capitalize(),color=colors[i])
        ax.set_xticks(xx,ids);ax.set_xlabel('Held-out test image');ax.set_ylabel(unit or 'Score');ax.set_title(title)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axs[0].legend(loc='upper left',fontsize=9);fig.tight_layout()
    fig.savefig(out/'comparison_metrics.png',dpi=160);plt.close(fig)

    # Validation selection summary (not test-set tuning).
    fig,ax=plt.subplots(figsize=(9,4))
    modes=['local','context','quadratic']
    for j,mo in enumerate(modes):
        rr=[r for r in selection if r['mode']==mo]
        xx=np.arange(len(rr))
        ax.scatter(np.full(len(rr),j)+np.linspace(-.13,.13,len(rr)),[r['sample_val_psnr'] for r in rr],
                   alpha=.75,s=32,label=mo)
    ax.axhline(baseline_val,color='#777777',linestyle='--',label='Frozen baseline')
    ax.set_xticks(range(3),modes);ax.set_ylabel('Sampled validation PSNR (dB)')
    ax.set_title('Head fitting: validation-only candidate selection');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'validation_selection.png',dpi=160);plt.close(fig)

    fig,axes=plt.subplots(len(visuals),4,figsize=(12,3.1*len(visuals)),squeeze=False)
    for i,(r,h,b,e,g) in enumerate(visuals):
        labels=[f"Hazy #{r['id']}\n{r['hazy_psnr']:.2f} dB",f"Baseline\n{r['baseline_psnr']:.2f} dB",
                f"Enhanced\n{r['enhanced_psnr']:.2f} dB",'Ground truth']
        for ax,im,label in zip(axes[i],[h,b,e,g],labels):
            ax.imshow(im);ax.set_title(label,fontsize=10);ax.axis('off')
    fig.tight_layout();fig.savefig(out/'comparison_grid.png',dpi=115);plt.close(fig)

def main():
    a=parse_args();start=time.perf_counter();out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device))
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    # Only load this trusted, supplied checkpoint.
    checkpoint=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    model=build_model(a.net_file,**checkpoint['model_cfg']).to(device).eval().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['model'])
    for param in model.parameters():param.requires_grad_(False)
    max_side=int(checkpoint['args']['max_side']);train_pairs=find_pairs(Path(a.data_root)/'O-HAZY_train')
    split=checkpoint['split'];train_ids=set(split['train']);val_ids=set(split['val'])
    train=[p for p in train_pairs if p.id in train_ids];val=[p for p in train_pairs if p.id in val_ids]
    assert len(train)==36 and len(val)==4 and not train_ids&val_ids
    print(f'[setup] device={device}, threads={a.threads}, frozen epoch={checkpoint["epoch"]}, train {len(train)}, val {len(val)}, train_side={a.train_side}, eval_side={max_side}',flush=True)

    # Only train pairs contribute to the least-squares fit.
    train_samples=[]
    fit_start=time.perf_counter()
    for p in train:
        x,gt,b,dt=get_prediction(p,a.train_side,model,device)
        train_samples.append(collect_samples(b,x,gt,a.train_pixels,a.seed+p.id))
        print(f'[train] image {p.id:02d}: {len(train_samples)}/{len(train)}, frozen forward {dt:.2f}s',flush=True)
    # Full-size validation pairs are cached once; no test pairs are read here.
    val_full=[];val_samples=[]
    for p in val:
        x,gt,b,dt=get_prediction(p,max_side,model,device)
        val_full.append((p.id,x.cpu(),gt.cpu(),b.cpu(),dt))
        val_samples.append(collect_samples(b,x,gt,a.val_pixels,a.seed+p.id+1000))
        print(f'[validation] image {p.id:02d}: frozen forward {dt:.2f}s',flush=True)
    baseline_sample_val=float(np.mean([sample_psnr(b,g) for b,h,g,s in val_samples]))
    rows=[];candidates=[]
    for mode in ('local','context','quadratic'):
        matrices=[feature_matrix(s,mode) for s in train_samples]
        X=np.concatenate(matrices);Y=np.concatenate([s[2]-s[0] for s in train_samples])
        gram=(X.T@X)/len(X);rhs=(X.T@Y)/len(X)
        val_X=[feature_matrix(s,mode) for s in val_samples]
        for ridge in (1e-4,1e-3,1e-2,1e-1):
            penalty=np.eye(gram.shape[0])*ridge;penalty[-1,-1]=0
            coeff=np.linalg.solve(gram+penalty,rhs)
            for alpha in (.25,.5,.75,1.):
                train_pred=np.clip(X@(coeff*alpha)+np.concatenate([s[0] for s in train_samples]),0,1)
                train_target=np.concatenate([s[2] for s in train_samples])
                train_mse=float(np.mean((train_pred-train_target)**2))
                val_psnr=float(np.mean([sample_psnr(b+alpha*(v@coeff),g) for v,(b,h,g,s) in zip(val_X,val_samples)]))
                rec=dict(mode=mode,ridge=ridge,alpha=alpha,train_sample_mse=train_mse,
                         sample_val_psnr=val_psnr,full_val_psnr='',full_val_ssim='')
                rows.append(rec);candidates.append((rec,coeff))
    # Exact full-size PSNR/SSIM on the best six sample-ranked candidates, using validation only.
    finalists=sorted(candidates,key=lambda q:q[0]['sample_val_psnr'],reverse=True)[:6]
    for rec,coeff in finalists:
        head=ResidualCalibrationHead.from_coefficients(rec['mode'],coeff,rec['alpha']).to(device).eval()
        ps=[];ss=[]
        with torch.inference_mode():
            for i,x,g,b,_ in val_full:
                x,g,b=x.to(device),g.to(device),b.to(device)
                pred=head(b,x)
                ps.append(exact_psnr(pred,g));ss.append(float(ssim(pred,g).item()))
        rec['full_val_psnr']=float(np.mean(ps));rec['full_val_ssim']=float(np.mean(ss))
        print(f"[candidate] {rec['mode']} ridge={rec['ridge']} alpha={rec['alpha']} full val {rec['full_val_psnr']:.3f} dB / {rec['full_val_ssim']:.4f}",flush=True)
    selected,coeff=max(finalists,key=lambda q:(q[0]['full_val_psnr'],q[0]['full_val_ssim']))
    head=ResidualCalibrationHead.from_coefficients(selected['mode'],coeff,selected['alpha']).to(device).eval()
    enhanced_model=EnhancedDehazeNet(model,head)
    fit_time=time.perf_counter()-fit_start
    csv_write(out/'selection.csv',rows)
    train_base_mse=float(np.mean(np.concatenate([(s[0]-s[2])**2 for s in train_samples])))
    params=count_parameters(head);base_params=count_parameters(model)
    model_path=out/'enhanced.pth'
    torch.save(dict(base_state=model.state_dict(),head_state=head.state_dict(),model_cfg=checkpoint['model_cfg'],
                    head_mode=selected['mode'],selected=selected,split=split,baseline_epoch=checkpoint['epoch'],
                    training_args=vars(a)),model_path)
    print(f'[selected] {selected}, extra params={params}, fit+selection={fit_time:.1f}s; saved before test to {model_path.name}',flush=True)

    # Validation (exact, all pixels), then untouched test. No hyperparameter changes after this point.
    val_rows=[]
    for i,x,g,b,dt in val_full:
        row,_=evaluate_row(i,x.to(device),g.to(device),b.to(device),head,dt,device);val_rows.append(row)
    csv_write(out/'validation_metrics.csv',val_rows)
    del val_full
    test=find_pairs(Path(a.data_root)/'O-HAZY_test');assert {p.id for p in test}=={41,42,43,44,45}
    test_rows=[];visuals=[];(out/'dehazed').mkdir(exist_ok=True)
    for p in test:
        x,g,b,dt=get_prediction(p,max_side,model,device)
        r,e=evaluate_row(p.id,x,g,b,head,dt,device)
        test_rows.append(r)
        im=to_numpy(e);Image.fromarray(im).save(out/'dehazed'/f'{p.id:02d}_enhanced.png')
        visuals.append((r,to_numpy(x),to_numpy(b),im,to_numpy(g)))
        print(f"[test] {p.id}: baseline {r['baseline_psnr']:.2f}/{r['baseline_ssim']:.4f}, enhanced {r['enhanced_psnr']:.2f}/{r['enhanced_ssim']:.4f}",flush=True)
    csv_write(out/'metrics.csv',test_rows)
    test_mean=means(test_rows);val_mean=means(val_rows)
    info=dict(device=str(device),threads=a.threads,torch_version=torch.__version__,baseline_checkpoint_epoch=checkpoint['epoch'],
              train_pairs=len(train),validation_pairs=len(val),test_pairs=len(test),train_side=a.train_side,
              train_samples=int(sum(len(s[0]) for s in train_samples)),eval_max_side=max_side,
              selected=selected,baseline_parameters=base_params,head_parameters=params,enhanced_parameters=base_params+params,
              baseline_train_sample_mse=train_base_mse,enhanced_train_sample_mse=selected['train_sample_mse'],
              baseline_sample_val_psnr=baseline_sample_val,fit_and_selection_time_s=fit_time,
              val_mean=val_mean,test_mean=test_mean,
              elapsed_s=time.perf_counter()-start,
              method='Frozen baseline + learned residual color head; ridge regression; validation-only selection',
              timing_note='Original-resolution CPU baseline forward + separately measured head forward; same inference, no data loading or metric computation.')
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    save_figures(out,test_rows,visuals,rows,baseline_sample_val,selected)
    print('[summary]',json.dumps(info,indent=2),flush=True)

if __name__=='__main__':main()
