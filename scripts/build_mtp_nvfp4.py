"""Variant of the NVFP4 checkpoint whose MTP (draft) experts are NVFP4 instead of FP8. Everything else is symlinked unchanged.
The draft only proposes tokens; the target model still verifies every one."""
import json, sys, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
if len(sys.argv)!=3: raise SystemExit('usage: build_mtp_nvfp4.py NVFP4_CHECKPOINT_DIR OUTPUT_DIR')
A=Path(sys.argv[1]).resolve(); B=Path(sys.argv[2]); B.mkdir(exist_ok=True)
MT='model-mtp-fp8.safetensors'
for f in A.iterdir():
    if f.name in (MT,'config.json','hf_quant_config.json','model.safetensors.index.json'): continue
    d=B/f.name
    if not d.exists(): d.symlink_to(f.resolve())
T=load_file(A/MT); out={}; lv=torch.tensor([0,.5,1,1.5,2,3,4,6]); mid=(lv[1:]+lv[:-1])/2; err=[]
def nv(w):
    g=w.abs().max()/(6*448); b=w.reshape(w.shape[0],-1,16); s=(b.abs().amax(-1)/6/g).clamp(min=2**-9).to(torch.float8_e4m3fn)
    x=b/(s.float()[...,None]*g); q=torch.bucketize(x.abs().contiguous(),mid); r=lv[q]*x.sign()*(s.float()[...,None]*g)
    err.append(((r-b).norm()/b.norm()).item()); q=(q|((x<0).long()<<3)).reshape(w.shape).to(torch.uint8)
    return (q[:,0::2]|(q[:,1::2]<<4)).contiguous(), s, g
for k,v in T.items():
    if '.mixer.experts.' not in k: out[k]=v; continue
    p,_,n=k.rpartition('.')
    if n=='input_scale': out[k]=v/6              # amax/448 -> amax/(6*448)
    elif n=='weight':
        w=v.float()*T[p+'.weight_scale']; q,s,g=nv(w); out[k]=q; out[p+'.weight_scale']=s.contiguous(); out[p+'.weight_scale_2']=g.clone()
NEW='model-mtp-nvfp4.safetensors'; save_file(out,B/NEW,metadata={'format':'pt'})
i=json.load(open(A/'model.safetensors.index.json')); i['weight_map']={k:v for k,v in i['weight_map'].items() if v!=MT}|{k:NEW for k in out}; json.dump(i,open(B/'model.safetensors.index.json','w'))
def fix(q):
    h=0
    for k in list(q.get('quantized_layers',{})):
        if 'mtp' in k and k.endswith('mixer.experts'): q['quantized_layers'][k]={'quant_algo':'NVFP4','group_size':16}; h+=1
    return h
c=json.load(open(A/'config.json')); n=fix(c['quantization_config']); json.dump(c,open(B/'config.json','w'),indent=1)
if (A/'hf_quant_config.json').exists():
    h=json.load(open(A/'hf_quant_config.json')); m=fix(h.get('quantization',h)); json.dump(h,open(B/'hf_quant_config.json','w'),indent=1); print('hf_quant_config edited',m)
print('config edited',n,'experts tensors',len(err),'mean rel error',sum(err)/len(err))
