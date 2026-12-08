#!/usr/bin/env python3
"""Batch CalorieK inference on a *fully resolved*, row-locked CGMacros manifest.

Research only. Saves nutrition estimates, never uses nutrition labels or CGM outcomes for tuning.
Requires Python 3.10+, torch, transformers, huggingface_hub, pandas, pillow.
Model is third-party: review/model-card license and hashes prior to execution.
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--batch-size',default=8,type=int)
    a=p.parse_args()
    df=pd.read_csv(a.manifest)
    required=['row_id','participant','outer_fold','image_abs','photo_exists']
    assert set(required).issubset(df),f'Manifest lacks {set(required)-set(df)}'
    assert df.row_id.is_unique, 'Duplicate row IDs'
    if df.photo_exists.astype(str).str.lower().ne('true').any() or not df.image_abs.map(lambda x:Path(x).is_file()).all():
        raise SystemExit('Not all original photos exist; refusing partial/unmatched inference.')
    import torch, torch.nn as nn, torch.nn.functional as F
    from PIL import Image
    from transformers import AutoImageProcessor, SiglipVisionModel
    from huggingface_hub import hf_hub_download
    class NutritionHead(nn.Module):
        def __init__(self, input_dim=768):
            super().__init__()
            self.net=nn.Sequential(nn.LayerNorm(input_dim),nn.Linear(input_dim,768),nn.GELU(),
                nn.Dropout(.15),nn.Linear(768,256),nn.GELU(),nn.Dropout(.10),nn.Linear(256,5))
        def forward(self,x):return F.softplus(self.net(x))
    device='cuda' if (a.device=='auto' and torch.cuda.is_available()) else ('cpu' if a.device=='auto' else a.device)
    if device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA requested, but unavailable')
    processor=AutoImageProcessor.from_pretrained('google/siglip2-base-patch16-224')
    vision=SiglipVisionModel.from_pretrained('google/siglip2-base-patch16-224')
    head=NutritionHead()
    path=hf_hub_download('Dralkh/CalorieK','caloriek.pt')
    # Third-party checkpoint, load tensor dict only. Older model-card example passes weights_only=False.
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    vision.load_state_dict(checkpoint['vision_state'],strict=True)
    head.load_state_dict(checkpoint['head_state'],strict=True)
    vision=vision.to(device).eval();head=head.to(device).eval()
    rec=[]
    for start in range(0,len(df),a.batch_size):
        sub=df.iloc[start:start+a.batch_size]
        with torch.inference_mode():
            ims=[]
            for path_s in sub.image_abs:
                with Image.open(path_s) as im:ims.append(im.convert('RGB').copy())
            pix=processor(images=ims,return_tensors='pt').pixel_values.to(device)
            feats=vision(pixel_values=pix)
            z=feats.pooler_output if feats.pooler_output is not None else feats.last_hidden_state[:,0]
            estimates=head(z.float()).detach().cpu().numpy()
        for (_,r),v in zip(sub.iterrows(),estimates):
            rec.append({'row_id':int(r.row_id),'participant':r.participant,
                'outer_fold':int(r.outer_fold),'model':'CalorieK_SigLIP2',
                'pred_kcal':float(v[0]),'pred_mass_g':float(v[1]),
                'pred_protein_g':float(v[2]),'pred_carb_g':float(v[3]),
                'pred_fat_g':float(v[4])})
        print(f'Processed {min(start+a.batch_size,len(df))}/{len(df)}',flush=True)
    out=pd.DataFrame(rec)
    assert out.row_id.is_unique and len(out)==len(df) and out[['pred_kcal','pred_carb_g','pred_protein_g','pred_fat_g']].notna().all().all()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.out,index=False,encoding='utf-8-sig')
    print(f'WROTE {a.out}: {len(out)} rows; no labels used for inference')

if __name__=='__main__':main()
