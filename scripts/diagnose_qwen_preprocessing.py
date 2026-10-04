"""Measure saved perturbation survival through the installed Qwen preprocessing on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
from PIL import Image
import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE
from transformers import AutoProcessor

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);args=ap.parse_args()
    run=args.run.resolve();meta=json.loads((run/'manifest.json').read_text())
    assert meta['reference_face_only'] and meta['source_crop_box_native_xyxy']
    p=Path(meta['protection_run']);pm=json.loads((p/'manifest.json').read_text())
    files={Path(a['file']).stem:p/a['file'] for a in pm['artifacts']};files['clean']=p/'clean.png'
    model=ROOT/'models/Qwen-Image-Edit-2511';config=json.loads((model/'vae/config.json').read_text())
    scale=2**len(config['temperal_downsample']);processor=VaeImageProcessor(vae_scale_factor=scale*2)
    visual=AutoProcessor.from_pretrained(model/'processor',local_files_only=True).image_processor
    torch.set_num_threads(4)
    def prepare(key):
        img=Image.open(files[key]).convert('RGB').crop(meta['source_crop_box_native_xyxy'])
        cw,ch=calculate_dimensions(CONDITION_IMAGE_SIZE,img.width/img.height)
        vw,vh=calculate_dimensions(VAE_IMAGE_SIZE,img.width/img.height)
        condition=processor.resize(img,ch,cw)
        vae=processor.preprocess(img,vh,vw)
        vision=visual(images=[condition],return_tensors='pt')['pixel_values']
        return np.asarray(img).astype(float),np.asarray(condition).astype(float),vae,vision
    cache={key:prepare(key) for key in ['clean','random','protected_generator_identity','clean_q85','random_q85','protected_generator_identity_q85']}
    records=[]
    for key in ['random','protected_generator_identity','random_q85','protected_generator_identity_q85']:
        base='clean_q85' if key.endswith('_q85') else 'clean';a=cache[key];b=cache[base]
        pixel=[]
        for label,x,y in zip(['native_face_crop','condition_PIL_before_VL_processor'],a[:2],b[:2]):
            d=x-y;pixel.append({'stage':label,'size_wh':list(x.shape[1::-1]),'max_abs_channel_0_255':float(np.abs(d).max()),'mean_abs_channel_0_255':float(np.abs(d).mean()),'rms_channel_0_255':float(np.sqrt(np.mean(d*d))),'changed_pixel_fraction':float(np.any(d!=0,axis=2).mean())})
        tensors=[]
        for label,x,y in zip(['VAE_normalized_input','VL_standardized_patch_input'],a[2:],b[2:]):
            d=x-y;tensors.append({'stage':label,'shape':list(x.shape),'max_abs_tensor_difference':float(d.abs().max()),'rms_tensor_difference':float(d.square().mean().sqrt())})
        records.append({'variant':key,'matched_clean_variant':base,'full_reference_sha256':hashlib.sha256(files[key].read_bytes()).hexdigest(),'pixels':pixel,'tensors':tensors})
    result={'method':'Exact installed Diffusers PIL resizing/VAE preprocessing and local Qwen VL image processor, CPU only','source_crop_box_native_xyxy':meta['source_crop_box_native_xyxy'],'records':records,'limits':['Input differences are not encoder feature differences or prevention rates.','The VL processor follows the condition PIL resize; VAE preprocessing starts from the native cropped reference.','JPEG-protected references are compared with equally compressed clean JPEG references.','Cropping and prompt changes make this a separate consumer configuration, not an isolated causal test of other-person references.']}
    (run/'preprocessing_diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');shutil.copy2(Path(__file__),run/'diagnose_qwen_preprocessing_snapshot.py')
    print(json.dumps([{'variant':r['variant'],'condition_mae_0_255':r['pixels'][1]['mean_abs_channel_0_255'],'vae_rms':r['tensors'][0]['rms_tensor_difference']} for r in records],indent=2))


if __name__=='__main__':main()
