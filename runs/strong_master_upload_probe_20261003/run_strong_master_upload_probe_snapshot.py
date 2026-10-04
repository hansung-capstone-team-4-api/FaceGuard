"""Scale accepted native perturbation; compare paired upload-like inputs and swaps.

No optimization or real Instagram upload. Native appearance is intentionally not
assumed acceptable; judge postprocessed images separately with matched controls.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageCms, ImageOps

ROOT=Path(__file__).resolve().parents[1]
os.environ['TORCH_HOME']=str(ROOT/'models/torch_cache')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    run=ROOT/'runs/strong_master_upload_probe_20261003';run.mkdir(exist_ok=False)
    inputs=run/'inputs';inputs.mkdir();masters=run/'native_masters';masters.mkdir()
    shutil.copy2(Path(__file__),run/'run_strong_master_upload_probe_snapshot.py')
    old=ROOT/'runs/protection_inswapper_e2e_sparse4_20261001'
    accepted=old/'protected_generator_identity.png'
    assert sha(accepted)=='e8682183587fd20293c06e1fab050cde79bd37fdf4239e729f4d58b2b39ba8a2'
    original_paths=[ROOT/'inputs/딥페이크 사진1.jpg',ROOT/'inputs/딥페이크 사진2.jpg',accepted]
    originals={str(p):sha(p) for p in original_paths}
    clean_im=Image.open(old/'clean.png').convert('RGB');clean=np.asarray(clean_im).astype(np.int16)
    source=ImageOps.exif_transpose(Image.open(original_paths[0])).convert('RGB')
    assert np.array_equal(clean,np.asarray(source))
    profile=source.info['icc_profile'];assert clean_im.info['icc_profile']==profile
    delta=np.asarray(Image.open(accepted).convert('RGB')).astype(np.int16)-clean
    assert np.ptp(delta,axis=2).max()==0 and abs(delta).max()==4
    support=delta[:,:,0]!=0;assert support.mean()<=.001
    rng=np.random.default_rng(20261003)
    random=np.zeros(support.shape,np.int16);random[support]=rng.choice([-16,16],int(support.sum()))
    candidates={'clean':np.zeros_like(random),'previous':delta[:,:,0],'amp8':2*delta[:,:,0],'amp16':4*delta[:,:,0],'random16':random}
    srgb=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))
    srgb_bytes=srgb.tobytes();source_profile=ImageCms.ImageCmsProfile(io.BytesIO(profile))
    state={'status':'running','stage':'prepare_native_and_posting_inputs','completed_generations':0,
           'planned_generations':15,'original_hashes':originals,'new_optimization_performed':False,
           'actual_instagram_upload_performed':False,'native_audit':[]}
    def save(): (run/'progress.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    def stage(name,argv):
        state['stage']=name;save();print(name,flush=True)
        with (run/(name+'.log')).open('w') as f:
            r=subprocess.run([sys.executable,*argv],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(name+' failed; see log')
    save();artifacts=[]
    try:
        for key,d in candidates.items():
            d=np.clip(d,-clean.min(2),255-clean.max(2))
            rgb=(clean+d[:,:,None]).astype(np.uint8)
            assert np.ptp(rgb.astype(np.int16)-clean,axis=2).max()==0
            assert np.any(rgb.astype(np.int16)-clean,axis=2).mean()<=.001
            native=Image.fromarray(rgb)
            if key in ['amp8','amp16','random16']:
                native_path=masters/(key+'.png');native.save(native_path,icc_profile=profile)
            else:native_path=old/('clean.png' if key=='clean' else 'protected_generator_identity.png')
            state['native_audit'].append({'variant':key,'max_channel_change':int(abs(d).max()),
                                         'changed_pixel_fraction':float((d!=0).mean()),'master':str(native_path),
                                         'sha256':sha(native_path),'note':'Stronger native copies are not appearance accepted; not newly optimized'})
            post=ImageCms.profileToProfile(native,source_profile,srgb,outputMode='RGB').resize((1080,1440),Image.Resampling.LANCZOS)
            for suffix in ['','_q85','_resize864_q85']:
                image=post
                if suffix=='_resize864_q85':image=post.resize((864,1152),Image.Resampling.LANCZOS)
                if suffix:
                    stream=io.BytesIO();image.save(stream,format='JPEG',quality=85,subsampling=2,icc_profile=srgb_bytes)
                    stream.seek(0);image=Image.open(stream).convert('RGB');image.load()
                filename=key+suffix+'.png';path=inputs/filename
                image.save(path,icc_profile=srgb_bytes)
                artifacts.append({'file':filename,'sha256':sha(path),'role':'decoded input after explicit processing; PNG container does not undo JPEG loss'})
            print('prepared '+key,flush=True)
        meta={'status':'completed','arguments':{'epsilon':16,'quality_profile':'native_strength_probe','modes':[]},
              'export_size':[1080,1440],'artifacts':artifacts,
              'scope':'Amplitude scaling of accepted sparse4 native delta, same support and image pair. No new adversarial optimization. ICC-managed sRGB before resize. JPEG quality85/subsampling420 is an assumed local upload stress, not Instagram measurement.'}
        (inputs/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
        stage('synthesis',['scripts/run_inswapper_test.py',str(inputs),'--run-name','strong_master_upload_probe_inswapper_20261003','--variants',*[Path(a['file']).stem for a in artifacts]])
        synth=ROOT/'runs/strong_master_upload_probe_inswapper_20261003'
        stage('evaluation',['scripts/evaluate.py',str(synth)])
        metrics=json.loads((synth/'metrics.json').read_text());assert metrics['evaluated_manifest_status']=='completed' and len(metrics['results'])==15
        scores={r['variant']:r['faces']['left']['cosine_to_source_photo1'] for r in metrics['results']}
        state.update(stage='paired_posting_quality',completed_generations=15);save()
        import cv2
        import lpips
        import torch
        from skimage.metrics import structural_similarity
        from native_face_detection import detect_native
        torch.set_num_threads(8);cv2.setNumThreads(4)
        net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval().requires_grad_(False)
        detector=cv2.FaceDetectorYN.create(str(ROOT/'models/evaluation/face_detection_yunet_2023mar.onnx'),'',(1080,1440),.7,.3,5000)
        base=np.asarray(Image.open(inputs/'clean.png'))
        face=max(detect_native(detector,cv2.cvtColor(base,cv2.COLOR_RGB2BGR)),key=lambda f:f[2]*f[3])
        x,y,w,h=face[:4];box=[max(0,int(x-.1*w)),max(0,int(y-.1*h)),min(1080,int(x+1.1*w)),min(1440,int(y+1.1*h))]
        def tensor(z):return torch.tensor(z.copy()).permute(2,0,1)[None].float()/127.5-1
        quality=[]
        for suffix in ['','_q85','_resize864_q85']:
            a=np.asarray(Image.open(inputs/('clean'+suffix+'.png'))).astype(np.int16)
            scale=a.shape[1]/1080; x0,y0,x1,y1=[round(v*scale) for v in box]
            for key in ['previous','amp8','amp16','random16']:
                b=np.asarray(Image.open(inputs/(key+suffix+'.png'))).astype(np.int16);d=b-a
                with torch.inference_mode():distance=float(net(tensor(a[y0:y1,x0:x1]),tensor(b[y0:y1,x0:x1])))
                quality.append({'variant':key+suffix,'matched_clean':'clean'+suffix,'face_lpips':distance,
                                'whole_ssim':float(structural_similarity(a,b,data_range=255,channel_axis=2)),
                                'whole_mae_8bit':float(abs(d).mean()),'max_channel_difference':int(abs(d).max())})
            for key in ['clean','previous','amp8','amp16']:
                im=Image.open(inputs/(key+suffix+'.png')).convert('RGB')
                im.crop((x0,y0,x1,y1)).save(run/(key+suffix+'_face.png'),icc_profile=srgb_bytes)
        assert all(sha(Path(p))==v for p,v in originals.items())
        summary={'status':'completed','completed_generations':15,'new_scaled_outputs':6,'control_outputs':9,
                 'scores':scores,'quality':quality,'native_audit':state['native_audit'],'originals_unchanged':True,
                 'new_optimizer_run':False,'instagram_uploaded':False,'appearance_accepted_by_user':False,
                 'limits':['One photo pair, INSwapper/YuNet only.','Sparse4 delta scaled 2x and4x; not a newly optimized strong perturbation.','Matched clean undergoes identical color conversion, resizing and JPEG.','Identity score is not a protection rate; LPIPS is not certified invisibility.','Native masters above4 are unaccepted; final posted appearance must be reviewed.']}
        (run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        state.update(status='completed',stage='completed');save()
        print(json.dumps({'scores':scores,'quality':quality},ensure_ascii=False),flush=True)
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
