"""Prepare a one-face target to remove alternate facial references from edits."""
import hashlib
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image, ImageOps
from build_e2e_review import managed

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-name",default="single_face_fixture_v2_20261001");args=ap.parse_args()
    if Path(args.run_name).name!=args.run_name:ap.error("Require a directory name")
    cv2.setNumThreads(4)
    paths=[ROOT/"inputs/딥페이크 사진1.jpg",ROOT/"inputs/딥페이크 사진2.jpg"]
    images=[ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in paths]
    previews=[ImageOps.contain(im,(1152,1152),Image.Resampling.LANCZOS) for im in images]
    detector=cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000)
    recognizer=cv2.FaceRecognizerSF.create(str(ROOT/"models/evaluation/face_recognition_sface_2021dec.onnx"),"")
    def detect(im):
        detector.setInputSize(im.size)
        return detector.detect(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))[1]
    def center(f):return f[:2]+f[2:4]/2
    def feature(im,f):
        return recognizer.feature(recognizer.alignCrop(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR),f)).copy()
    sf=detect(previews[0]);tf=detect(previews[1])
    assert sf is not None and tf is not None
    source=max(sf,key=lambda f:f[2]*f[3]);pw,ph=previews[1].size
    left=min(tf,key=lambda f:np.linalg.norm(center(f)-np.array([pw*.25,ph*.41])))
    right=min(tf,key=lambda f:np.linalg.norm(center(f)-np.array([pw*.71,ph*.45])))
    assert not np.allclose(left,right)
    fs=feature(previews[0],source)
    similarities={name:float(recognizer.match(fs,feature(previews[1],f),cv2.FaceRecognizerSF_FR_COSINE)) for name,f in [('left',left),('right',right)]}
    target=images[1];sx,sy=target.width/pw,target.height/ph
    cx,cy=center(left)*np.array([sx,sy]);fw,fh=left[2:4]*np.array([sx,sy])
    other_right_edges=[f[0]*sx for f in tf if not np.allclose(f,left) and center(f)[0]>center(left)[0]]
    right_boundary=int(min(other_right_edges)-4*sx) if other_right_edges else target.width
    left_boundary=int(left[0]*sx+4*sx)
    for factor in [1.8,1.6,1.4,1.2,1.1]:
        cw=min(int(fw*factor),right_boundary-left_boundary);ch=int(cw/0.75);yc=cy
        x0=max(0,min(target.width-cw,int(cx-cw/2)));y0=max(0,min(target.height-ch,int(yc-ch/2)))
        x0=max(left_boundary,min(x0,right_boundary-cw))
        box=[x0,y0,x0+cw,y0+ch];crop=target.crop(box)
        landmarks=left[4:14].reshape(5,2)*np.array([sx,sy])
        if not np.all((landmarks>=[x0,y0])&(landmarks<[x0+cw,y0+ch])):continue
        cp=ImageOps.contain(crop,(512,512),Image.Resampling.LANCZOS);faces=detect(cp)
        if faces is not None and len(faces)==1:break
    else:raise RuntimeError("Cannot prepare an unambiguous single-face crop")
    run=ROOT/"runs"/args.run_name;run.mkdir(exist_ok=False)
    crop.save(run/"target_single.png",icc_profile=target.info.get("icc_profile"))
    managed(cp).save(run/"preview_target_single.png")
    shutil.copy2(Path(__file__),run/"prepare_single_face_fixture_snapshot.py")
    record={"status":"prepared_not_generation_tested","original_source_sha256":hashlib.sha256(paths[0].read_bytes()).hexdigest(),
            "original_target_sha256":hashlib.sha256(paths[1].read_bytes()).hexdigest(),"target_crop_box_native_xyxy":box,
            "target_crop_size":list(crop.size),"target_crop_sha256":hashlib.sha256((run/"target_single.png").read_bytes()).hexdigest(),
            "detected_target_faces":1,"detection_preview_max_side":512,"target_five_landmarks_preserved":True,"full_target_face_cosines_to_source":similarities,
            "same_person_ground_truth":None,"task":"Replace the sole target face using only the separately supplied reference photograph.",
            "limits":["Cosine is descriptive and does not establish whether two faces are the same person. Human clarification is pending.",
                       "Removing other target faces isolates the available facial reference regardless of identity labels.",
                       "The original JPG files are unchanged; this is a separate cropped target fixture.",
                       "INSwapper already consumes only the selected aligned target chip; this potential full-scene confound does not invalidate its completed pilots.",
                       "Qwen/FLUX results on this fixture require fresh controls, an adjusted prompt and single-target-slot evaluation before a protection claim."]}
    (run/"manifest.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
    (run/"review.html").write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>단일 얼굴 대조 입력</title><h1>다른 얼굴 참조를 제외한 타깃</h1><p>Qwen/FLUX의 참조 입력을 분리하기 위해 사진 2의 왼쪽 인물만 별도 크롭했습니다. 원본 JPG는 변경하지 않았습니다. 이 입력의 합성 실험은 아직 실행하지 않았습니다.</p><a href="target_single.png"><img style="max-width:600px" src="preview_target_single.png"></a><p><a href="manifest.json">범위·원본 체크섬·자르기 좌표</a></p></html>')
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
