"""Detect on a bounded preview and map all YuNet coordinates to native pixels."""
import cv2
import numpy as np
from PIL import Image,ImageOps


def detect_native(detector,bgr,max_side=1152):
    h,w=bgr.shape[:2]
    if max(w,h)>max_side:
        rgb=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        preview=ImageOps.contain(rgb,(max_side,max_side),Image.Resampling.LANCZOS)
        image=cv2.cvtColor(np.asarray(preview),cv2.COLOR_RGB2BGR)
    else:
        image=bgr
    ph,pw=image.shape[:2]
    detector.setInputSize((pw,ph))
    faces=detector.detect(image)[1]
    if faces is None:
        return None
    faces=faces.copy()
    faces[:,[0,2,4,6,8,10,12]]*=w/pw
    faces[:,[1,3,5,7,9,11,13]]*=h/ph
    return faces
