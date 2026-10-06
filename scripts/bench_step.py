import io, time, sys, numpy as np, cv2
from PIL import Image, ImageOps
sys.path.insert(0,"scripts")
from native_face_detection import detect_native
cv2.setNumThreads(4)
R="runs/jpegbp_E4_sigmoid_multiq/"
img=Image.open(R+"protected_generator_identity.png").convert("RGB"); prof=img.info.get("icc_profile")
full=np.asarray(img); H,W=full.shape[:2]
x0,y0,x1,y1=1431,1852,3000,4079; m=256
cx0,cy0=(x0-m)//16*16,(y0-m)//16*16; cx1,cy1=-(-(x1+m)//16)*16,-(-(y1+m)//16)*16
crop=full[cy0:cy1,cx0:cx1]
det=cv2.FaceDetectorYN.create("models/evaluation/face_detection_yunet_2023mar.onnx","",(864,1152),.7,.3,5000)
def t(f,n=5):
    s=time.perf_counter()
    for _ in range(n): r=f()
    return (time.perf_counter()-s)/n, r
def jpg(a,q=85):
    b=io.BytesIO(); Image.fromarray(a).save(b,"JPEG",quality=q,icc_profile=prof); b.seek(0)
    o=Image.open(b).convert("RGB"); o.load(); return np.asarray(o)
tf,jf=t(lambda: jpg(full)); tc,jc=t(lambda: jpg(crop))
print(f"JPEG85 encode+decode: full {tf*1e3:.0f}ms  crop{crop.shape[1]}x{crop.shape[0]} {tc*1e3:.0f}ms")
# exactness of crop JPEG inside face ROI
a=jf[y0:y1,x0:x1].astype(int); b=jc[y0-cy0:y1-cy0,x0-cx0:x1-cx0].astype(int)
print("crop-vs-full JPEG inside ROI: max|diff|", np.abs(a-b).max(), " frac px differ", (a!=b).any(2).mean())
td,_=t(lambda: detect_native(det,cv2.cvtColor(full,cv2.COLOR_RGB2BGR)),3)
print(f"detect_native full: {td*1e3:.0f}ms")
tr,_=t(lambda: ImageOps.contain(img,(1152,1152),Image.Resampling.LANCZOS),3)
print(f"resize1152 lanczos full: {tr*1e3:.0f}ms")
tcv,_=t(lambda: cv2.cvtColor(full,cv2.COLOR_RGB2BGR),5); print(f"cvtColor full: {tcv*1e3:.0f}ms")
