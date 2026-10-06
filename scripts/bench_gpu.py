import time, torch, torch.nn.functional as F, sys, os
from onnx2torch import convert
R=sys.argv[1] if len(sys.argv)>1 else "models/encoders"
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
arc=convert(f"{R}/buffalo_l_w600k_r50.onnx").float().eval().requires_grad_(False).cuda()
swap=convert(f"{R}/inswapper_128.onnx").float().eval().requires_grad_(False).cuda()
emap=torch.randn(512,512,device="cuda")
tgt=torch.rand(1,3,128,128,device="cuda")
def one():
    x=torch.rand(1,3,112,112,device="cuda",requires_grad=True)
    f=F.normalize(arc(x*2-1),dim=-1); o=swap(tgt,F.normalize(f@emap,dim=-1)); g=F.normalize(arc(o[:,:,:112,8:120]*2-1),dim=-1)
    (1-(g*f.detach()).sum()).backward()
for _ in range(3): one()
torch.cuda.synchronize(); s=time.perf_counter()
for _ in range(9): one()
torch.cuda.synchronize(); print(f"{torch.cuda.get_device_name()} : 9 fwd/bwd (=1 step of 3 views x 3 shifts) = {time.perf_counter()-s:.2f}s")
