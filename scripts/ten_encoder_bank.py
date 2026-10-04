"""Ten frozen image encoders with native-image differentiable preprocessing.

PIL/OpenCV forward transforms are exact for this wrapper. Resize/warp derivatives
use explicit surrogates; YuNet landmarks and parser argmax have no derivative.
This is an encoder experiment, not validation of ten full generator pipelines.
"""
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.transform import SimilarityTransform
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode

from run_baseline import ROOT

IDS = ["qwen_vae", "qwen_visual", "flux2_vae", "arcface_buffalo_l", "arcface_antelopev2",
       "clip_vit_h14_faceid", "eva02_clip_l14_336", "photomaker_v2_vision", "simswap_arcface", "sdxl_vae_image_edit"]
ARC = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],np.float32)
FFHQ = np.array([[192.98138,239.94708],[318.90277,240.1936],[256.63416,314.01935],[201.26117,371.41043],[313.08905,371.15118]],np.float32)


def frozen(model,device):
    return model.float().eval().requires_grad_(False).to(device)


def tensor(im,device):
    return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).unsqueeze(0).to(device=device,dtype=torch.float32)/255


def match_forward(surrogate, exact):
    return surrogate + (exact-surrogate).detach()


class TenEncoderBank:
    def __init__(self, clean_pil, device="cuda"):
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKL, AutoencoderKLFlux2, AutoencoderKLQwenImage
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
        from onnx2torch import convert
        from safetensors import safe_open
        from transformers import AutoConfig, AutoProcessor, CLIPVisionModel, CLIPVisionConfig, CLIPImageProcessor
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        self.device = device
        self.width,self.height = clean_pil.size
        self.models = {}
        self.metadata = {}
        self.detector = cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000)
        self.qwen_size = calculate_dimensions(1024*1024,self.width/self.height)
        self.condition_size = calculate_dimensions(384*384,self.width/self.height)
        self.sdxl_size = (864,1152)
        qpath = ROOT/"models/Qwen-Image-Edit-2511"
        qvae = frozen(AutoencoderKLQwenImage.from_pretrained(qpath/"vae",torch_dtype=torch.float32,local_files_only=True),device)
        self.models["qwen_vae"] = qvae
        self.qmean = torch.tensor(qvae.config.latents_mean,device=device).view(1,-1,1,1,1)
        self.qstd = torch.tensor(qvae.config.latents_std,device=device).view(1,-1,1,1,1)
        cfg = AutoConfig.from_pretrained(qpath/"text_encoder",local_files_only=True).vision_config
        cfg._attn_implementation="sdpa"
        with init_empty_weights():
            model = Qwen2_5_VisionTransformerPretrainedModel(cfg)
        index = json.loads((qpath/"text_encoder/model.safetensors.index.json").read_text())["weight_map"]
        wanted = {k:v for k,v in index.items() if k.startswith("visual.")}
        state = {}
        for filename in sorted(set(wanted.values())):
            with safe_open(qpath/"text_encoder"/filename,framework="pt",device="cpu") as f:
                for key,shard in wanted.items():
                    if shard==filename:state[key.removeprefix("visual.")]=f.get_tensor(key)
        model.load_state_dict(state,strict=True,assign=True)
        del state
        self.models["qwen_visual"] = frozen(model,device)
        self.qprocessor = AutoProcessor.from_pretrained(qpath/"processor",local_files_only=True).image_processor
        self.models["flux2_vae"] = frozen(AutoencoderKLFlux2.from_pretrained(ROOT/"models/FLUX.2-klein-4B/vae",torch_dtype=torch.float32,local_files_only=True),device)
        self.flux_processor = Flux2ImageProcessor(vae_scale_factor=32)
        flux_pre = self.flux_processor._resize_if_exceeds_area(clean_pil)
        self.flux_size = flux_pre.size
        fw,fh = self.flux_size
        self.flux_crop = (fw//32*32,fh//32*32)
        self.models["arcface_buffalo_l"] = frozen(convert(str(ROOT/"models/encoders/buffalo_l_w600k_r50.onnx")),device)
        self.models["arcface_antelopev2"] = frozen(convert(str(ROOT/"models/encoders/antelopev2_glintr100.onnx")),device)
        clipdir = ROOT/"models/encoders/CLIP-ViT-H-14"
        self.models["clip_vit_h14_faceid"] = frozen(CLIPVisionModel.from_pretrained(clipdir,torch_dtype=torch.float32,local_files_only=True),device)
        self.clip_processor = CLIPImageProcessor.from_pretrained(clipdir,local_files_only=True)
        self.clip_mean = torch.tensor(self.clip_processor.image_mean,device=device).view(1,3,1,1)
        self.clip_std = torch.tensor(self.clip_processor.image_std,device=device).view(1,3,1,1)
        photostate = torch.load(ROOT/"models/encoders/PhotoMaker-V2/photomaker-v2.bin",map_location="cpu",weights_only=True)["id_encoder"]
        photocfg = CLIPVisionConfig(hidden_size=1024,intermediate_size=4096,num_attention_heads=16,num_hidden_layers=24,patch_size=14,projection_dim=768)
        photocfg._attn_implementation="sdpa"
        photo = CLIPVisionModel(photocfg)
        photo.load_state_dict({k:v for k,v in photostate.items() if k.startswith("vision_model.")},strict=True)
        del photostate
        self.models["photomaker_v2_vision"] = frozen(photo,device)
        self.photo_processor = CLIPImageProcessor()
        self.photo_mean = torch.tensor(self.photo_processor.image_mean,device=device).view(1,3,1,1)
        self.photo_std = torch.tensor(self.photo_processor.image_std,device=device).view(1,3,1,1)
        sys.path.insert(0,str(ROOT/"third_party/PuLID_encoders"))
        os.environ["RoPE"]="1"
        from eva_clip.model import _build_vision_tower
        evacfg = json.loads((ROOT/"third_party/PuLID_encoders/eva_clip/model_configs/EVA02-CLIP-L-14-336.json").read_text())
        # Upstream has a PyTorch attention fallback when xformers is absent.
        evacfg["vision_cfg"]["xattn"] = False
        eva = _build_vision_tower(evacfg["embed_dim"],evacfg["vision_cfg"])
        evastate = torch.load(ROOT/"models/encoders/EVA02-CLIP-L-14-336/EVA02_CLIP_L_336_psz14_s6B.pt",map_location="cpu",weights_only=True)
        evastate = {k.removeprefix("visual."):v for k,v in evastate.items() if k.startswith("visual.") and not any(t in k for t in ["freqs_cos","freqs_sin"])}
        incompatible = eva.load_state_dict(evastate,strict=False)
        if incompatible.unexpected_keys or any(not any(s in k for s in ["freqs_cos","freqs_sin"]) for k in incompatible.missing_keys):
            raise RuntimeError(f"EVA weight mismatch: {incompatible}")
        del evastate
        self.models["eva02_clip_l14_336"] = frozen(eva,device)
        self.metadata["eva_rope_regenerated_buffers"] = incompatible.missing_keys
        from facexlib.parsing.bisenet import BiSeNet
        parser = BiSeNet(num_class=19)
        parser.load_state_dict(torch.load(ROOT/"models/encoders/parsing_bisenet.pth",map_location="cpu",weights_only=True),strict=True)
        self.parser = frozen(parser,device)
        sys.path.insert(0,str(ROOT/"third_party/SimSwap_encoders"))
        arcmod = importlib.import_module("models.arcface_models")
        checkpoint = ROOT/"models/encoders/simswap_arcface_checkpoint.tar"
        allowed = [arcmod.ResNet,arcmod.IRBlock,arcmod.SEBlock]
        allowed += [torch.nn.Sigmoid,torch.nn.BatchNorm2d,torch.nn.Conv2d,torch.nn.MaxPool2d,torch.nn.Dropout,
                    torch.nn.PReLU,torch.nn.BatchNorm1d,torch.nn.AdaptiveAvgPool2d,torch.nn.Sequential,torch.nn.Linear]
        with torch.serialization.safe_globals(allowed):
            simswap = torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.models["simswap_arcface"] = frozen(simswap,device)
        self.imagenet_mean = torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
        self.imagenet_std = torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
        self.models["sdxl_vae_image_edit"] = frozen(AutoencoderKL.from_pretrained(ROOT/"models/SDXL-base-1.0/vae",variant="fp16",torch_dtype=torch.float32,local_files_only=True),device)
        assert set(self.models)==set(IDS)
        self.metadata.update({"encoder_ids":IDS,"source_size":list(clean_pil.size),"qwen_size":list(self.qwen_size),
            "qwen_condition_size":list(self.condition_size),"flux_resize":list(self.flux_size),"flux_crop":list(self.flux_crop),
            "sdxl_edit_size":list(self.sdxl_size),"dtype":"float32","eva_attention":"upstream non-xformers fallback",
            "parameter_counts":{k:sum(p.numel() for p in v.parameters()) for k,v in self.models.items()},
            "limitations":["YuNet substitutes for each consumer's face detector; native geometry is freshly estimated from a max-side-1152 preview.",
                "Face alignment and parser decisions are frozen in backpropagation; gradients use bilinear warp / bicubic resize surrogates with exact PIL/OpenCV forward values.",
                "SimSwap uses FFHQ crop and nearest 112 resize with ImageNet normalization, as its 512 whole-image example.",
                "EVA uses PuLID FFHQ crop, BiSeNet labels, grayscale face and white background; this does not validate the full PuLID adapter/generator.",
                "PhotoMaker contributes the trained vision tower only; its identity fusion and generator are not part of this bank.",
                "SDXL VAE is relevant to protected image editing targets, not ordinary InstantID identity-only inputs."]})

    def prepare(self,pil):
        """Small exact forward views are cached per saved/raw/JPEG image."""
        pil = pil.convert("RGB")
        rgb = np.asarray(pil)
        preview = ImageOps.contain(pil,(1152,1152),Image.Resampling.LANCZOS)
        self.detector.setInputSize(preview.size)
        faces = self.detector.detect(cv2.cvtColor(np.asarray(preview),cv2.COLOR_RGB2BGR))[1]
        if faces is None:raise RuntimeError("No face detected for encoder preprocessing")
        face = max(faces,key=lambda f:f[2]*f[3]).copy()
        landmarks = face[4:14].reshape(5,2) * np.array([pil.width/preview.width,pil.height/preview.height],np.float32)
        views = {"face_preview_record":face.tolist(),"landmarks":landmarks.tolist(),"pil":pil}
        transform = SimilarityTransform()
        if not transform.estimate(landmarks,ARC):raise RuntimeError("Face alignment failed")
        matrices = {"arc112":transform.params[:2].astype(np.float32),"arc224":(transform.params[:2]*2).astype(np.float32)}
        ffhq = SimilarityTransform()
        if not ffhq.estimate(landmarks,FFHQ):raise RuntimeError("FFHQ alignment failed")
        matrices["simswap512"] = ffhq.params[:2].astype(np.float32)
        matrices["ffhq512"] = cv2.estimateAffinePartial2D(landmarks,FFHQ,method=cv2.LMEDS)[0]
        views["matrices"] = matrices
        views["grids"] = {}
        for key,matrix in matrices.items():
            side = 112 if key=="arc112" else 224 if key=="arc224" else 512
            # facexlib's constant is BGR (135,133,132); this array is RGB.
            border = (132,133,135) if key=="ffhq512" else (0,0,0)
            crop = cv2.warpAffine(rgb,matrix,(side,side),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=border)
            views[key] = tensor(Image.fromarray(crop),self.device)
            yy,xx = np.meshgrid(np.arange(side),np.arange(side),indexing="ij")
            coords = np.stack([xx,yy,np.ones_like(xx)],axis=-1) @ cv2.invertAffineTransform(matrix).T
            grid = np.stack([2*coords[...,0]/(pil.width-1)-1,2*coords[...,1]/(pil.height-1)-1],axis=-1)
            views["grids"][key] = torch.tensor(grid,device=self.device,dtype=torch.float32).unsqueeze(0)
        for key,size in [("qwen",self.qwen_size),("condition",self.condition_size),("sdxl",self.sdxl_size)]:
            views[key] = tensor(pil.resize(size,Image.Resampling.LANCZOS),self.device)
        flux = self.flux_processor._resize_if_exceeds_area(pil)
        views["flux_resized"] = tensor(flux,self.device)
        fw,fh = self.flux_crop
        views["flux"] = self.flux_processor.preprocess(flux,height=fh,width=fw,resize_mode="crop").to(self.device)
        views["photo_clip"] = self.photo_processor(images=[pil],return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            parsed = self.parser((views["ffhq512"]-self.imagenet_mean)/self.imagenet_std)[0].argmax(1,keepdim=True)
            background = torch.zeros_like(parsed,dtype=torch.bool)
            for label in [0,16,18,7,8,9,14,15]:background |= parsed==label
            views["eva_background"] = background
        return views

    def warped(self,x,views,key):
        approximate = F.grid_sample(x,views["grids"][key],mode="bilinear",padding_mode="zeros",align_corners=True)
        return match_forward(approximate,views[key])

    def resized(self,x,views,key):
        h,w = views[key].shape[-2:]
        approximate = resize(x,[h,w],InterpolationMode.BICUBIC,antialias=True).clamp(0,1)
        return match_forward(approximate,views[key])

    def features(self,key,x,views):
        model = self.models[key]
        if key=="qwen_vae":
            inp = self.resized(x,views,"qwen")
            return ((model.encode((2*inp-1).unsqueeze(2)).latent_dist.mode()-self.qmean)/self.qstd,)
        if key=="qwen_visual":
            inp = self.resized(x,views,"condition")
            data = self.qprocessor(images=[inp[0]*255],input_data_format="channels_first",return_tensors="pt").to(self.device)
            return (model(data.pixel_values.float(),grid_thw=data.image_grid_thw),)
        if key=="flux2_vae":
            inp = self.resized(x,views,"flux_resized")
            fw,fh = self.flux_crop
            ox,oy = (inp.shape[-1]-fw)//2,(inp.shape[-2]-fh)//2
            inp = match_forward(2*inp[:,:,oy:oy+fh,ox:ox+fw]-1,views["flux"])
            return (model.encode(inp).latent_dist.mode(),)
        if key in ("arcface_buffalo_l","arcface_antelopev2"):
            inp = self.warped(x,views,"arc112")
            return (F.normalize(model(2*inp-1),dim=-1),)
        if key=="clip_vit_h14_faceid":
            inp = self.warped(x,views,"arc224")
            return (model((inp-self.clip_mean)/self.clip_std,output_hidden_states=True).hidden_states[-2],)
        if key=="eva02_clip_l14_336":
            inp = self.warped(x,views,"ffhq512")
            gray = (inp*inp.new_tensor([.299,.587,.114]).view(1,3,1,1)).sum(1,keepdim=True).expand(-1,3,-1,-1)
            inp = torch.where(views["eva_background"],torch.ones_like(inp),gray)
            inp = resize(inp,[336,336],InterpolationMode.BICUBIC,antialias=True)
            emb,hidden = model((inp-self.photo_mean)/self.photo_std,return_all_features=False,return_hidden=True,shuffle=False)
            return (F.normalize(emb,dim=-1),*hidden)
        if key=="photomaker_v2_vision":
            short = self.photo_processor.size["shortest_edge"]
            nw,nh = (short,int(short*self.height/self.width)) if self.width<self.height else (int(short*self.width/self.height),short)
            inp = resize(x,[nh,nw],InterpolationMode.BICUBIC,antialias=True)
            size = self.photo_processor.crop_size["height"]
            oy,ox = (nh-size)//2,(nw-size)//2
            inp = (inp[:,:,oy:oy+size,ox:ox+size]-self.photo_mean)/self.photo_std
            inp = match_forward(inp,views["photo_clip"])
            return (model(inp).last_hidden_state,)
        if key=="simswap_arcface":
            inp = self.warped(x,views,"simswap512")
            inp = F.interpolate((inp-self.imagenet_mean)/self.imagenet_std,size=(112,112),mode="nearest")
            return (F.normalize(model(inp),dim=-1),)
        if key=="sdxl_vae_image_edit":
            inp = self.resized(x,views,"sdxl")
            return (model.encode(2*inp-1).latent_dist.mode()*model.config.scaling_factor,)
        raise KeyError(key)

    @staticmethod
    def loss(features,references):
        return torch.stack([(a-b).square().mean()/b.square().mean().clamp_min(1e-8) for a,b in zip(features,references)]).mean()

    def references(self,x,views):
        with torch.no_grad():
            return {key:tuple(v.detach() for v in self.features(key,x,views)) for key in IDS}
