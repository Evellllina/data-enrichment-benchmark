import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import copy
import hashlib
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset,DataLoader
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import ops
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

from protocol import batches,digest,dump,read

PACKAGE_VERSION="3.0.0"
PIN="8.3.200"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    cv2.setNumThreads(0)


def native(rle):
    return {**rle,"counts":rle["counts"].encode("ascii") if isinstance(rle["counts"],str) else rle["counts"]}


def distort(im,uid,mode,seed):
    if mode=="clean":
        return im
    if mode.startswith("noise"):
        sigma=float(mode.removeprefix("noise"))
        key=int(hashlib.sha256(f"{seed}:{uid}:{mode}".encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(key)
        return np.clip(im.astype(np.float32)+rng.normal(0,sigma,im.shape),0,255).astype(np.uint8)
    if mode=="blur5":
        return cv2.GaussianBlur(im,(5,5),1.2)
    if mode=="dark":
        return np.clip(im.astype(np.float32)*.65,0,255).astype(np.uint8)
    raise ValueError(mode)


class SegDataset(Dataset):
    def __init__(self,rows,size,mode="clean",seed=42,targets=True):
        self.rows=rows
        self.size=size
        self.mode=mode
        self.seed=seed
        self.targets=targets

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        im=cv2.imread(r["path"],cv2.IMREAD_COLOR)
        if im is None or im.shape[:2]!=(self.size,self.size):
            raise ValueError(f"Prepared file invalid: {r['uid']}")
        im=distort(im,r["uid"],self.mode,self.seed)
        image=torch.from_numpy(np.ascontiguousarray(im[:,:,::-1].transpose(2,0,1)))
        masks=[]
        boxes=[]
        if self.targets:
            for obj in r["masks"]:
                low=mu.decode(native(obj["train_segmentation"]))
                masks.append(low.astype(np.uint8))
                x,y,w,h=obj["bbox"]
                boxes.append([(x+w/2)/self.size,(y+h/2)/self.size,w/self.size,h/self.size])
        return image,torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),torch.from_numpy(np.stack(masks) if masks else np.empty((0,self.size//4,self.size//4),np.uint8)),i


def collate(items):
    images,boxes,masks,ids=zip(*items)
    idx=torch.cat([torch.full((len(b),),i,dtype=torch.long) for i,b in enumerate(boxes)])
    return dict(img=torch.stack(images),bboxes=torch.cat(boxes),masks=torch.cat(masks),batch_idx=idx,cls=torch.zeros((len(idx),1))),list(ids)


def to_device(batch,device):
    return {k:(v.to(device,non_blocking=True).float()/255 if k=="img" else v.to(device,non_blocking=True)) for k,v in batch.items()}


class StepSampler:
    def __init__(self,n,batch,seed,start,stop):
        self.params=(n,batch,seed,start,stop)
    def __iter__(self):
        return batches(*self.params)
    def __len__(self):
        return self.params[-1]-self.params[-2]


def loader(rows,cfg,mode="clean",start=None,stop=None):
    ds=SegDataset(rows,cfg["size"],mode,cfg["seed"],targets=(mode=="clean"))
    params=dict(dataset=ds,num_workers=cfg["workers"],pin_memory=True,collate_fn=collate,
                generator=torch.Generator().manual_seed(cfg["seed"]))
    if start is not None:
        return DataLoader(**params,batch_sampler=StepSampler(len(ds),cfg["batch"],cfg["seed"],start,stop))
    return DataLoader(**params,batch_size=cfg["eval_batch"],shuffle=False)


def make_model(cfg):
    seed_all(cfg["seed"])
    src=YOLO(cfg["initial_weights"]).model
    model=SegmentationModel(copy.deepcopy(src.yaml),ch=3,nc=1,verbose=False)
    model.load(src)
    model.names={0:"grape"}
    model.args=get_cfg(overrides=dict(task="segment",overlap_mask=False,box=7.5,cls=.5,dfl=1.5,mask_ratio=4))
    return model.to("cuda")


def gt_coco(rows):
    coco=COCO()
    images=[]
    anns=[]
    for i,r in enumerate(rows,1):
        images.append(dict(id=i,file_name=r["uid"],height=r["size"],width=r["size"]))
        for obj in r["masks"]:
            anns.append(dict(id=len(anns)+1,image_id=i,category_id=1,bbox=obj["bbox"],
                             segmentation=obj["segmentation"],area=obj["area"],iscrowd=0))
    coco.dataset=dict(info={},licenses=[],images=images,annotations=anns,categories=[dict(id=1,name="grape")])
    coco.createIndex()
    return coco


def coco_stats(gt,preds,kind):
    keys=["map50_95","map50","map75","map_small","map_medium","map_large","ar1","ar10","ar100","ar_small","ar_medium","ar_large"]
    if not preds:
        return {f"{kind}_{k}":0.0 for k in keys}
    records=[{k:v for k,v in p.items() if k not in ({"bbox"} if kind=="mask" else {"segmentation"})} for p in preds]
    dt=gt.loadRes(records)
    evaluator=COCOeval(gt,dt,"segm" if kind=="mask" else "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {f"{kind}_{k}":float(v) if v>=0 else None for k,v in zip(keys,evaluator.stats)}


def evaluate(model,rows,cfg,mode="clean",calculate_loss=True):
    model.eval()
    predictions=[]
    parts=np.zeros(4,np.float64)
    device=torch.device("cuda")
    total=0
    with torch.inference_mode():
        for batch,ids in loader(rows,cfg,mode):
            batch=to_device(batch,device)
            with torch.autocast("cuda",enabled=cfg["amp"]):
                preds=model(batch["img"])
                if calculate_loss and mode=="clean":
                    _,items=model.loss(batch,preds)
                    parts+=items.detach().float().cpu().numpy()*len(ids)
            total+=len(ids)
            raw=preds[0].float()
            proto=preds[1][-1].float()
            dets=non_max_suppression(raw,conf_thres=.001,iou_thres=.7,nc=1,max_det=100,max_time_img=5.0)
            for j,(det,i) in enumerate(zip(dets,ids)):
                if not len(det):
                    continue
                masks=ops.process_mask(proto[j],det[:,6:],det[:,:4],(cfg["size"],cfg["size"]),upsample=True)
                for d,m in zip(det.cpu().numpy(),masks.cpu().numpy()):
                    rle=mu.encode(np.asfortranarray(m,dtype=np.uint8))
                    rle["counts"]=rle["counts"].decode("ascii")
                    x1,y1,x2,y2=np.clip(d[:4],0,cfg["size"])
                    predictions.append(dict(image_id=i+1,category_id=1,score=float(d[4]),bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],segmentation=rle))
    gt=gt_coco(rows)
    metrics={**coco_stats(gt,predictions,"mask"),**coco_stats(gt,predictions,"box")}
    if calculate_loss and mode=="clean":
        metrics.update({f"val_{k}_loss":float(v/total) for k,v in zip(("box","seg","cls","dfl"),parts)})
    metrics.update(images=len(rows),instances=sum(len(r["masks"]) for r in rows),predicted_instances=len(predictions))
    return metrics


def save_pt(filename,value):
    filename=Path(filename)
    tmp=filename.with_name(filename.name+".tmp")
    torch.save(value,tmp)
    os.replace(tmp,filename)


def model_state(model):
    return {k:v.detach().cpu() for k,v in model.state_dict().items()}


def save_inference(model,path):
    export=copy.deepcopy(model).cpu().float().eval()
    if hasattr(export,"criterion"):
        del export.criterion
    export.args=vars(export.args) if not isinstance(export.args,dict) else export.args
    save_pt(path,dict(model=export,train_args=export.args,epoch=-1,optimizer=None,version=PIN))


def lr_at(step,cfg):
    if cfg["warmup_steps"] and step<=cfg["warmup_steps"]:
        return cfg["lr"]*(.1+.9*step/cfg["warmup_steps"])
    x=(step-cfg["warmup_steps"])/max(1,cfg["steps"]-cfg["warmup_steps"])
    return cfg["lr"]*(cfg["final_lr_ratio"]+(1-cfg["final_lr_ratio"])*.5*(1+math.cos(math.pi*x)))


def ckpt_state(model,opt,scaler,step,history,window,best,elapsed,skipped,config_hash,peak):
    return dict(model=model_state(model),optimizer=opt.state_dict(),scaler=scaler.state_dict(),step=step,
                history=history,window=window,best=best,elapsed=elapsed,skipped=skipped,config_hash=config_hash,peak=peak,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                numpy_rng=np.random.get_state(),python_rng=random.getstate())


def run(data,spec,out,cfg,resume=False,robust=True,final_test=False):
    if ultralytics.__version__!=PIN:
        raise RuntimeError(f"Expected ultralytics=={PIN}, got {ultralytics.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if not (0<=cfg["warmup_steps"]<cfg["steps"] and cfg["eval_every"]>0 and cfg["save_every"]>0):
        raise ValueError("Invalid step schedule")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    run_config={**cfg,"data":spec,"version":PACKAGE_VERSION,"robust":robust,"final_test":final_test}
    h=digest(run_config)
    meta=out/"config.json"
    checkpoint=out/"resume.pt"
    if (out/"complete.json").exists():
        if read(meta)["hash"]!=h:
            raise ValueError(f"Completed run has different config: {out}")
        (out/"resume.pt").unlink(missing_ok=True)
        print(f"Already complete: {out}")
        return read(out/"final_metrics.json")
    if meta.exists():
        if read(meta)["hash"]!=h:
            raise ValueError(f"Existing run has different config: {out}")
        if not resume:
            raise FileExistsError(f"Set RESUME=True to continue: {out}")
    else:
        dump(meta,dict(hash=h,config=run_config))
    (out/"environment.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True),encoding="utf-8")
    hardware=dict(gpu=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                  torch=torch.__version__,cuda=torch.version.cuda)
    devices=read(out/"hardware.json") if (out/"hardware.json").exists() else []
    if hardware not in devices:
        dump(out/"hardware.json",devices+[hardware])
    if shutil.disk_usage(out).free<120*1024**2:
        print("Warning: less than 120 MiB free; check Drive quota separately")
    if hashlib.sha256(Path(cfg["initial_weights"]).read_bytes()).hexdigest()!=cfg["initial_sha256"]:
        raise ValueError("Initial checkpoint hash mismatch")
    model=make_model(cfg)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=cfg["amp"])
    start,history,window,best,elapsed,skipped,peak=0,[],[], -1.0,0.0,0,0
    if checkpoint.exists():
        if not resume:
            raise FileExistsError(checkpoint)
        ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if ck["config_hash"]!=h:
            raise ValueError("Checkpoint config mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start,history,window,best,elapsed,skipped,peak=[ck[k] for k in ("step","history","window","best","elapsed","skipped","peak")]
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        del ck
    torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    print(f"Train={len(data['train'])}, val={len(data['val'])}, steps={start}/{cfg['steps']}, batch={cfg['batch']}",flush=True)
    for step,(batch,_) in enumerate(loader(data["train"],cfg,start=start,stop=cfg["steps"]),start+1):
        model.train()
        batch=to_device(batch,torch.device("cuda"))
        lr=lr_at(step,cfg)
        for group in opt.param_groups:
            group["lr"]=lr
        for attempt in range(6):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",enabled=cfg["amp"]):
                loss,items=model(batch)
                loss=loss.sum()/cfg["batch"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            before=scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10)
            scaler.step(opt)
            scaler.update()
            if not cfg["amp"] or scaler.get_scale()>=before:
                break
            skipped+=1
        else:
            raise FloatingPointError("Too many AMP overflow retries")
        values=items.detach().float().cpu().tolist()
        window.append(values)
        if step%25==0 or step==1:
            print(f"step {step}/{cfg['steps']} loss={sum(values):.4f}, lr={lr:.6g}",flush=True)
        if step%cfg["eval_every"]==0 or step==cfg["steps"]:
            metrics=evaluate(model,data["val"],cfg)
            avg=np.mean(window,axis=0)
            peak=max(peak,torch.cuda.max_memory_allocated())
            row=dict(step=step,images_seen=step*cfg["batch"],equivalent_epochs=step*cfg["batch"]/len(data["train"]),
                     lr=lr,elapsed_s=elapsed+time.perf_counter()-t0,peak_vram_bytes=peak,amp_retries=skipped,
                     **{f"train_{k}_loss":float(v) for k,v in zip(("box","seg","cls","dfl"),avg)},**metrics)
            history.append(row)
            window=[]
            score=metrics["mask_map50_95"]
            if score is None:
                raise ValueError("Validation has no evaluable masks")
            if score>best:
                best=score
                save_inference(model,out/"best.pt")
                dump(out/"best_metrics.json",row)
            print(row,flush=True)
        if step%cfg["save_every"]==0 or step%cfg["eval_every"]==0 or step==cfg["steps"]:
            peak=max(peak,torch.cuda.max_memory_allocated())
            save_pt(checkpoint,ckpt_state(model,opt,scaler,step,history,window,best,elapsed+time.perf_counter()-t0,skipped,h,peak))
            dump(out/"history.json",history)
    save_inference(model,out/"last.pt")
    final=history[-1]
    assert final["step"]==cfg["steps"]
    dump(out/"final_metrics.json",final)
    if robust:
        noise={"clean":{k:v for k,v in final.items() if k.startswith(("mask_","box_"))}}
        for mode in ("noise15","noise30","blur5","dark"):
            noise[mode]=evaluate(model,data["val"],cfg,mode,False)
            dump(out/"robustness.json",noise)
    if final_test:
        dump(out/"test_metrics.json",evaluate(model,data["test"],cfg))
    dump(out/"complete.json",dict(step=cfg["steps"],training_and_validation_seconds=final["elapsed_s"],total_seconds=elapsed+time.perf_counter()-t0,peak_vram_bytes=max(peak,torch.cuda.max_memory_allocated()),hash=h))
    checkpoint.unlink(missing_ok=True)
    return final
