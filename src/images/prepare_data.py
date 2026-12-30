import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image, ImageFile
from pycocotools import mask as mask_utils

ImageFile.LOAD_TRUNCATED_IMAGES = False
SIZE = 512
VERSION = 3


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def locate(root, name):
    paths = list(Path(root).rglob(name))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {name} under {root}, got {paths}")
    return paths[0]


def index_images(root):
    index = defaultdict(list)
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            index[path.name].append(path)
    return index


def resolve_image(index, name):
    matches = index.get(Path(name).name, [])
    if len(matches) != 1:
        raise ValueError(f"Image {name}: expected exactly one match, got {matches}")
    return matches[0]


def read_coco(root, namespace):
    doc = read_json(locate(root, "instances_updated.json"))
    images = index_images(root)
    grape_ids = {str(c["id"]) for c in doc["categories"] if c["name"].lower() in {"grape", "grape_cluster"}}
    if not grape_ids:
        raise ValueError("No grape category")
    groups = defaultdict(list)
    valid_ids = {str(i["id"]) for i in doc["images"]}
    if len(valid_ids) != len(doc["images"]):
        raise ValueError("Duplicate image_id in COCO")
    for a in doc["annotations"]:
        if str(a["image_id"]) not in valid_ids:
            raise ValueError(f"Unknown image_id: {a['image_id']}")
        if str(a["category_id"]) in grape_ids:
            if not a.get("segmentation"):
                raise ValueError(f"Missing grape mask: {a['image_id']}, {a['id']}")
            groups[str(a["image_id"])].append(a["segmentation"])
    rows = []
    for im in doc["images"]:
        iid = str(im["id"])
        rows.append(dict(uid=f"{namespace}:{iid}", image_id=iid, source=namespace, filename=Path(im["file_name"]).name,
                         path=str(resolve_image(images, im["file_name"])), w=int(im["width"]), h=int(im["height"]), masks=groups[iid]))
    return rows


def base_rows(root):
    rows = read_coco(root, "base")
    by_stem = defaultdict(list)
    for r in rows:
        by_stem[Path(r["filename"]).stem].append(r)
    assigned = set()
    counts = {}
    for split in ("train", "val", "test"):
        names = [Path(x.strip()).stem for x in locate(root, split + ".txt").read_text().splitlines() if x.strip()]
        counts[split] = len(names)
        for name in names:
            matches = by_stem[name]
            if len(matches) != 1:
                raise ValueError(f"Split entry {name}: {len(matches)} image matches")
            r = matches[0]
            if r["uid"] in assigned:
                raise ValueError(f"Duplicate split assignment: {r['uid']}")
            assigned.add(r["uid"])
            r["split"] = split
    if counts != {"train": 4000, "val": 500, "test": 500} or len(assigned) != len(rows):
        raise ValueError(f"Unexpected official splits: {counts}, assigned {len(assigned)}/{len(rows)}")
    return rows


def manual_rows(root):
    root = Path(root)
    index = index_images(root)
    mapping = read_json(root / "image_mapping.json") if (root / "image_mapping.json").exists() else {}
    rows = []
    files = sorted(p for p in root.glob("*.json") if p.name != "image_mapping.json")
    if not files:
        raise ValueError("No Label Studio export in manual directory")
    for f in files:
        for t in read_json(f):
            uri = str(t["data"]["image"])
            name = Path(unquote(urlparse(uri).path)).name
            key = f"{f.stem}:{t['id']}"
            mapped = mapping.get(key, mapping.get(name, name))
            try:
                path = resolve_image(index, mapped)
            except ValueError:
                candidates = [p for n, paths in index.items() if name.endswith("-" + n) for p in paths]
                if len(candidates) != 1:
                    raise ValueError(f"Manual photo {key}: {name}; add to image_mapping.json")
                path = candidates[0]
            anns = [a for a in t["annotations"] if not a.get("was_cancelled") and a.get("result")]
            if len(anns) != 1:
                raise ValueError(f"{key}: choose one adjudicated annotation in the export")
            results = anns[0]["result"]
            w, h = int(results[0]["original_width"]), int(results[0]["original_height"])
            polygons = []
            for r in results:
                if r.get("image_rotation", 0) != 0 or (int(r["original_width"]), int(r["original_height"])) != (w, h):
                    raise ValueError(f"Rotation or size mismatch: {key}")
                if r["type"] == "polygonlabels" and "grape_cluster" in r["value"]["polygonlabels"]:
                    p = r["value"]["points"]
                    if len(p) < 3:
                        raise ValueError(f"Invalid polygon: {key}")
                    polygons.append([[v for x, y in p for v in (float(x)*w/100, float(y)*h/100)]])
            rows.append(dict(uid=f"manual:{key}", image_id=key, filename=path.name, source="manual", split="extra", path=str(path), w=w, h=h, masks=polygons))
    return rows


def synthetic_rows(root, namespace):
    root = Path(root)
    rows = read_coco(root, namespace)
    manifests = sorted(p for p in root.rglob("*.json") if "manifest" in p.name.lower())
    if not manifests:
        raise ValueError(f"No manifest in {root}")
    provenance = {}
    for f in manifests:
        for item in read_json(f):
            iid = str(item["image_id"])
            if iid in provenance:
                raise ValueError(f"Duplicate manifest image_id {iid} in {root}")
            sources = [str(x) for x in item["sources"]]
            method = str(item["method"])
            if not sources or (method == "crop" and len(sources) != 1) or (method in {"paste", "copy_paste", "copy-paste"} and len(sources) != 2):
                raise ValueError(f"Invalid sources for {iid}")
            provenance[iid] = (sources, method)
    for r in rows:
        if r["image_id"] not in provenance:
            raise ValueError(f"Missing provenance: {r['uid']}")
        r["sources"], r["method"] = provenance[r["image_id"]]
        r["split"] = "extra"
    unused = set(provenance) - {r["image_id"] for r in rows}
    if unused:
        print(f"Manifest rows without annotation (not included): {len(unused)}")
    return rows


def decode(seg, h, w):
    if isinstance(seg, list):
        if seg and isinstance(seg[0], (float, int)):
            seg = [seg]
        if not seg or any(len(p) < 6 or len(p) % 2 or not np.isfinite(p).all() for p in seg):
            raise ValueError("Invalid polygon")
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    else:
        if list(seg["size"]) != [h, w]:
            raise ValueError(f"RLE size {seg['size']} != {[h,w]}")
        rle = dict(seg)
        if isinstance(rle["counts"], list):
            rle = mask_utils.frPyObjects(rle, h, w)
        elif isinstance(rle["counts"], str):
            rle["counts"] = rle["counts"].encode("ascii")
    return mask_utils.decode(rle).astype(np.uint8)


def encode(m):
    rle = mask_utils.encode(np.asfortranarray(m, dtype=np.uint8))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def prepare_pack(rows, output, size=SIZE, quality=92):
    if size % 32 or size < 128:
        raise ValueError("SIZE must be a multiple of 32")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "index.json").exists():
        raise FileExistsError(f"{output} already prepared; choose another version")
    (output / "images").mkdir(exist_ok=True)
    records, rejected, warnings = [], [], []
    seen = set()
    for i, r in enumerate(rows):
        uid = r["uid"]
        if uid in seen:
            raise ValueError(f"Duplicate UID {uid}")
        seen.add(uid)
        path = Path(r["path"])
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im.load()
                if im.size != (r["w"], r["h"]):
                    raise ValueError(f"Image size {im.size} != annotation {(r['w'],r['h'])}")
                if im.getexif().get(274, 1) != 1:
                    warnings.append({"uid": uid, "warning": "EXIF orientation ignored; raw pixel coordinates used"})
                rgb = im.convert("RGB")
        except Exception as e:
            rejected.append(dict(uid=uid, image_id=r["image_id"], filename=r["filename"], split=r["split"], reason=str(e)))
            continue
        w, h = r["w"], r["h"]
        scale = min(size/w, size/h)
        nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = (size-nw)//2, (size-nh)//2
        canvas = Image.new("RGB", (size,size), (114,114,114))
        canvas.paste(rgb.resize((nw,nh), Image.Resampling.BILINEAR), (x,y))
        masks = []
        try:
            for seg in r["masks"]:
                original = decode(seg,h,w)
                if not original.any():
                    raise ValueError("Empty annotated instance")
                small = np.asarray(Image.fromarray(original).resize((nw,nh), Image.Resampling.NEAREST))
                m = np.zeros((size,size),np.uint8)
                m[y:y+nh,x:x+nw] = small
                if not m.any():
                    raise ValueError("Instance disappears after resize")
                rle = encode(m)
                bbox = mask_utils.toBbox({**rle, "counts":rle["counts"].encode("ascii")}).tolist()
                pooled=m.reshape(size//4,4,size//4,4).sum(axis=(1,3))
                low=(pooled>=8).astype(np.uint8)
                if not low.any():
                    low=(pooled>0).astype(np.uint8)
                masks.append(dict(segmentation=rle, train_segmentation=encode(low), bbox=bbox, area=int(m.sum())))
        except Exception as e:
            rejected.append(dict(uid=uid, image_id=r["image_id"], filename=r["filename"], split=r["split"], reason=f"Mask: {e}"))
            continue
        name = hashlib.sha256(uid.encode()).hexdigest()[:24] + ".jpg"
        dest = output / "images" / name
        canvas.save(dest, quality=quality, subsampling=0, optimize=True)
        rec = {k:v for k,v in r.items() if k not in {"path","masks","w","h"}}
        rec.update(image=f"images/{name}", size=size, original_width=w, original_height=h, masks=masks, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        records.append(rec)
        if (i+1)%250 == 0:
            print(f"{i+1}/{len(rows)} processed",flush=True)
    dump(output/"index.json", dict(version=VERSION,size=size,jpeg_quality=quality,records=records))
    dump(output/"audit.json", dict(input=len(rows),accepted=len(records),rejected=rejected,warnings=warnings,backgrounds=sum(not r["masks"] for r in records)))
    archive = output.with_suffix(".zip")
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(output.rglob("*")):
            if p.is_file():
                z.write(p,p.relative_to(output))
    print(f"{archive}: {archive.stat().st_size/1024**2:.1f} MiB; accepted={len(records)}, rejected={len(rejected)}")
    return archive


def download_base(root):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("XZhi/ViViD-5k",repo_type="dataset",local_dir=str(root)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["base","manual","synthetic"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--namespace")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--size",type=int,default=SIZE)
    parser.add_argument("--quality",type=int,default=92)
    a = parser.parse_args()
    if a.download and a.kind != "base":
        parser.error("--download only for base")
    root = download_base(a.input) if a.download else Path(a.input)
    if a.kind == "base":
        rows=base_rows(root)
    elif a.kind == "manual":
        rows=manual_rows(root)
    else:
        if not a.namespace or not re.fullmatch(r"[a-zA-Z0-9_-]+",a.namespace) or a.namespace in {"base","manual"}:
            parser.error("Provide a unique --namespace, e.g. crop")
        rows=synthetic_rows(root,a.namespace)
    prepare_pack(rows,a.output,a.size,a.quality)


if __name__ == "__main__":
    main()
