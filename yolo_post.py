"""Shared pre/post-processing. Same code for PyTorch and ONNX Runtime outputs."""
from pathlib import Path

import numpy as np
from PIL import Image

CONF = 0.25
NMS_IOU = 0.45
MATCH_IOU = 0.5


def bus_image_path() -> Path:
    import ultralytics

    return Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


def letterbox(img: Image.Image, h: int, w: int):
    """Resize keeping aspect ratio, pad with gray (114) to exactly h x w.
    Returns float32 tensor-like array [1,3,h,w] in 0..1 and (scale, pad_x, pad_y)."""
    iw, ih = img.size
    r = min(w / iw, h / ih)
    nw, nh = round(iw * r), round(ih * r)
    px, py = (w - nw) // 2, (h - nh) // 2
    canvas = Image.new("RGB", (w, h), (114, 114, 114))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), (px, py))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(arr), (r, px, py)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: [N,4], b: [M,4] xyxy -> [N,M]"""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def detections(out: np.ndarray, h: int, w: int):
    """out: [1, 84, N] with NORMALIZED cx,cy,w,h. Returns list of
    dicts {cls, conf, box:[x1,y1,x2,y2] in input-tensor pixels}."""
    p = out[0].T  # [N, 84]
    boxes, scores = p[:, :4] * np.array([w, h, w, h], dtype=np.float32), p[:, 4:]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(cls)), cls]
    keep = conf >= CONF
    boxes, cls, conf = boxes[keep], cls[keep], conf[keep]
    xyxy = np.concatenate([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
    result = []
    for c in np.unique(cls):  # class-wise NMS
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-conf[idx])]
        while len(idx):
            i = idx[0]
            result.append({"cls": int(c), "conf": float(conf[i]), "box": [float(v) for v in xyxy[i]]})
            if len(idx) == 1:
                break
            ious = _iou(xyxy[i:i + 1], xyxy[idx[1:]])[0]
            idx = idx[1:][ious < NMS_IOU]
    result.sort(key=lambda d: -d["conf"])
    return result


def count_matches(ref: list, got: list) -> int:
    """Greedy one-to-one matching: same class and IoU >= MATCH_IOU."""
    used, n = set(), 0
    for r in ref:
        best, best_j = 0.0, None
        for j, g in enumerate(got):
            if j in used or g["cls"] != r["cls"]:
                continue
            iou = float(_iou(np.array([r["box"]]), np.array([g["box"]]))[0, 0])
            if iou > best:
                best, best_j = iou, j
        if best_j is not None and best >= MATCH_IOU:
            used.add(best_j)
            n += 1
    return n


def match_flags(ref: list, got: list) -> list:
    """For each detection in `got`: True if it is matched to a `ref` detection
    (same greedy rule as count_matches)."""
    flags = [False] * len(got)
    used = set()
    for r in ref:
        best, best_j = 0.0, None
        for j, g in enumerate(got):
            if j in used or g["cls"] != r["cls"]:
                continue
            iou = float(_iou(np.array([r["box"]]), np.array([g["box"]]))[0, 0])
            if iou > best:
                best, best_j = iou, j
        if best_j is not None and best >= MATCH_IOU:
            used.add(best_j)
            flags[best_j] = True
    return flags
