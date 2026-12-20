"""Shared measurement: export one wrapper four ways, then compare
PyTorch vs ONNX Runtime on the SAME input tensor at four input sizes."""
import io
import json
import platform
import re
import sys
import traceback
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch  # always import torch before onnxruntime
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image

from wrappers import get_model
from yolo_post import bus_image_path, count_matches, detections, letterbox

OPSET = 18
SIZES = [(640, 640), (480, 640), (640, 480), (1280, 1280)]  # (height, width)
EXPORT_SIZE = (640, 640)
PATHS = ["legacy", "dynamo_auto", "dynamo_named_dim", "dynamo_dynamic_axes"]
OUT_DIR = Path("results")


def _export(model, x, path: str, how: str):
    from torch.export import Dim

    common = dict(opset_version=OPSET, input_names=["images"], output_names=["output0"])
    axes = {"images": {2: "height", 3: "width"}, "output0": {2: "anchors"}}
    if how == "legacy":
        torch.onnx.export(model, (x,), path, dynamo=False, dynamic_axes=axes, **common)
    elif how == "dynamo_auto":
        torch.onnx.export(model, (x,), path, dynamo=True, external_data=False,
                          dynamic_shapes={"x": {2: Dim.AUTO, 3: Dim.AUTO}}, **common)
    elif how == "dynamo_named_dim":
        torch.onnx.export(model, (x,), path, dynamo=True, external_data=False,
                          dynamic_shapes={"x": {2: Dim("height"), 3: Dim("width")}}, **common)
    elif how == "dynamo_dynamic_axes":
        torch.onnx.export(model, (x,), path, dynamo=True, external_data=False,
                          dynamic_axes=axes, **common)
    else:
        raise ValueError(how)


def _root_error(e: BaseException) -> str:
    """Deepest cause of an exception, one readable line (no color codes)."""
    while e.__cause__ is not None:
        e = e.__cause__
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).strip()
    return f"{type(e).__name__}: {' '.join(text.split())[:400]}"


def _input_dims(path: str):
    m = onnx.load(path)
    d = m.graph.input[0].type.tensor_type.shape.dim
    return [x.dim_param or x.dim_value for x in d]


def _baked_640(path: str):
    """Small constant tensors that contain the value 640 (the baked input size)."""
    m = onnx.load(path)
    arrays = [numpy_helper.to_array(t) for t in m.graph.initializer]
    for node in m.graph.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    arrays.append(numpy_helper.to_array(a.t))
    found = []
    for a in arrays:
        if a.dtype.kind == "f" and 0 < a.size <= 16 and np.any(a == 640):
            found.append([float(v) for v in a.ravel()])
    return found


def run(variant: str, out_name: str):
    OUT_DIR.mkdir(exist_ok=True)
    onnx_dir = Path("onnx")
    onnx_dir.mkdir(exist_ok=True)
    img = Image.open(bus_image_path())
    model = get_model(variant)

    inputs, letterboxes = {}, {}
    for h, w in SIZES:
        inputs[(h, w)], letterboxes[(h, w)] = letterbox(img, h, w)

    # 1) PyTorch reference at every size
    ref = {}
    with torch.no_grad():
        for hw, arr in inputs.items():
            ref[hw] = model(torch.from_numpy(arr)).numpy()

    report = {
        "variant": variant,
        "env": {"python": platform.python_version(), "os": platform.system(),
                "torch": torch.__version__, "onnxruntime": ort.__version__,
                "onnx": onnx.__version__, "opset": OPSET},
        "image": "ultralytics/assets/bus.jpg (810x1080)",
        "match_rule": "same class and IoU >= 0.5; conf 0.25; class-wise NMS IoU 0.45",
        "sizes": [f"{h}x{w}" for h, w in SIZES],
        "letterbox": {f"{h}x{w}": list(lb) for (h, w), lb in letterboxes.items()},
        "pytorch": {f"{h}x{w}": detections(ref[(h, w)], h, w) for h, w in SIZES},
        "paths": {},
    }

    x0 = torch.from_numpy(inputs[EXPORT_SIZE])
    for how in PATHS:
        path = str(onnx_dir / f"{variant}_{how}.onnx")
        entry = {"onnx_file": path}
        print(f"\n=== {variant} / {how} ===")
        buf = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, redirect_stdout(buf), redirect_stderr(buf):
            warnings.simplefilter("always")
            try:
                _export(model, x0, path, how)
                entry["export"] = "ok"
            except Exception as e:  # keep the first error, never hide it
                entry["export"] = "FAILED"
                entry["export_error"] = _root_error(e)
        tracer = [str(w.message).splitlines()[0][:200] for w in caught if w.category.__name__ == "TracerWarning"]
        entry["tracer_warnings"] = tracer
        if entry["export"] != "ok":
            print("  export FAILED:", entry["export_error"])
            report["paths"][how] = entry
            continue
        entry["input_dims"] = _input_dims(path)
        entry["baked_640_constants"] = _baked_640(path)
        print("  input dims:", entry["input_dims"])
        print("  640 in graph:", entry["baked_640_constants"] or "none")
        print("  TracerWarnings:", len(tracer))

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        entry["sizes"] = {}
        for h, w in SIZES:
            key = f"{h}x{w}"
            r = ref[(h, w)]
            try:
                got = sess.run(None, {name: inputs[(h, w)]})[0]
            except Exception as e:
                entry["sizes"][key] = {"status": "ORT rejected",
                                       "error": f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200]}"}
                print(f"  {key:>9}: ORT rejected")
                continue
            px = np.array([w, h, w, h], dtype=np.float32)[None, :, None]
            box_diff = float(np.abs(r[:, :4] * px - got[:, :4] * px).max())
            score_diff = float(np.abs(r[:, 4:] - got[:, 4:]).max())
            d_ref, d_got = report["pytorch"][key], detections(got, h, w)
            m = count_matches(d_ref, d_got)
            entry["sizes"][key] = {"status": "ok", "matched": m, "pytorch_dets": len(d_ref),
                                   "onnx_dets": len(d_got), "max_box_diff_px": box_diff,
                                   "max_score_diff": score_diff, "onnx": d_got}
            print(f"  {key:>9}: {m}/{len(d_ref)} match   max box diff {box_diff:.3g} px")
        report["paths"][how] = entry

    out = OUT_DIR / out_name
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out}")
    return report
