# ONNX export case 03: the input size gets baked into the graph

![Same ONNX model exported at 640, run at 480x640: wrong boxes, no error](docs/case03_before_after_480x640.png)

A YOLOv8n detector is exported to ONNX with a dynamic input size. At 640x640 it
matches PyTorch perfectly. At any other size it still runs, raises no error and
prints no warning (with the default exporter), but the boxes land in the wrong
place. The cause is two lines in a small wrapper that normalizes the boxes to
0..1. The fix is two lines too.

## Symptom

| Input size (H x W) | Broken ONNX vs PyTorch | Fixed ONNX vs PyTorch |
|---|---|---|
| 640 x 640 | 5/5 boxes match | 5/5 |
| 480 x 640 | **1/5** | 5/5 |
| 640 x 480 | **3/5** | 5/5 |
| 1280 x 1280 | **0/5** | 5/5 |

Exporter: `torch.onnx.export(..., dynamo=True)` with `Dim.AUTO` (the default
path in torch 2.11). Same photo, same input tensor for PyTorch and ONNX Runtime.
A box "matches" when the class is the same and IoU >= 0.5.

## Evidence

1. **The ONNX input looks dynamic.** Its shape is `[1, 3, 's53', 's0']`
   (legacy exporter: `[1, 3, 'height', 'width']`), not `[1, 3, 640, 640]`.
2. **But the graph contains a frozen constant:** `[640.0, 640.0, 640.0, 640.0]`.
   `reproduce_error.py` searches the exported graph and prints it. The fixed
   graph has none.
3. **Box error is exactly what that constant predicts.** At 480x640 the y
   values are divided by 640 instead of 480; at 1280x1280 every box comes out
   twice as large. Max box difference: ~0.001 px at 640x640, 119 px at 480x640,
   1,280 px at 1280x1280.

## Root cause

```python
# broken (wrappers.py, BakedWrapper)
h, w = int(x.shape[2]), int(x.shape[3])
scale = torch.tensor([w, h, w, h], dtype=y.dtype).view(1, 4, 1)
boxes = y[:, :4] / scale
```

`int()` and `torch.tensor()` turn the input size into plain Python numbers. The
exporter cannot follow plain numbers, so it writes the values it saw during
export (640) into the graph as a constant. The input stays "dynamic", the
divisor does not.

## Fix

```python
# fixed (wrappers.py, FixedWrapper)
h, w = x.shape[2], x.shape[3]
boxes = torch.stack([y[:, 0] / w, y[:, 1] / h, y[:, 2] / w, y[:, 3] / h], dim=1)
```

No `int()`, no `torch.tensor()`: the size stays symbolic and is read from the
input at run time.

## All four ways to export it

How the bug shows up depends on how the dynamic size is declared:

| Export path | Broken wrapper | Fixed wrapper |
|---|---|---|
| legacy (`dynamo=False`, `dynamic_axes`) | runs silently wrong at other sizes; 3 TracerWarnings | 5/5 at all sizes, 0 TracerWarnings |
| dynamo, `Dim.AUTO` | runs silently wrong at other sizes; **0 warnings** | 5/5 at all sizes |
| dynamo, named `Dim("height")` | export succeeds, but the input is silently frozen to `[1, 3, 640, 640]`; ONNX Runtime rejects every other size | 5/5 at all sizes |
| dynamo, `dynamic_axes` | export fails: *"tracing inferred a static shape of 640 for dimension inputs['x'].shape[2]"* | 5/5 at all sizes |

## Why it is easy to miss

- Every test at the export size passes: 5/5 boxes, ~0.001 px difference.
- The default exporter (dynamo, `Dim.AUTO`) prints no warning at all.
- The legacy exporter does warn (`Converting a tensor to a Python integer might
  cause the trace to be incorrect`), but in a real project these lines are easy
  to lose among other export output.
- The output shape is correct at every size, so nothing downstream crashes.

The check that catches it: run the exported model at a **second input size** and
compare it with PyTorch on the same tensor.

## Reproduce

Windows (PowerShell), Python 3.11. CPU only, no GPU needed.

```
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python get_weights.py
.\.venv\Scripts\python reproduce_error.py
.\.venv\Scripts\python export_fixed.py
.\.venv\Scripts\python make_visual.py
```

On Linux/macOS use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

| File | What it does |
|---|---|
| `wrappers.py` | broken and fixed wrapper around the official `yolov8n.pt` |
| `get_weights.py` | downloads `yolov8n.pt` and checks its sha256 |
| `measure.py` | exports four ways, searches the graph for the 640 constant, compares PyTorch vs ONNX Runtime at four sizes |
| `reproduce_error.py` / `export_fixed.py` | run `measure.py` for the broken / fixed wrapper, write `results/*.json` |
| `make_visual.py` | draws `docs/` images **only** from `results/*.json` |
| `yolo_post.py` | letterbox, confidence filter, NMS and box matching (shared by both sides) |
| `results/` | raw measurements from the run that produced the numbers above |

## Limits

- Measured on one photo (`bus.jpg`, shipped with ultralytics), one model
  (yolov8n), on CPU (Windows, torch 2.11.0+cpu, onnxruntime 1.27.0,
  opset 18, ultralytics 8.4.250). Not measured on GPU, TensorRT or a device.
- Box matching uses confidence 0.25, class-wise NMS IoU 0.45, match IoU 0.5.
  Other thresholds can give slightly different counts; the 640 constant and
  the box shift do not depend on them.
- The bug is in a user-written wrapper, not in ultralytics' own export. The
  same pattern (`int(x.shape[...])` or `torch.tensor([...shape...])`) breaks
  any model, not only YOLO.

## License

AGPL-3.0, because the code depends on ultralytics (AGPL-3.0).
