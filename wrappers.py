"""Two versions of the same wrapper around the official YOLOv8n detector.

Both return the raw YOLOv8 output [1, 84, N] with the 4 box values
(cx, cy, w, h) divided by the input width/height, i.e. normalized to 0..1.

BakedWrapper  - the bug: the input size is turned into plain Python ints
                (int(...) and torch.tensor([...])). The ONNX exporter records
                them as constants, so the exported graph always divides by
                the size seen at export time (640), whatever the real input is.
FixedWrapper  - the fix: use x.shape[2], x.shape[3] directly as divisors.
                The exporter keeps them symbolic (read from the input at run time).
"""
import torch
from torch import nn

WEIGHTS = "yolov8n.pt"


def load_detector(weights: str = WEIGHTS) -> nn.Module:
    from ultralytics import YOLO

    det = YOLO(weights).model.float().eval()
    head = det.model[-1]
    head.export = True   # head returns one tensor [1, 84, N]
    head.dynamic = True  # anchors are recomputed from the real feature-map size
    for p in det.parameters():
        p.requires_grad_(False)
    return det


def _raw(det: nn.Module, x: torch.Tensor) -> torch.Tensor:
    y = det(x)
    return y[0] if isinstance(y, (tuple, list)) else y


class BakedWrapper(nn.Module):
    """BROKEN: the input size is baked into the ONNX graph as a constant."""

    def __init__(self, det: nn.Module):
        super().__init__()
        self.det = det

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _raw(self.det, x)
        h, w = int(x.shape[2]), int(x.shape[3])                     # <- bug, line 1
        scale = torch.tensor([w, h, w, h], dtype=y.dtype).view(1, 4, 1)  # <- bug, line 2
        return torch.cat([y[:, :4] / scale, y[:, 4:]], dim=1)


class FixedWrapper(nn.Module):
    """FIXED: no int(), no torch.tensor(); the shape stays symbolic."""

    def __init__(self, det: nn.Module):
        super().__init__()
        self.det = det

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _raw(self.det, x)
        h, w = x.shape[2], x.shape[3]                               # fix, line 1
        boxes = torch.stack([y[:, 0] / w, y[:, 1] / h, y[:, 2] / w, y[:, 3] / h], dim=1)  # fix, line 2
        return torch.cat([boxes, y[:, 4:]], dim=1)


def get_model(variant: str, weights: str = WEIGHTS) -> nn.Module:
    det = load_detector(weights)
    cls = {"baked": BakedWrapper, "fixed": FixedWrapper}[variant]
    return cls(det).eval()
