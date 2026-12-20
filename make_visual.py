"""Step 3: build the before/after picture ONLY from results/baked.json and
results/fixed.json. If a number is missing there, no picture is made.

usage: python make_visual.py            (broken panel at 480x640, landscape)
       python make_visual.py 640x480    (broken panel at 640x480, portrait)
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from yolo_post import bus_image_path, match_flags

PATH = "dynamo_auto"  # default exporter in torch 2.11 (dynamo=True): 0 warnings
GREEN, RED, WHITE = (40, 160, 70), (210, 40, 40), (255, 255, 255)
PANEL_W, GAP, TOP, BOTTOM = 420, 24, 240, 120


def font(size):
    return ImageFont.load_default(size=size)


def to_photo(box, lb, scale):
    r, px, py = lb
    x1, y1, x2, y2 = box
    return [((x1 - px) / r) * scale, ((y1 - py) / r) * scale,
            ((x2 - px) / r) * scale, ((y2 - py) / r) * scale]


def dashed_rect(d, b, color, dash=8, width=2):
    x1, y1, x2, y2 = b
    for a, c in (((x1, y1), (x2, y1)), ((x1, y2), (x2, y2)), ((x1, y1), (x1, y2)), ((x2, y1), (x2, y2))):
        length = max(abs(c[0] - a[0]), abs(c[1] - a[1]))
        n = int(length // (2 * dash)) + 1
        for i in range(n):
            t0, t1 = 2 * i * dash / max(length, 1), min((2 * i + 1) * dash / max(length, 1), 1)
            if t0 >= 1:
                break
            d.line([a[0] + (c[0] - a[0]) * t0, a[1] + (c[1] - a[1]) * t0,
                    a[0] + (c[0] - a[0]) * t1, a[1] + (c[1] - a[1]) * t1], fill=color, width=width)


def panel(photo, scale, report, size, title):
    entry = report["paths"][PATH]["sizes"][size]
    if entry.get("status") != "ok":
        sys.exit(f"no measured result for {report['variant']} {PATH} {size}: {entry}")
    lb = report["letterbox"][size]
    ref, got = report["pytorch"][size], entry["onnx"]
    img = photo.copy()
    d = ImageDraw.Draw(img)
    for r in ref:
        dashed_rect(d, to_photo(r["box"], lb, scale), WHITE)
    for g, ok in zip(got, match_flags(ref, got)):
        d.rectangle(to_photo(g["box"], lb, scale), outline=GREEN if ok else RED, width=4)
    good = entry["matched"] == entry["pytorch_dets"]
    sub = f"{entry['matched']}/{entry['pytorch_dets']} boxes match PyTorch"
    return img, title, sub, GREEN if good else RED


def main():
    broken_size = sys.argv[1] if len(sys.argv) > 1 else "480x640"
    baked = json.loads(Path("results/baked.json").read_text())
    fixed = json.loads(Path("results/fixed.json").read_text())

    src = Image.open(bus_image_path()).convert("RGB")
    scale = PANEL_W / src.width
    photo = src.resize((PANEL_W, round(src.height * scale)), Image.BILINEAR)
    panels = [panel(photo, scale, baked, "640x640", "Broken ONNX - 640 x 640"),
              panel(photo, scale, baked, broken_size, f"Broken ONNX - {broken_size.replace('x', ' x ')}"),
              panel(photo, scale, fixed, broken_size, f"Fixed ONNX - {broken_size.replace('x', ' x ')}")]

    W = 3 * PANEL_W + 4 * GAP
    H = TOP + photo.height + BOTTOM
    canvas = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    d.text((W / 2, 45), "Same ONNX model. Exported at 640. Run at another size.", font=font(38), fill=(20, 20, 20), anchor="mm")
    d.text((W / 2, 95), "No error, no crash - the boxes are just wrong.", font=font(30), fill=RED, anchor="mm")
    for i, (img, title, sub, color) in enumerate(panels):
        x = GAP + i * (PANEL_W + GAP)
        d.text((x + PANEL_W / 2, 158), title, font=font(28), fill=(20, 20, 20), anchor="mm")
        d.text((x + PANEL_W / 2, 203), sub, font=font(30), fill=color, anchor="mm")
        canvas.paste(img, (x, TOP))
    y = TOP + photo.height
    d.text((W / 2, y + 38), "Thick box = ONNX Runtime (green = matches PyTorch, red = does not)    Dashed white = PyTorch, same input tensor",
           font=font(21), fill=(20, 20, 20), anchor="mm")
    env = baked["env"]
    d.text((W / 2, y + 80), f"yolov8n + box-normalizing wrapper - torch {env['torch']} - onnxruntime {env['onnxruntime']} CPU - "
           f"exporter: dynamo - match = same class, IoU >= 0.5", font=font(18), fill=(120, 120, 120), anchor="mm")

    Path("docs").mkdir(exist_ok=True)
    out = Path("docs") / f"case03_before_after_{broken_size}.png"
    canvas.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
