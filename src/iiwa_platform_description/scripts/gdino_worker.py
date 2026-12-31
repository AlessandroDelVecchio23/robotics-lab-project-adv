#!/opt/gdino_venv/bin/python
"""Persistent zero-shot Grounding DINO-Tiny inference worker (stdin/stdout JSON).

Runs inside the isolated /opt/gdino_venv environment so PyTorch and Transformers
never conflict with ROS 2 Humble system Python packages.
"""

import json
import os
import resource
import sys
import time

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def main():
    torch.set_num_threads(int(os.environ.get("GDINO_NUM_THREADS", "2")))
    model_id = os.environ.get("GDINO_MODEL", "IDEA-Research/grounding-dino-tiny")
    prompt = os.environ.get("GDINO_PROMPT", "red floor marking. green floor marking.")
    shortest = int(os.environ.get("GDINO_SHORTEST_EDGE", "320"))
    longest = int(os.environ.get("GDINO_LONGEST_EDGE", "512"))

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, size={"shortest_edge": shortest, "longest_edge": longest})
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.eval()
    load_s = time.perf_counter() - t0
    print(json.dumps({"ready": True, "load_s": round(load_s, 2), "prompt": prompt}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            img_path = req["image_path"]
            ann_path = req.get("annotate_path")
            mode = req.get("mode", "gate_stripe")
            default_prompt = "green light. red light." if mode == "shelf_light" else prompt
            req_prompt = req.get("prompt", default_prompt)

            im = Image.open(img_path).convert("RGB")
            w, h = im.size
            t_inf = time.perf_counter()
            inputs = processor(images=im, text=req_prompt, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.22, text_threshold=0.22, target_sizes=[(h, w)]
            )[0]
            dt_ms = (time.perf_counter() - t_inf) * 1000.0

            labels = res.get("text_labels", res.get("labels", []))
            dets = []
            valid_red = []
            valid_green = []
            for score, label, box in zip(res["scores"].tolist(), labels, res["boxes"].tolist()):
                x1, y1, x2, y2 = box
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                yc = 0.5 * (y1 + y2) / h
                aspect = bw / bh
                dets.append({
                    "label": str(label),
                    "score": round(score, 4),
                    "box": [round(v, 1) for v in box],
                    "yc": round(yc, 3),
                    "aspect": round(aspect, 2),
                })
                if mode == "shelf_light":
                    # Status light sits to the right of the ArUco marker in the shelf crop (xc >= 0.42);
                    # allow oblique grazing perspective (aspect >= 0.12) while excluding full-cabinet boxes.
                    xc = 0.5 * (x1 + x2) / w
                    geom_ok = (xc >= 0.42 and 0.12 <= aspect <= 3.5 and bw <= 0.65 * w and bh <= 0.65 * h)
                else:
                    # Expected foreground gate-stripe geometry: lower portion of image (yc >= 0.60,
                    # excluding the iiwa platform behind the gate at yc ~ 0.57), wide horizontal band.
                    geom_ok = (0.60 <= yc <= 0.90 and aspect >= 3.0 and bw >= 0.45 * w)
                if geom_ok:
                    low = str(label).lower()
                    has_red = "red" in low
                    has_green = "green" in low
                    if has_red and not has_green:
                        valid_red.append(score)
                    elif has_green and not has_red:
                        valid_green.append(score)

            best_r = max(valid_red, default=0.0)
            best_g = max(valid_green, default=0.0)
            min_thr = 0.38 if mode == "shelf_light" else 0.40
            min_margin = 0.06 if mode == "shelf_light" else 0.20
            if best_g >= min_thr and (best_g - best_r) >= min_margin:
                frame_state = "GREEN"
            elif best_r >= min_thr and (best_r - best_g) >= min_margin:
                frame_state = "RED"
            else:
                frame_state = "UNKNOWN"

            if ann_path:
                ann = im.copy()
                draw = ImageDraw.Draw(ann)
                for d in dets:
                    x1, y1, x2, y2 = d["box"]
                    low = d["label"].lower()
                    col = (0, 220, 0) if ("green" in low and "red" not in low) else (
                        (230, 30, 30) if ("red" in low and "green" not in low) else (255, 200, 0)
                    )
                    draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
                    draw.text((x1 + 4, max(2, y1 - 14)), f"{d['label']} ({d['score']:.2f})", fill=col)
                draw.text((8, 8), f"STATE:{frame_state} R={best_r:.2f} G={best_g:.2f} ({dt_ms:.0f}ms)", fill=(255, 255, 0))
                ann.save(ann_path)

            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            print(json.dumps({
                "state": frame_state,
                "best_red": round(best_r, 4),
                "best_green": round(best_g, 4),
                "latency_ms": round(dt_ms, 1),
                "rss_mb": round(rss_mb, 1),
                "detections": dets,
            }), flush=True)
        except Exception as exc:
            print(json.dumps({"state": "UNKNOWN", "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
