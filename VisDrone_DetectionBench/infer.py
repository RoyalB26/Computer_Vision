"""Inference and evaluation script for VisDrone_DetectionBench.

Supports:
  1. Pretrained HuggingFace model: `dronefreak/visdrone-yolo11n` (`best.pt`)
  2. BaseModel trained checkpoints (`.pth` + `config.yaml`)
  3. Local Ultralytics `.pt` checkpoints
Can run on an image/folder (`--input`) or directly on VisDrone LMDB (`--lmdb`).
"""
import argparse
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure workspace root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
from PIL import Image, ImageDraw
import torch
from tqdm import tqdm

from BaseModel.model import build_model
from BaseModel.utils import Config, get_device, load_checkpoint
from BaseModel.utils.metrics import MeanAveragePrecision
from VisDrone_DetectionBench.dataset import VISDRONE_CLASSES, VisDroneBenchLMDBDataset


def draw_detections(
    image: Image.Image,
    boxes_cxcywh: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    score_thresh: float = 0.25,
) -> Image.Image:
    """Draw normalized [cx, cy, w, h] detections onto a PIL image."""
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size

    palette = [
        "#FF3838", "#FF9D97", "#FF701F", "#FFB21D", "#CFD231",
        "#48F90A", "#92CC17", "#3DDB86", "#1A9334", "#00D4BB",
    ]

    for box, score, cls_id in zip(boxes_cxcywh, scores, labels):
        if float(score) < score_thresh:
            continue
        cx, cy, bw, bh = box.tolist()
        x1 = max(0.0, (cx - bw * 0.5) * w)
        y1 = max(0.0, (cy - bh * 0.5) * h)
        x2 = min(float(w), (cx + bw * 0.5) * w)
        y2 = min(float(h), (cy + bh * 0.5) * h)

        cid = int(cls_id)
        name = VISDRONE_CLASSES[cid] if 0 <= cid < len(VISDRONE_CLASSES) else str(cid)
        color = palette[cid % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 2, max(0.0, y1 - 12)), f"{name} {float(score):.2f}", fill=color)

    return vis


def load_inference_model(args, device: torch.device):
    """Build VisDroneBenchYOLO11n from HuggingFace, BaseModel .pth, or local .pt."""
    cfg = Config.fromfile(args.config)

    if args.source == "hf":
        model = build_model(
            {
                "type": "VisDroneBenchYOLO11n",
                "num_classes": 10,
                "pretrained": "hf:dronefreak/visdrone-yolo11n",
                "conf_threshold": args.conf,
                "nms_threshold": args.iou,
                "max_det": args.max_det,
            }
        )
    elif args.source == "ultralytics":
        if not args.weights:
            raise ValueError("--weights is required when --source ultralytics")
        model = build_model(
            {
                "type": "VisDroneBenchYOLO11n",
                "num_classes": 10,
                "pretrained": args.weights,
                "conf_threshold": args.conf,
                "nms_threshold": args.iou,
                "max_det": args.max_det,
            }
        )
    elif args.source == "basemodel":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --source basemodel")
        model = build_model(cfg.model)
        load_checkpoint(args.checkpoint, model=model, device=device)
        model.conf_threshold = args.conf
        model.nms_threshold = args.iou
        model.max_det = args.max_det
    else:
        raise ValueError(f"Unsupported --source: {args.source}")

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_on_images(model, input_path: str, img_size: int, device: torch.device, output_dir: str, conf: float):
    """Run inference on a single image file or a directory of images."""
    os.makedirs(output_dir, exist_ok=True)
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if os.path.isfile(input_path):
        paths = [input_path]
    elif os.path.isdir(input_path):
        paths = [
            os.path.join(input_path, f)
            for f in sorted(os.listdir(input_path))
            if f.lower().endswith(exts)
        ]
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")

    for p in tqdm(paths, desc="Inferring images"):
        pil_img = Image.open(p).convert("RGB")
        resized = pil_img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).to(device)

        preds = model.predict(tensor)[0]
        vis = draw_detections(pil_img, preds["boxes"].cpu(), preds["scores"].cpu(), preds["labels"].cpu(), score_thresh=conf)
        out_path = os.path.join(output_dir, os.path.basename(p))
        vis.save(out_path)
        print(f"Saved {out_path} ({len(preds['boxes'])} detections)")


@torch.no_grad()
def run_on_lmdb(
    model,
    lmdb_path: str,
    img_size: int,
    device: torch.device,
    output_dir: str,
    conf: float,
    max_samples: Optional[int] = None,
    save_vis: int = 10,
):
    """Evaluate mAP on a VisDrone LMDB split and save sample visualizations."""
    os.makedirs(output_dir, exist_ok=True)
    dataset = VisDroneBenchLMDBDataset(data_root=lmdb_path, img_size=img_size, augment=False, test_mode=True)
    metric = MeanAveragePrecision(num_classes=10)
    metric.reset()

    total = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    for idx in tqdm(range(total), desc=f"Evaluating {os.path.basename(lmdb_path)}"):
        sample = dataset[idx]
        img_t = sample["image"].unsqueeze(0).to(device)
        target = sample["target"]

        preds = model.predict(img_t)
        metric.update(preds, [target])

        if idx < save_vis:
            pil_img = Image.fromarray((sample["image"].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8))
            p0 = preds[0]
            vis = draw_detections(pil_img, p0["boxes"].cpu(), p0["scores"].cpu(), p0["labels"].cpu(), score_thresh=conf)
            vis.save(os.path.join(output_dir, f"vis_{idx:04d}_{target['filename']}"))

    results = metric.compute()
    print(f"\n=== Evaluation Results ({os.path.basename(lmdb_path)}, {total} samples) ===")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="VisDrone YOLOv11n Inference (HuggingFace / BaseModel / Ultralytics)")
    parser.add_argument("--source", type=str, default="hf", choices=["hf", "basemodel", "ultralytics"], help="Model source")
    parser.add_argument("--config", type=str, default="VisDrone_DetectionBench/config.yaml", help="BaseModel config YAML")
    parser.add_argument("--checkpoint", type=str, default=None, help="BaseModel .pth checkpoint (for --source basemodel)")
    parser.add_argument("--weights", type=str, default=None, help="Local Ultralytics .pt weights (for --source ultralytics)")
    parser.add_argument("--input", type=str, default=None, help="Image file or folder path")
    parser.add_argument("--lmdb", type=str, default=r"D:\apps\Datasets\VisDrone\test_data.lmdb", help="VisDrone LMDB path")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference resolution (DetectionBench default: 1280)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (HF default: 0.7)")
    parser.add_argument("--max-det", type=int, default=500, help="Max detections per image (HF default: 500)")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit LMDB samples for quick check")
    parser.add_argument("--save-vis", type=int, default=10, help="Number of LMDB sample visualizations to save")
    parser.add_argument("--output-dir", type=str, default="./work_dirs/visdrone_detectionbench_infer", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device ('cuda' or 'cpu')")
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    model = load_inference_model(args, device)

    if args.input:
        run_on_images(model, args.input, args.imgsz, device, args.output_dir, args.conf)
    else:
        run_on_lmdb(
            model,
            args.lmdb,
            args.imgsz,
            device,
            args.output_dir,
            args.conf,
            max_samples=args.max_samples,
            save_vis=args.save_vis,
        )


if __name__ == "__main__":
    main()
