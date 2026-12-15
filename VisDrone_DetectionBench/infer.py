"""Inference and DetectionBench-aligned evaluation script for VisDrone_DetectionBench.

Supports:
  1. Pretrained HuggingFace model: `dronefreak/visdrone-yolo11n` (`best.pt`)
  2. BaseModel trained checkpoints (`.pth` + `config.yaml`)
  3. Local Ultralytics `.pt` checkpoints

Evaluation on LMDB uses the exact Ultralytics / DetectionBench protocol by default:
  - Aspect-ratio preserving Letterbox (stride 32, gray 114 padding)
  - `conf=0.001`, `iou=0.7`, `max_det=500`, `multi_label=True`
  - Vectorized COCO 101-point mAP@50, mAP@75, mAP@50-95, Precision, Recall, F1, and per-class AP
"""
import argparse
import io
import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure workspace root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import lmdb
import numpy as np
from PIL import Image, ImageDraw
import torch
from tqdm.auto import tqdm

from BaseModel.model import build_model
from BaseModel.utils import Config, get_device, load_checkpoint
from VisDrone_DetectionBench.dataset import VISDRONE_CLASSES


def letterbox_pil(
    image: Image.Image,
    img_size: int = 1280,
    stride: int = 32,
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[torch.Tensor, float, Tuple[float, float], Tuple[int, int]]:
    """Resize with aspect ratio preserved and pad to multiples of stride (Ultralytics Letterbox)."""
    orig_w, orig_h = image.size
    ratio = min(img_size / orig_w, img_size / orig_h)
    new_unpad_w = int(round(orig_w * ratio))
    new_unpad_h = int(round(orig_h * ratio))

    # Minimal padding to multiple of stride (matches Ultralytics auto=True rect/letterbox)
    dw = (img_size - new_unpad_w) % stride
    dh = (img_size - new_unpad_h) % stride
    pad_left = int(round(dw / 2 - 0.1))
    pad_top = int(round(dh / 2 - 0.1))
    canvas_w = new_unpad_w + dw
    canvas_h = new_unpad_h + dh

    resized = image.resize((new_unpad_w, new_unpad_h), Image.BILINEAR) if (orig_w, orig_h) != (new_unpad_w, new_unpad_h) else image
    canvas = Image.new("RGB", (canvas_w, canvas_h), pad_color)
    canvas.paste(resized, (pad_left, pad_top))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    return tensor, ratio, (float(pad_left), float(pad_top)), (canvas_h, canvas_w)


def unletterbox_cxcywh(
    boxes_cxcywh: torch.Tensor,
    canvas_h: int,
    canvas_w: int,
    pad_left: float,
    pad_top: float,
    ratio: float,
    orig_w: int,
    orig_h: int,
) -> torch.Tensor:
    """Map normalized [cx, cy, w, h] on letterboxed canvas back to original image normalized [cx, cy, w, h]."""
    if len(boxes_cxcywh) == 0:
        return boxes_cxcywh
    cx = (boxes_cxcywh[:, 0] * canvas_w - pad_left) / (ratio * orig_w)
    cy = (boxes_cxcywh[:, 1] * canvas_h - pad_top) / (ratio * orig_h)
    bw = (boxes_cxcywh[:, 2] * canvas_w) / (ratio * orig_w)
    bh = (boxes_cxcywh[:, 3] * canvas_h) / (ratio * orig_h)
    return torch.stack([cx, cy, bw, bh], dim=-1).clamp(0.0, 1.0)


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [cx, cy, w, h] to [x1, y1, x2, y2]."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    half_w = boxes[:, 2] * 0.5
    half_h = boxes[:, 3] * 0.5
    return torch.stack(
        [boxes[:, 0] - half_w, boxes[:, 1] - half_h, boxes[:, 0] + half_w, boxes[:, 1] + half_h],
        dim=-1,
    )


def match_predictions(
    pred_boxes_xyxy: torch.Tensor,
    pred_cls: torch.Tensor,
    gt_boxes_xyxy: torch.Tensor,
    gt_cls: torch.Tensor,
    iouv: torch.Tensor,
) -> np.ndarray:
    """Vectorized Ultralytics-style prediction matching across 10 IoU thresholds [0.50:0.95]."""
    from ultralytics.utils.metrics import box_iou

    correct = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct

    iou = box_iou(gt_boxes_xyxy, pred_boxes_xyxy)  # (N_gt, N_pred)
    correct_class = gt_cls[:, None] == pred_cls[None, :]
    iou = (iou * correct_class).cpu().numpy()

    for i, threshold in enumerate(iouv.tolist()):
        matches = np.nonzero(iou >= threshold)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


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
        model_cfg = dict(cfg.model)
        model_cfg["pretrained"] = None  # Weights will be loaded from --checkpoint
        model = build_model(model_cfg)
        load_checkpoint(args.checkpoint, model=model, device=device)
        model.conf_threshold = args.conf
        model.nms_threshold = args.iou
        model.max_det = args.max_det
    else:
        raise ValueError(f"Unsupported --source: {args.source}")

    model.to(device)
    model.eval()
    return model


def _infer_single_pil(
    model,
    pil_img: Image.Image,
    img_size: int,
    device: torch.device,
    use_letterbox: bool,
    conf: float,
    iou: float,
    max_det: int,
    multi_label: bool,
) -> Dict[str, torch.Tensor]:
    """Run model.predict on a PIL image with optional letterbox and return normalized [cx, cy, w, h]."""
    orig_w, orig_h = pil_img.size
    if use_letterbox:
        img_t, ratio, (pad_l, pad_t), (ch, cw) = letterbox_pil(pil_img, img_size=img_size)
        preds = model.predict(
            img_t.unsqueeze(0).to(device),
            conf_threshold=conf,
            nms_threshold=iou,
            max_det=max_det,
            multi_label=multi_label,
        )[0]
        boxes = unletterbox_cxcywh(preds["boxes"].cpu(), ch, cw, pad_l, pad_t, ratio, orig_w, orig_h)
    else:
        resized = pil_img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        preds = model.predict(
            img_t.unsqueeze(0).to(device),
            conf_threshold=conf,
            nms_threshold=iou,
            max_det=max_det,
            multi_label=multi_label,
        )[0]
        boxes = preds["boxes"].cpu()

    return {
        "boxes": boxes,
        "scores": preds["scores"].cpu(),
        "labels": preds["labels"].cpu(),
    }


@torch.no_grad()
def run_on_images(model, input_path: str, img_size: int, device: torch.device, output_dir: str, args):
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

    for p in tqdm(paths, desc="Inferring images", dynamic_ncols=True, mininterval=0.5, leave=True, file=sys.stdout):
        pil_img = Image.open(p).convert("RGB")
        preds = _infer_single_pil(
            model,
            pil_img,
            img_size=img_size,
            device=device,
            use_letterbox=not args.no_letterbox,
            conf=args.vis_conf,
            iou=args.iou,
            max_det=args.max_det,
            multi_label=False,
        )
        vis = draw_detections(pil_img, preds["boxes"], preds["scores"], preds["labels"], score_thresh=args.vis_conf)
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
    args,
):
    """Evaluate DetectionBench-standard mAP on a VisDrone LMDB split and save sample visualizations."""
    from ultralytics.utils.metrics import ap_per_class

    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(lmdb_path):
        raise FileNotFoundError(f"LMDB path not found: {lmdb_path}")

    env = lmdb.open(lmdb_path, readonly=True, lock=False)
    keys: List[bytes] = []
    with env.begin(write=False) as txn:
        for k in txn.cursor().iternext(keys=True, values=False):
            if not k.startswith(b"__"):
                keys.append(k)

    total = len(keys) if args.max_samples is None else min(len(keys), args.max_samples)
    iouv = torch.linspace(0.5, 0.95, 10)
    stats: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    with env.begin(write=False) as txn:
        for idx in tqdm(
            range(total),
            desc=f"Evaluating {os.path.basename(lmdb_path)}",
            dynamic_ncols=True,
            mininterval=0.5,
            leave=True,
            file=sys.stdout,
        ):
            sample = pickle.loads(txn.get(keys[idx]))
            pil_img = Image.open(io.BytesIO(sample["image"])).convert("RGB")
            filename = sample.get("filename", f"{idx:06d}.jpg")

            gt_boxes = torch.as_tensor(np.asarray(sample.get("boxes", []), dtype=np.float32)).reshape(-1, 4)
            gt_labels = torch.as_tensor(np.asarray(sample.get("labels", []), dtype=np.int64)).reshape(-1)
            valid = (gt_boxes[:, 2] > 0) & (gt_boxes[:, 3] > 0) & (gt_labels >= 0) & (gt_labels < len(VISDRONE_CLASSES))
            gt_boxes = gt_boxes[valid].clamp(0.0, 1.0)
            gt_labels = gt_labels[valid]

            preds = _infer_single_pil(
                model,
                pil_img,
                img_size=img_size,
                device=device,
                use_letterbox=not args.no_letterbox,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_det,
                multi_label=not args.single_label,
            )

            tp = match_predictions(
                cxcywh_to_xyxy(preds["boxes"]),
                preds["labels"],
                cxcywh_to_xyxy(gt_boxes),
                gt_labels,
                iouv,
            )
            stats.append(
                (
                    tp,
                    preds["scores"].numpy(),
                    preds["labels"].numpy(),
                    gt_labels.numpy(),
                )
            )

            if idx < args.save_vis:
                vis = draw_detections(pil_img, preds["boxes"], preds["scores"], preds["labels"], score_thresh=args.vis_conf)
                vis.save(os.path.join(output_dir, f"vis_{idx:04d}_{filename}"))

    env.close()

    tp_all = np.concatenate([s[0] for s in stats], axis=0) if stats else np.zeros((0, 10), dtype=bool)
    conf_all = np.concatenate([s[1] for s in stats], axis=0) if stats else np.zeros((0,), dtype=np.float32)
    pcls_all = np.concatenate([s[2] for s in stats], axis=0) if stats else np.zeros((0,), dtype=np.int64)
    tcls_all = np.concatenate([s[3] for s in stats], axis=0) if stats else np.zeros((0,), dtype=np.int64)

    names = {i: name for i, name in enumerate(VISDRONE_CLASSES)}
    _, _, p, r, f1, ap, ap_class, *_ = ap_per_class(
        tp_all, conf_all, pcls_all, tcls_all, plot=False, names=names
    )

    map50 = float(ap[:, 0].mean()) if len(ap) else 0.0
    map75 = float(ap[:, 5].mean()) if len(ap) else 0.0
    map50_95 = float(ap.mean()) if len(ap) else 0.0
    mp = float(p.mean()) if len(p) else 0.0
    mr = float(r.mean()) if len(r) else 0.0
    mf1 = float(f1.mean()) if len(f1) else 0.0

    mode_str = "letterbox" if not args.no_letterbox else "stretch"
    print(f"\n=== Evaluation Results ({os.path.basename(lmdb_path)}, {total} samples, {mode_str}, conf={args.conf}, iou={args.iou}, max_det={args.max_det}) ===")
    print(f"  mAP@50     : {map50:.4f} ({map50 * 100:.2f}%)")
    print(f"  mAP@75     : {map75:.4f} ({map75 * 100:.2f}%)")
    print(f"  mAP@50-95  : {map50_95:.4f} ({map50_95 * 100:.2f}%)")
    print(f"  Precision  : {mp:.4f} ({mp * 100:.2f}%)")
    print(f"  Recall     : {mr:.4f} ({mr * 100:.2f}%)")
    print(f"  F1         : {mf1:.4f} ({mf1 * 100:.2f}%)")
    print("  Per-class AP@50:")
    for c_idx, cls_id in enumerate(ap_class):
        cname = VISDRONE_CLASSES[int(cls_id)] if int(cls_id) < len(VISDRONE_CLASSES) else str(cls_id)
        print(f"    {cname:<16s}: AP@50={ap[c_idx, 0]:.4f} | AP@50-95={ap[c_idx].mean():.4f}")

    return {
        "mAP_50": map50,
        "mAP_75": map75,
        "mAP_50_95": map50_95,
        "precision": mp,
        "recall": mr,
        "f1": mf1,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="VisDrone YOLOv11n Inference & DetectionBench Evaluation")
    parser.add_argument("--source", type=str, default="hf", choices=["hf", "basemodel", "ultralytics"], help="Model source")
    parser.add_argument("--config", type=str, default="VisDrone_DetectionBench/config.yaml", help="BaseModel config YAML")
    parser.add_argument("--checkpoint", type=str, default=None, help="BaseModel .pth checkpoint (for --source basemodel)")
    parser.add_argument("--weights", type=str, default=None, help="Local Ultralytics .pt weights (for --source ultralytics)")
    parser.add_argument("--input", type=str, default=None, help="Image file or folder path")
    parser.add_argument("--lmdb", type=str, default=r"D:\apps\Datasets\VisDrone\test_data.lmdb", help="VisDrone LMDB path")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference resolution (DetectionBench default: 1280)")
    parser.add_argument("--conf", type=float, default=0.001, help="Evaluation NMS confidence threshold (COCO/Ultralytics default: 0.001)")
    parser.add_argument("--vis-conf", type=float, default=0.25, help="Visualization confidence threshold for drawing boxes")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (HF default: 0.7)")
    parser.add_argument("--max-det", type=int, default=500, help="Max detections per image (HF default: 500)")
    parser.add_argument("--no-letterbox", action="store_true", help="Disable aspect-ratio letterbox and stretch to square")
    parser.add_argument("--single-label", action="store_true", help="Disable multi-label NMS during evaluation")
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
        run_on_images(model, args.input, args.imgsz, device, args.output_dir, args)
    else:
        run_on_lmdb(
            model,
            args.lmdb,
            args.imgsz,
            device,
            args.output_dir,
            args,
        )


if __name__ == "__main__":
    main()
