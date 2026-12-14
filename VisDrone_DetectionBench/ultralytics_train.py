"""Native Ultralytics / DetectionBench-recipe training & evaluation from VisDrone LMDBs.

Exports train_data.lmdb, val_data.lmdb, and test_data.lmdb to standard YOLO format
(images + labels + data.yaml) once, then runs Ultralytics YOLO11n training/eval with
DetectionBench's standardized hyperparameters (imgsz=1280, epochs=100, patience=25, lr0=0.01).
"""
import argparse
import io
import os
import pickle
from typing import Dict

import lmdb
import numpy as np
from PIL import Image
from tqdm import tqdm
import yaml

from VisDrone_DetectionBench.dataset import VISDRONE_CLASSES


DEFAULT_LMDBS: Dict[str, str] = {
    "train": r"D:\apps\Datasets\VisDrone\train_data.lmdb",
    "val": r"D:\apps\Datasets\VisDrone\val_data.lmdb",
    "test": r"D:\apps\Datasets\VisDrone\test_data.lmdb",
}


def export_lmdb_split(lmdb_path: str, out_root: str, split: str) -> int:
    """Export one LMDB split to YOLO images/<split> and labels/<split>."""
    if not os.path.exists(lmdb_path):
        raise FileNotFoundError(f"LMDB not found: {lmdb_path}")

    img_dir = os.path.join(out_root, "images", split)
    lbl_dir = os.path.join(out_root, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    env = lmdb.open(lmdb_path, readonly=True, lock=False)
    exported = 0
    with env.begin(write=False) as txn:
        total = txn.stat()["entries"]
        cursor = txn.cursor()
        for idx, (key_bytes, raw) in enumerate(tqdm(cursor, total=total, desc=f"Exporting {split}")):
            if key_bytes.startswith(b"__"):
                continue
            sample = pickle.loads(raw)
            filename = sample.get("filename", f"{split}_{idx:06d}.jpg")
            stem = os.path.splitext(os.path.basename(filename))[0]
            img_out = os.path.join(img_dir, f"{stem}.jpg")
            lbl_out = os.path.join(lbl_dir, f"{stem}.txt")

            if not (os.path.exists(img_out) and os.path.exists(lbl_out)):
                img = Image.open(io.BytesIO(sample["image"])).convert("RGB")
                img.save(img_out, format="JPEG", quality=95)

                boxes = np.asarray(sample.get("boxes", []), dtype=np.float32)
                labels = np.asarray(sample.get("labels", []), dtype=np.int64)
                lines = []
                for box, cls_id in zip(boxes, labels):
                    if 0 <= int(cls_id) < len(VISDRONE_CLASSES) and box[2] > 0 and box[3] > 0:
                        cx, cy, w, h = np.clip(box, 0.0, 1.0)
                        lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                with open(lbl_out, "w", encoding="utf-8") as f:
                    f.writelines(lines)
            exported += 1
    env.close()
    return exported


def prepare_yolo_dataset(out_root: str, lmdb_paths: Dict[str, str]) -> str:
    """Export all splits and write data.yaml for Ultralytics."""
    os.makedirs(out_root, exist_ok=True)
    for split, path in lmdb_paths.items():
        export_lmdb_split(path, out_root, split)

    data_yaml_path = os.path.join(out_root, "visdrone.yaml")
    data_cfg = {
        "path": os.path.abspath(out_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(VISDRONE_CLASSES),
        "names": {i: name for i, name in enumerate(VISDRONE_CLASSES)},
    }
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)
    return data_yaml_path


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv11n on VisDrone (exact dronefreak/visdrone-yolo11n recipe)")
    parser.add_argument("--export-dir", type=str, default="./work_dirs/visdrone_yolo_export", help="Directory for exported YOLO dataset")
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="Weights: 'yolo11n.pt', 'hf:dronefreak/visdrone-yolo11n', or local .pt")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (HF default: 100)")
    parser.add_argument("--imgsz", type=int, default=1280, help="Image size (HF default: 1280)")
    parser.add_argument("--batch", type=int, default=3, help="Batch size (HF default: 3, or -1 for AutoBatch)")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (HF default: 25)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial SGD learning rate (HF default: 0.01)")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers (HF default: 8)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (HF default: 0)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu'")
    parser.add_argument("--project", type=str, default="./work_dirs/ultralytics_visdrone", help="Ultralytics project output dir")
    parser.add_argument("--name", type=str, default="yolo11n_visdrone_1280", help="Run name")
    parser.add_argument("--export-only", action="store_true", help="Only export LMDB to YOLO format without training")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate on test split after training")
    return parser.parse_args()


def main():
    args = parse_args()
    data_yaml = prepare_yolo_dataset(args.export_dir, DEFAULT_LMDBS)
    print(f"YOLO dataset ready: {data_yaml}")
    if args.export_only:
        return

    from ultralytics import YOLO

    weights = args.weights
    if weights.startswith("hf:"):
        from huggingface_hub import hf_hub_download
        repo_id = weights[len("hf:") :]
        weights = hf_hub_download(repo_id=repo_id, filename="best.pt")

    model = YOLO(weights)
    # Exact hyperparameters extracted from dronefreak/visdrone-yolo11n best.pt train_args
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        pretrained=True,
        optimizer="SGD",
        lr0=args.lr0,
        lrf=0.01,
        cos_lr=True,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        nbs=64,
        amp=True,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        iou=0.7,
        max_det=500,
        # Exact DetectionBench augmentation recipe
        mosaic=1.0,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.3,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        erasing=0.4,
        auto_augment="randaugment",
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    if args.eval_test:
        model.val(data=data_yaml, split="test", imgsz=args.imgsz, iou=0.7, max_det=500, device=args.device)


if __name__ == "__main__":
    main()
