# VisDrone_DetectionBench

Cấu hình chuẩn hóa để **train** và **inference** mô hình **YOLOv11n** trên bộ dữ liệu **VisDrone** (định dạng LMDB), đồng bộ với:
- Hugging Face: [`dronefreak/visdrone-yolo11n`](https://huggingface.co/dronefreak/visdrone-yolo11n)
- GitHub: [`dronefreak/DetectionBench`](https://github.com/dronefreak/DetectionBench)
- Framework nội bộ: [`BaseModel`](../BaseModel/README.md)

## 1. Cấu trúc thư mục

```text
VisDrone_DetectionBench/
├── __init__.py            # Export VisDroneBenchLMDBDataset, VisDroneBenchYOLO11n, VISDRONE_CLASSES
├── dataset.py             # VisDroneBenchLMDBDataset kế thừa BaseDataset (đọc trực tiếp LMDB)
├── model.py               # VisDroneBenchYOLO11n kế thừa BaseModel (hỗ trợ yolo11n.pt & hf:dronefreak/visdrone-yolo11n)
├── config.yaml            # Cấu hình BaseModel chuẩn DetectionBench (imgsz=1280, 100 epochs, SGD lr=0.01)
├── ultralytics_train.py   # Script export LMDB -> YOLO format và train bằng Ultralytics API (tùy chọn)
├── infer.py               # Script inference & đánh giá mAP trên ảnh/folder hoặc LMDB
└── README.md
```

## 2. Đường dẫn Dataset LMDB mặc định

- **Train:** `D:\apps\Datasets\VisDrone\train_data.lmdb` (6,472 ảnh)
- **Val:** `D:\apps\Datasets\VisDrone\val_data.lmdb` (549 ảnh)
- **Test:** `D:\apps\Datasets\VisDrone\test_data.lmdb` (1,611 ảnh)

## 3. Huấn luyện (Training)

### Cách 1: Dùng `BaseModel` trực tiếp trên LMDB (khuyến nghị nếu dùng hệ thống `BaseModel`)

```bash
# Kiểm tra kiến trúc & tham số mô hình
conda run -n Study python BaseModel/scripts/train.py --config VisDrone_DetectionBench/config.yaml --show

# Train từ yolo11n.pt (COCO pretrained)
conda run -n Study python BaseModel/scripts/train.py --config VisDrone_DetectionBench/config.yaml

# Fine-tune từ pretrained HuggingFace dronefreak/visdrone-yolo11n
conda run -n Study python BaseModel/scripts/train.py --config VisDrone_DetectionBench/config.yaml --cfg-options model.pretrained=hf:dronefreak/visdrone-yolo11n optimizer.lr=0.001

# Đánh giá checkpoint trên tập val
conda run -n Study python BaseModel/scripts/val.py --config VisDrone_DetectionBench/config.yaml --checkpoint work_dirs/visdrone_detectionbench_yolo11n/best.pth
```

### Cách 2: Dùng Ultralytics native (AutoBatch, Mosaic, EMA theo đúng DetectionBench)

```bash
# Export LMDB -> YOLO format và train 100 epochs, imgsz=1280
conda run -n Study python VisDrone_DetectionBench/ultralytics_train.py --weights yolo11n.pt --epochs 100 --imgsz 1280 --eval-test
```

## 4. Suy luận & Đánh giá (Inference)

### Inference bằng pretrained `dronefreak/visdrone-yolo11n` từ Hugging Face

```bash
# Đánh giá trên test_data.lmdb và lưu ảnh trực quan
conda run -n Study python VisDrone_DetectionBench/infer.py --source hf --lmdb D:\apps\Datasets\VisDrone\test_data.lmdb --max-samples 50

# Inference trên ảnh hoặc thư mục ảnh
conda run -n Study python VisDrone_DetectionBench/infer.py --source hf --input path/to/image_or_folder
```

### Inference bằng checkpoint đã train từ `BaseModel`

```bash
conda run -n Study python VisDrone_DetectionBench/infer.py --source basemodel --checkpoint work_dirs/visdrone_detectionbench_yolo11n/best.pth --lmdb D:\apps\Datasets\VisDrone\test_data.lmdb
```
