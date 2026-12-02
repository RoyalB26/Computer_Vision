import os
import sys

# Add project root to sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from concurrent.futures import ThreadPoolExecutor
import io
import json
import pickle
import random
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False

from BaseModel.core import DATASETS
from BaseModel.dataset import BaseDataset, close_lmdb, open_lmdb


@DATASETS.register_module()
class ACTION_SLOT_LMDBDataset(BaseDataset):
    """LMDB-based Action Slot dataset supporting single or multiple data_root paths.

    Matches the temporal strided frame sampling of the original TACO dataset:
      - Computes `step = num_frame // sequence_len` across the full scenario duration.
      - Builds up to `max_num = 50` strided 16-frame clips per scenario using verified existing LMDB keys.
      - Gracefully handles scenarios with `num_frame < 50` (including `16 <= num_frame < 50` and `num_frame < 16`)
        or non-contiguous frame numbers so every sample always yields exact `sequence_len` frames.
      - During `train`: randomly samples one of the strided clips (`random.randint`).
      - During `val`: selects the middle strided clip (`len(videos) // 2`).

    Args:
        data_root: Single directory path (str) or list of directory paths (List[str]).
        data_roots: Optional alias for data_root when configuring multiple roots.
        pipeline: Data transform pipeline.
        split: 'train' or 'val'.
        ann_file: Optional path to custom annotation json file.
        seed: Random seed for sample indexing.
        sequence_len: Number of video frames in clip.
        mask_every_frame: Frequency of mask extraction.
        min_frames: Minimum number of frames required for a valid scenario (default 1).
        use_obj_mask: Whether to load object instance masks from LMDB (default False).
        num_samples: Optional limit on total samples loaded.
        test_mode: Whether running in evaluation mode.
    """

    def __init__(
        self,
        data_root: Optional[Union[str, List[str]]] = None,
        data_roots: Optional[Union[str, List[str]]] = None,
        pipeline=None,
        split: str = "train",
        ann_file: Optional[str] = None,
        seed: int = 42,
        sequence_len: int = 16,
        mask_every_frame: int = 4,
        min_frames: int = 1,
        filter_non_contiguous: bool = False,
        use_obj_mask: bool = False,
        num_samples: Optional[int] = None,
        test_mode: bool = False,
        lmdb_readahead: Optional[bool] = None,
        fast_decode: bool = True,
        decode_threads: int = 4,
        ram_cache_gb: float = 0.0,
        **kwargs,
    ):
        self.split = split.lower()
        # None = tự động (bật readahead cho ổ mạng/FUSE, tắt cho ổ cục bộ)
        self.lmdb_readahead = lmdb_readahead
        self.fast_decode = fast_decode
        self.decode_threads = max(1, int(decode_threads))
        self.ram_cache_gb = max(0.0, float(ram_cache_gb))
        self._decode_pool: Optional[ThreadPoolExecutor] = None
        self._ram_cache_buf: Optional[torch.Tensor] = None
        self._ram_cache_buf_np: Optional[np.ndarray] = None
        self._ram_cache_offsets: Optional[torch.Tensor] = None
        self._ram_cache_key_to_idx: Dict[str, int] = {}
        self.seed = int(seed)
        self.sequence_len = sequence_len
        self.mask_every_frame = mask_every_frame
        self.min_frames = min_frames
        self.filter_non_contiguous = filter_non_contiguous
        self.use_obj_mask = use_obj_mask
        self.num_samples = num_samples
        self.stratified_sampling: bool = bool(kwargs.get("stratified_sampling", True))
        self._clip_rng = random.Random(self.seed)

        # 1. Normalize data_root(s) into a unified list of paths
        raw_roots = data_roots if data_roots is not None else data_root
        if raw_roots is None:
            self.data_roots: List[str] = []
        elif isinstance(raw_roots, (list, tuple)):
            self.data_roots = [str(r) for r in raw_roots]
        else:
            self.data_roots = [str(raw_roots)]

        # Keep primary data_root string for BaseDataset compatibility
        primary_root = self.data_roots[0] if self.data_roots else ""
        self.data_root = primary_root

        # Internal stores and LMDB environment cache
        self.label: Dict[str, Any] = {}
        self.videos_path: List[Dict[str, Any]] = []
        self.env_cache: Dict[str, Any] = {}

        super().__init__(
            data_root=primary_root,
            ann_file=ann_file,
            pipeline=pipeline,
            test_mode=test_mode,
        )

        # Kích hoạt OpenCV DCT-scaled fast decode khi pipeline chỉ gồm Action_Slot_Transform
        # Giúp giải mã JPEG 1536x512 thẳng về uint8 (16, 3, 256, 768) nhanh gấp ~4-9 lần
        self._fast_rgb_hw: Tuple[int, int] = (256, 768)
        self._fast_bg_hw: Tuple[int, int] = (32, 96)
        tf_list = getattr(getattr(self, "pipeline", None), "transforms", []) or []
        self._use_fast_cv2 = (
            _HAS_CV2
            and self.fast_decode
            and not self.use_obj_mask
            and len(tf_list) == 1
            and type(tf_list[0]).__name__ == "Action_Slot_Transform"
        )
        if self._use_fast_cv2:
            tf0 = tf_list[0]
            self._fast_rgb_hw = tuple(getattr(tf0, "video_size", (256, 768)))
            self._fast_bg_hw = tuple(getattr(tf0, "mask_size", (32, 96)))

        if self.ram_cache_gb > 0.0 and self.data_infos:
            self._build_ram_jpeg_cache(self.ram_cache_gb)

    # Các tiền tố ổ mạng/FUSE phổ biến (Kaggle input = GCS FUSE, Colab Drive = FUSE)
    _NETWORK_PREFIXES = ("/kaggle/input", "/content/drive", "/gcs", "/mnt/gcs")

    @classmethod
    def _is_network_path(cls, path: str) -> bool:
        """Phát hiện đường dẫn nằm trên ổ mạng / FUSE (đọc ngẫu nhiên từng trang 4KB rất chậm)."""
        raw = str(path).replace("\\", "/")
        p = os.path.abspath(path).replace("\\", "/")
        if raw.startswith(cls._NETWORK_PREFIXES) or p.startswith(cls._NETWORK_PREFIXES):
            return True
        try:
            best_mnt, best_fs = "", ""
            with open("/proc/mounts", "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 3 and p.startswith(parts[1]) and len(parts[1]) > len(best_mnt):
                        best_mnt, best_fs = parts[1], parts[2]
            return best_fs.startswith("fuse") or best_fs in ("nfs", "nfs4", "cifs", "smbfs")
        except Exception:
            return False

    def _get_lmdb_env(self, path: str):
        """Lazily initialize and cache LMDB environment for a path.

        readahead=False trên ổ đĩa cục bộ (tránh thrash RAM khi đọc ngẫu nhiên),
        nhưng tự bật readahead=True trên ổ mạng/FUSE: mỗi ảnh JPEG ~110KB = ~28 trang 4KB,
        với readahead=False sẽ thành ~28 lượt round-trip mạng riêng lẻ cho MỖI frame.
        """
        if path not in self.env_cache or self.env_cache[path] is None:
            readahead = self.lmdb_readahead
            if readahead is None:
                readahead = self._is_network_path(path)
            env, txn = open_lmdb(
                path,
                readonly=True,
                lock=False,
                readahead=readahead,
                meminit=False,
            )
            txn.abort()
            self.env_cache[path] = env
        return self.env_cache[path]

    @staticmethod
    def _get_prefix_keys(env, prefix_path: str) -> List[str]:
        """Return all keys in LMDB starting with prefix_path using key-only B-tree cursor iteration."""
        p = prefix_path.replace("\\", "/").rstrip("/") + "/"
        keys: List[str] = []
        with env.begin() as txn:
            cursor = txn.cursor()
            if cursor.set_range(p.encode("utf-8")):
                while True:
                    k_str = cursor.key().decode("utf-8")
                    if k_str.startswith(p):
                        keys.append(k_str)
                    else:
                        break
                    if not cursor.next():
                        break
        return keys

    @staticmethod
    def _match_bg_keys(
        video_keys: List[str],
        clean_bg_prefix: str,
        bg_set: set,
        bg_keys: List[str],
    ) -> List[str]:
        """Match each selected RGB frame key to its corresponding background mask key (or closest existing key)."""
        seg_temp: List[str] = []
        n_vid = len(video_keys)
        n_bg = len(bg_keys)
        for idx, vk in enumerate(video_keys):
            stem = vk.split("/")[-1].split(".")[0]
            cand = f"{clean_bg_prefix}/{stem}.png"
            if cand in bg_set:
                seg_temp.append(cand)
            else:
                bg_idx = min(n_bg - 1, int(round(idx * (n_bg - 1) / max(1, n_vid - 1))))
                seg_temp.append(bg_keys[bg_idx])
        return seg_temp

    def _build_scenario_clips(
        self,
        rgb_keys: List[str],
        bg_keys: List[str],
        clean_rgb_prefix: str,
        clean_bg_prefix: str,
    ) -> Tuple[List[List[str]], List[List[str]], str]:
        """Build strided clips of length `self.sequence_len` for both `num_frame >= 50` and `num_frame < 50`.
        
        Returns:
            (videos, segs, case_type) where case_type is one of:
              - 'case1_ge50' (num_frame >= 50 and n_rgb >= 50)
              - 'case2_16to49' (16 <= n_rgb < 50)
              - 'case3_lt16' (n_rgb < 16)
        """
        videos: List[List[str]] = []
        segs: List[List[str]] = []
        if not rgb_keys or not bg_keys:
            return videos, segs, "unknown"

        rgb_set = set(rgb_keys)
        bg_set = set(bg_keys)
        max_num = 50
        n_rgb = len(rgb_keys)
        ext = os.path.splitext(rgb_keys[0])[1] or ".jpg"
        case_type = "unknown"

        try:
            start_frame = int(rgb_keys[0].split("/")[-1].split(".")[0])
            end_frame = int(rgb_keys[-1].split("/")[-1].split(".")[0])
            num_frame = end_frame - start_frame + 1
        except (ValueError, IndexError):
            start_frame, end_frame, num_frame = 0, n_rgb - 1, n_rgb

        # 1. Standard TACO strided sampling when num_frame >= 50 and n_rgb >= 50
        if num_frame >= 50 and n_rgb >= 50:
            step = max(1, num_frame // self.sequence_len)
            for m in range(max_num):
                start = start_frame + m
                if start_frame + (self.sequence_len - 1) * step > end_frame:
                    break
                videos_temp: List[str] = []
                for i in range(start, end_frame + 1, step):
                    rgb_k = f"{clean_rgb_prefix}/{str(i).zfill(8)}{ext}"
                    if rgb_k in rgb_set:
                        videos_temp.append(rgb_k)
                    if len(videos_temp) == self.sequence_len:
                        break
                if len(videos_temp) == self.sequence_len:
                    videos.append(videos_temp)
                    segs.append(self._match_bg_keys(videos_temp, clean_bg_prefix, bg_set, bg_keys))
            if videos:
                case_type = "case1_ge50"

        # 2. Fallback for scenarios with num_frame < 50 (or sparse frame numbering where `videos` is still empty)
        if not videos:
            if n_rgb >= self.sequence_len:
                case_type = "case2_16to49"
                step_idx = max(1, n_rgb // self.sequence_len)
                max_start = n_rgb - (self.sequence_len - 1) * step_idx
                for m in range(min(max_num, max(1, max_start))):
                    videos_temp = [rgb_keys[m + k * step_idx] for k in range(self.sequence_len)]
                    videos.append(videos_temp)
                    segs.append(self._match_bg_keys(videos_temp, clean_bg_prefix, bg_set, bg_keys))
            else:
                # 0 < n_rgb < sequence_len: uniform temporal interpolation to exact `sequence_len` frames
                case_type = "case3_lt16"
                idxs = np.linspace(0, n_rgb - 1, self.sequence_len).round().astype(int).tolist()
                videos_temp = [rgb_keys[i] for i in idxs]
                videos.append(videos_temp)
                segs.append(self._match_bg_keys(videos_temp, clean_bg_prefix, bg_set, bg_keys))

        return videos, segs, case_type

    def load_annotations(self) -> List[Dict[str, Any]]:
        """Scan annotation entries, resolve LMDB paths, and build strided frame sequences."""
        # Determine annotation file path
        if getattr(self, "ann_file", None) and os.path.exists(self.ann_file):
            data_path = self.ann_file
        elif self.split == "train":
            data_path = "action_slot/taco_train_label.json"
        else:
            data_path = "action_slot/taco_val_label.json"

        # Resolve relative to root_dir if needed
        if not os.path.isabs(data_path) and not os.path.exists(data_path):
            alt_path = os.path.join(root_dir, data_path)
            if os.path.exists(alt_path):
                data_path = alt_path

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Annotation file not found at: {data_path}")

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        disable_tqdm = local_rank > 0

        # 0. Kiểm tra và nạp từ cache file nếu đã được tạo từ trước (load tức thì trong 0.05 giây)
        cache_candidates = [
            os.path.join("./work_dirs", f".cache_taco_{self.split}.pkl"),
            os.path.join(os.path.dirname(data_path), f".cache_taco_{self.split}.pkl"),
            f".cache_taco_{self.split}.pkl",
        ]

        def _try_load_cache() -> Optional[List[Dict[str, Any]]]:
            for cp in cache_candidates:
                if os.path.exists(cp):
                    try:
                        with open(cp, "rb") as f:
                            cached = pickle.load(f)
                        if isinstance(cached, dict) and "videos_path" in cached and len(cached["videos_path"]) > 0:
                            # Kiểm tra xem cache có đúng với data_root hiện tại hay không (tránh xung đột khi chuyển giữa Local / Colab / Kaggle)
                            cached_roots = cached.get("data_roots", [])
                            current_roots = [os.path.abspath(r) for r in self.data_roots]
                            if cached_roots and cached_roots != current_roots:
                                continue

                            # Kiểm tra tính tồn tại của tệp trên máy hiện tại
                            sample_rgb = cached["videos_path"][0].get("rgb_path", "")
                            if not os.path.exists(sample_rgb):
                                continue
                            self.videos_path = cached["videos_path"]
                            self.label = cached.get("label", {})
                            if not disable_tqdm:
                                print(f"[{self.split.upper()} DATASET] Nạp siêu tốc {len(self.videos_path)} scenarios từ file cache: {cp}")
                            indices = self._select_indices(disable_tqdm=disable_tqdm)
                            return [{"lmdb_idx": idx} for idx in indices]
                    except Exception:
                        pass
            return None

        cached_res = _try_load_cache()
        if cached_res is not None:
            return cached_res

        # Nếu chạy Multi-GPU (accelerate launch / DDP), chỉ để Rank 0 quét đĩa & ghi cache, các Rank khác chờ nạp cache
        if world_size > 1 and local_rank > 0:
            import time
            for _ in range(600):  # Chờ tối đa 120 giây cho Rank 0 tạo cache
                time.sleep(0.2)
                cached_res = _try_load_cache()
                if cached_res is not None:
                    return cached_res

        # 1. Khám phá toàn bộ các thư mục Town LMDB qua các data_roots (chỉ 1 pass duy nhất, tránh gọi os.path.exists hàng ngàn lần trên Kaggle)
        town_info: Dict[str, Dict[str, Any]] = {}
        for root in tqdm(self.data_roots, desc=f"[{self.split.upper()} DATASET] Discovering towns in data_roots", dynamic_ncols=True, disable=disable_tqdm):
            if not os.path.exists(root):
                continue

            root_rgb = os.path.join(root, "rgb_front")
            root_bg = os.path.join(root, "mask_background")
            root_obj = os.path.join(root, "mask_object")
            if os.path.exists(root_rgb) and os.path.exists(root_bg):
                base_name = os.path.basename(os.path.normpath(root))
                norm_name = base_name.replace("_lmdb", "")
                t_info = {
                    "rgb": root_rgb,
                    "bg": root_bg,
                    "obj": root_obj if os.path.exists(root_obj) else None,
                }
                town_info[norm_name] = t_info
                town_info[base_name] = t_info

            if os.path.isdir(root):
                try:
                    sub_items = os.listdir(root)
                    for item in tqdm(sub_items, desc=f"[{self.split.upper()} DATASET] Scanning {os.path.basename(root)}", leave=False, dynamic_ncols=True, disable=disable_tqdm):
                        item_dir = os.path.join(root, item)
                        if not os.path.isdir(item_dir):
                            continue
                        sub_rgb = os.path.join(item_dir, "rgb_front")
                        sub_bg = os.path.join(item_dir, "mask_background")
                        sub_obj = os.path.join(item_dir, "mask_object")
                        if os.path.exists(sub_rgb) and os.path.exists(sub_bg):
                            norm_name = item.replace("_lmdb", "")
                            t_info = {
                                "rgb": sub_rgb,
                                "bg": sub_bg,
                                "obj": sub_obj if os.path.exists(sub_obj) else None,
                            }
                            town_info[norm_name] = t_info
                            town_info[item] = t_info
                except Exception:
                    pass

        # 1.1 Chỉ quét key-index trên `mask_background` của các Town thực sự cần cho split hiện tại:
        #   - `mask_background/data.mdb` chỉ nặng ~40MB/town (nhỏ hơn 45 lần so với `rgb_front/data.mdb` nặng 2-15GB)
        #     và có các B+tree leaf pages nằm liền kề nhau 100% (0 overflow pages).
        #   - Đọc tuần tự `mask_background/data.mdb` theo chunk 16MB vào OS Page Cache + mở với `readahead=True`
        #     giúp tránh hoàn toàn hàng chục ngàn lượt đọc ngẫu nhiên 4KB qua mạng (FUSE) trên Kaggle/Colab.
        from collections import defaultdict
        import lmdb
        town_key_index: Dict[str, Dict[str, List[str]]] = {}
        required_norm_towns = {k.split("/")[0].replace("_lmdb", "") for k in data.keys()}
        unique_bg_lmdb_paths = sorted({
            town_info[nt]["bg"]
            for nt in required_norm_towns
            if nt in town_info and town_info[nt].get("bg")
        })

        def _index_lmdb_fast(lmdb_path: str) -> Dict[str, List[str]]:
            pdict = defaultdict(list)
            try:
                mdb_file = os.path.join(lmdb_path, "data.mdb")
                if os.path.exists(mdb_file) and os.path.getsize(mdb_file) <= 256 * 1024 * 1024:
                    # Đọc tuần tự file nhỏ (mask_background ~40MB) vào OS Page Cache chỉ với vài syscall 16MB
                    with open(mdb_file, "rb") as f_warm:
                        while f_warm.read(16 * 1024 * 1024):
                            pass
                env = lmdb.open(
                    lmdb_path,
                    readonly=True,
                    lock=False,
                    readahead=True,
                    meminit=False,
                    max_readers=128,
                )
                with env.begin(write=False) as txn:
                    cur = txn.cursor()
                    if cur.first():
                        while True:
                            k_str = cur.key().decode("utf-8")
                            pfx = "/".join(k_str.split("/")[:-1])
                            pdict[pfx].append(k_str)
                            if not cur.next():
                                break
                env.close()
            except Exception:
                pass
            return pdict

        for bg_lmdb_path in tqdm(unique_bg_lmdb_paths, desc=f"[{self.split.upper()} DATASET] Indexing LMDB keys", dynamic_ncols=True, disable=disable_tqdm):
            town_key_index[bg_lmdb_path] = _index_lmdb_fast(bg_lmdb_path)

        # 2. Cơ chế tra cứu key in-memory từ town_key_index
        def get_town_prefix_keys(lmdb_path: str, target_prefix: str) -> List[str]:
            if lmdb_path not in town_key_index:
                town_key_index[lmdb_path] = _index_lmdb_fast(lmdb_path)
            return town_key_index[lmdb_path].get(target_prefix, [])

        self.videos_path = []
        self.label = {}
        case_counts = {"case1_ge50": 0, "case2_16to49": 0, "case3_lt16": 0}
        non_contiguous_count = 0

        for k, v in tqdm(data.items(), desc=f"[{self.split.upper()} DATASET] Loading scenarios", dynamic_ncols=True, disable=disable_tqdm):
            split_path = k.split("/")
            town_key = split_path[0]
            norm_town = town_key.replace("_lmdb", "")
            folder_name = split_path[0] + "_lmdb"
            raw_folder = split_path[0]

            rgb_prefix = os.path.join(split_path[1], "variant_scenario", split_path[2], "rgb", "front")
            bg_prefix = os.path.join(split_path[1], "variant_scenario", split_path[2], "mask", "background")
            obj_prefix = os.path.join(split_path[1], "variant_scenario", split_path[2], "mask", "object")

            clean_rgb_prefix = rgb_prefix.replace("\\", "/").rstrip("/")
            clean_bg_prefix = bg_prefix.replace("\\", "/").rstrip("/")

            matched_rgb = None
            matched_bg = None
            matched_obj = None
            rgb_keys: List[str] = []
            bg_keys: List[str] = []

            # Tra cứu siêu tốc O(1) qua pre-discovered town_info (suy xuất rgb_keys trực tiếp từ bg_keys để không phải quét file rgb_front 50GB)
            if norm_town in town_info:
                info = town_info[norm_town]
                b_keys = get_town_prefix_keys(info["bg"], clean_bg_prefix)
                if b_keys:
                    matched_rgb = info["rgb"]
                    matched_bg = info["bg"]
                    matched_obj = info["obj"]
                    bg_keys = b_keys
                    rgb_keys = [f"{clean_rgb_prefix}/{bk.split('/')[-1].split('.')[0]}.jpg" for bk in b_keys]

            # Fallback tra cứu truyền thống nếu town chưa có trong pre-discovery
            if matched_rgb is None:
                for root in self.data_roots:
                    candidates = [
                        (
                            os.path.join(root, folder_name, "rgb_front"),
                            os.path.join(root, folder_name, "mask_background"),
                            os.path.join(root, folder_name, "mask_object"),
                        ),
                        (
                            os.path.join(root, raw_folder, "rgb_front"),
                            os.path.join(root, raw_folder, "mask_background"),
                            os.path.join(root, raw_folder, "mask_object"),
                        ),
                    ]
                    if os.path.basename(os.path.normpath(root)) in (folder_name, raw_folder):
                        candidates.insert(
                            1,
                            (
                                os.path.join(root, "rgb_front"),
                                os.path.join(root, "mask_background"),
                                os.path.join(root, "mask_object"),
                            ),
                        )

                    for c_rgb, c_bg, c_obj in candidates:
                        if os.path.exists(c_rgb) and os.path.exists(c_bg):
                            b_keys = get_town_prefix_keys(c_bg, clean_bg_prefix)
                            if b_keys:
                                matched_rgb, matched_bg, matched_obj = c_rgb, c_bg, c_obj
                                bg_keys = b_keys
                                rgb_keys = [f"{clean_rgb_prefix}/{bk.split('/')[-1].split('.')[0]}.jpg" for bk in b_keys]
                                break
                    if matched_rgb is not None:
                        break

            if matched_rgb is None or len(rgb_keys) < self.min_frames or not bg_keys:
                continue

            # Kiểm tra xem video có bị khuyết số frame ở giữa hay không
            is_non_contiguous = False
            try:
                s_frame = int(rgb_keys[0].split("/")[-1].split(".")[0])
                e_frame = int(rgb_keys[-1].split("/")[-1].split(".")[0])
                if len(rgb_keys) != (e_frame - s_frame + 1):
                    is_non_contiguous = True
                    non_contiguous_count += 1
            except Exception:
                pass

            # Loại bỏ các video bị khiếm khuyết nếu filter_non_contiguous=True
            if self.filter_non_contiguous and is_non_contiguous:
                continue

            videos, segs, case_type = self._build_scenario_clips(
                rgb_keys=rgb_keys,
                bg_keys=bg_keys,
                clean_rgb_prefix=clean_rgb_prefix,
                clean_bg_prefix=clean_bg_prefix,
            )

            if not videos:
                continue

            if case_type in case_counts:
                case_counts[case_type] += 1

            self.videos_path.append({
                "scenario_key": k,
                "rgb_path": matched_rgb,
                "mask_bg_path": matched_bg,
                "mask_obj_path": matched_obj,
                "rgb_prefix": rgb_prefix,
                "bg_prefix": bg_prefix,
                "obj_prefix": obj_prefix,
                "videos": videos,
                "segs": segs,
                "label": v,
            })
            self.label[k] = v

        # Close all LMDB handles in parent process before DataLoader forks worker processes
        close_lmdb()
        self.env_cache.clear()

        # Tự động lưu cache index nguyên tử (atomic write) để tái sử dụng ngay lập tức và an toàn cho Multi-GPU
        if len(self.videos_path) > 0:
            for save_dir in ["./work_dirs", os.path.dirname(data_path)]:
                try:
                    os.makedirs(save_dir, exist_ok=True)
                    cache_file = os.path.join(save_dir, f".cache_taco_{self.split}.pkl")
                    tmp_file = f"{cache_file}.tmp.{os.getpid()}"
                    with open(tmp_file, "wb") as f:
                        pickle.dump({
                            "data_roots": [os.path.abspath(r) for r in self.data_roots],
                            "videos_path": self.videos_path,
                            "label": self.label,
                            "case_counts": case_counts,
                            "non_contiguous_count": non_contiguous_count,
                        }, f)
                    os.replace(tmp_file, cache_file)
                    if not disable_tqdm:
                        print(f"[{self.split.upper()} DATASET] Đã lưu file cache: {cache_file}")
                    break
                except Exception:
                    pass

        # In thống kê số lượng video thuộc mỗi trường hợp ra terminal
        total = len(self.videos_path)
        if not disable_tqdm:
            print(f"[{self.split.upper()} DATASET] Thống kê số lượng video:")
            print(f"  + Tổng số scenario hợp lệ : {total}")
            print(f"  + Trường hợp 1 (>=50 frames liên tục) : {case_counts['case1_ge50']}")
            print(f"  + Trường hợp 2 (16 - 49 frames thực tế) : {case_counts['case2_16to49']}")
            print(f"  + Trường hợp 3 (<16 frames, nội suy đều): {case_counts['case3_lt16']}")
            if self.filter_non_contiguous:
                print(f"  + Đã loại bỏ số video bị khuyết frame ở giữa: {non_contiguous_count}")
            else:
                print(f"  + Số video bị khuyết số frame ở giữa  : {non_contiguous_count}")

        indices = self._select_indices(disable_tqdm=disable_tqdm)
        return [{"lmdb_idx": idx} for idx in indices]

    def _select_indices(self, disable_tqdm: bool = False) -> List[int]:
        """Select scenario indices deterministically by `self.seed`.

        When `0 < self.num_samples < total` and `self.stratified_sampling` is True,
        uses greedy multi-label chi-square stratification over the 64 actor classes
        and 4 ego classes so the sampled subset mirrors the full split's GT distribution.
        """
        total = len(self.videos_path)
        if not self.num_samples or self.num_samples >= total or not self.stratified_sampling:
            indices = list(range(total))
            random.Random(self.seed).shuffle(indices)
            if self.num_samples and self.num_samples < total:
                indices = indices[: int(self.num_samples)]
            return indices

        k = int(self.num_samples)
        num_actor = 64
        num_ego = 4
        Y = np.zeros((total, num_actor + num_ego), dtype=np.float64)

        for i, item in enumerate(self.videos_path):
            lbl = item.get("label") or self.label.get(item.get("scenario_key", ""), {})
            agents = lbl.get("agents")
            if agents is not None:
                arr = np.asarray(agents, dtype=np.float64)
                n_copy = min(num_actor, arr.shape[0])
                Y[i, :n_copy] = (arr[:n_copy] > 0.5).astype(np.float64)
            ego_val = lbl.get("ego")
            if ego_val is not None:
                e_idx = int(ego_val)
                if 0 <= e_idx < num_ego:
                    Y[i, num_actor + e_idx] = 1.0

        full_counts = Y.sum(axis=0)
        target_counts = (k / float(total)) * full_counts
        weights = 1.0 / (target_counts + 0.5)
        weights[num_actor:] *= 0.5  # Keep 64 actor classes primary while balancing ego

        np_rng = np.random.RandomState(self.seed)
        selected: List[int] = []
        remaining = np.ones(total, dtype=bool)
        cur_counts = np.zeros(num_actor + num_ego, dtype=np.float64)

        for _ in range(k):
            rem_idx = np.flatnonzero(remaining)
            rem_counts = target_counts - cur_counts
            # Exact delta in sum_c w_c * (T_c - S_c)^2 for adding each candidate sample
            delta = Y[rem_idx] @ (weights * (1.0 - 2.0 * rem_counts))
            delta = delta + np_rng.uniform(0.0, 1e-7, size=rem_idx.shape[0])
            chosen = int(rem_idx[int(np.argmin(delta))])
            selected.append(chosen)
            remaining[chosen] = False
            cur_counts += Y[chosen]

        random.Random(self.seed).shuffle(selected)

        if not disable_tqdm:
            full_act_p = full_counts[:num_actor] / max(total, 1)
            sub_act_p = cur_counts[:num_actor] / max(k, 1)
            mae_act = float(np.mean(np.abs(full_act_p - sub_act_p)))
            max_act = float(np.max(np.abs(full_act_p - sub_act_p)))
            active_full = int((full_counts[:num_actor] > 0).sum())
            active_sub = int((cur_counts[:num_actor] > 0).sum())
            full_ego_p = np.round(full_counts[num_actor:] / max(total, 1), 3).tolist()
            sub_ego_p = np.round(cur_counts[num_actor:] / max(k, 1), 3).tolist()
            print(
                f"[{self.split.upper()} STRATIFIED] seed={self.seed} | k={k}/{total} | "
                f"active_cls={active_sub}/{active_full} | actor_MAE={mae_act:.4f} (max={max_act:.4f}) | "
                f"ego_full={full_ego_p} vs sub={sub_ego_p}"
            )

        return selected

    def get_first_n_images_by_prefix(self, env, prefix_path: str, num_images: int = 16):
        """Retrieve up to num_images from LMDB matching prefix."""
        clean_prefix = prefix_path.replace("\\", "/")
        results = []

        with env.begin() as txn:
            cursor = txn.cursor()
            key_bytes = clean_prefix.encode("utf-8")
            if cursor.set_range(key_bytes):
                for _ in range(num_images):
                    key, val = cursor.item()
                    key_str = key.decode("utf-8")

                    if clean_prefix in key_str:
                        sample = pickle.loads(val)
                        results.append(sample)
                    else:
                        break

                    if not cursor.next():
                        break

        return results

    @staticmethod
    def _fetch_samples_by_keys(env, keys: List[str]) -> List[Any]:
        """Fetch and unpickle exact keys from LMDB in a single zero-copy read transaction."""
        results = []
        with env.begin(buffers=True) as txn:
            for k in keys:
                val = txn.get(k.encode("utf-8"))
                if val is not None:
                    results.append(pickle.loads(val))
        return results

    def _build_ram_jpeg_cache(self, budget_gb: float) -> None:
        """Preload raw compressed JPEG/PNG bytes into a single shared-memory uint8 buffer.

        Uses one contiguous ``torch.uint8`` tensor with ``share_memory_()`` + ``int64`` offsets
        so DataLoader multiprocessing workers share the exact same RAM without Copy-on-Write
        duplication. For ``val``, caches 100% of the fixed middle clip per scenario; for ``train``,
        fills round-robin across clip indices so every scenario gets coverage up to ``budget_gb``.
        """
        budget_bytes = int(budget_gb * (1024 ** 3))
        if budget_bytes <= 0:
            return

        # 1. Collect ordered unique (lmdb_path, key) pairs
        seen_keys: set = set()
        ordered_items: List[Tuple[str, str]] = []

        scenario_indices = [info["lmdb_idx"] for info in self.data_infos]
        if self.split != "train":
            for real_idx in scenario_indices:
                path = self.videos_path[real_idx]
                v_clips = path.get("videos", [])
                s_clips = path.get("segs", [])
                if not v_clips:
                    continue
                mid = len(v_clips) // 2
                for k in v_clips[mid]:
                    if k not in seen_keys:
                        seen_keys.add(k)
                        ordered_items.append((path["rgb_path"], k))
                if mid < len(s_clips):
                    for i in range(0, self.sequence_len, self.mask_every_frame):
                        if i < len(s_clips[mid]):
                            sk = s_clips[mid][i]
                            if sk not in seen_keys:
                                seen_keys.add(sk)
                                ordered_items.append((path["mask_bg_path"], sk))
        else:
            max_clips = max(
                (len(self.videos_path[idx].get("videos", [])) for idx in scenario_indices),
                default=0,
            )
            # Round-robin across clip index so every scenario gets cached early
            est_max_keys = max(1, budget_bytes // (64 * 1024))
            for clip_idx in range(max_clips):
                if len(ordered_items) >= est_max_keys:
                    break
                for real_idx in scenario_indices:
                    path = self.videos_path[real_idx]
                    v_clips = path.get("videos", [])
                    s_clips = path.get("segs", [])
                    if clip_idx >= len(v_clips):
                        continue
                    for k in v_clips[clip_idx]:
                        if k not in seen_keys:
                            seen_keys.add(k)
                            ordered_items.append((path["rgb_path"], k))
                    if clip_idx < len(s_clips):
                        for i in range(0, self.sequence_len, self.mask_every_frame):
                            if i < len(s_clips[clip_idx]):
                                sk = s_clips[clip_idx][i]
                                if sk not in seen_keys:
                                    seen_keys.add(sk)
                                    ordered_items.append((path["mask_bg_path"], sk))
                    if len(ordered_items) >= est_max_keys:
                        break

        if not ordered_items:
            return

        # 2. Pre-allocate single buffer (capped by realistic size for val) to avoid 2x peak RAM
        est_bytes = min(budget_bytes, max(1024 * 1024, len(ordered_items) * 160 * 1024))
        buf = torch.empty(est_bytes, dtype=torch.uint8)
        buf_np = buf.numpy()

        # Group by LMDB path while preserving approximate round-robin priority
        # Read in batches per LMDB path using zero-copy buffers=True
        by_lmdb: Dict[str, List[str]] = {}
        for lmdb_path, key_str in ordered_items:
            by_lmdb.setdefault(lmdb_path, []).append(key_str)

        offsets_list: List[int] = [0]
        key_to_idx: Dict[str, int] = {}
        cursor_pos = 0
        reached_budget = False

        for lmdb_path, keys in by_lmdb.items():
            if reached_budget:
                break
            env = self._get_lmdb_env(lmdb_path)
            with env.begin(buffers=True) as txn:
                for k in keys:
                    val = txn.get(k.encode("utf-8"))
                    if val is None:
                        continue
                    sample = pickle.loads(val)
                    raw_img = sample.get("image") if isinstance(sample, dict) else None
                    if raw_img is None:
                        continue
                    n_bytes = len(raw_img)
                    if cursor_pos + n_bytes > est_bytes:
                        reached_budget = True
                        break
                    buf_np[cursor_pos : cursor_pos + n_bytes] = np.frombuffer(raw_img, dtype=np.uint8)
                    key_to_idx[k] = len(offsets_list) - 1
                    cursor_pos += n_bytes
                    offsets_list.append(cursor_pos)

        if cursor_pos == 0:
            return

        # Trim unused tail if significantly smaller than pre-allocated buffer (e.g. val)
        if cursor_pos < int(est_bytes * 0.90):
            trimmed = torch.empty(cursor_pos, dtype=torch.uint8)
            trimmed.copy_(buf[:cursor_pos])
            del buf, buf_np
            buf = trimmed
        else:
            buf = buf[:cursor_pos]

        shm_mode = "process RAM (fork zero-copy)"
        try:
            buf.share_memory_()
            offsets = torch.tensor(offsets_list, dtype=torch.int64).share_memory_()
            shm_mode = "shared memory (/dev/shm)"
        except RuntimeError:
            # Colab/Docker /dev/shm is smaller than total system RAM (e.g. ~20GB vs 51GB).
            # A read-only contiguous uint8 tensor in regular RAM is still shared zero-copy
            # across Linux forked DataLoader workers without Copy-on-Write overhead.
            offsets = torch.tensor(offsets_list, dtype=torch.int64)

        self._ram_cache_buf = buf
        self._ram_cache_buf_np = buf.numpy()
        self._ram_cache_offsets = offsets
        self._ram_cache_key_to_idx = key_to_idx

        used_gb = cursor_pos / (1024 ** 3)
        print(
            f"[{self.split.upper()} RAM JPEG CACHE] Preloaded {len(key_to_idx):,} frames "
            f"({used_gb:.2f} GB / budget {budget_gb:.2f} GB, {shm_mode})."
        )

    def _fetch_samples_by_keys_cached(self, env, keys: List[str]) -> List[Any]:
        """Fetch raw image dicts from shared RAM JPEG cache first, falling back to LMDB on miss."""
        if self._ram_cache_buf is None or not self._ram_cache_key_to_idx:
            return self._fetch_samples_by_keys(env, keys)

        if self._ram_cache_buf_np is None:
            self._ram_cache_buf_np = self._ram_cache_buf.numpy()

        buf_np = self._ram_cache_buf_np
        offsets = self._ram_cache_offsets
        k2i = self._ram_cache_key_to_idx

        results: List[Any] = [None] * len(keys)
        miss_positions: List[int] = []
        for pos, k in enumerate(keys):
            idx = k2i.get(k)
            if idx is not None:
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                results[pos] = {"image": memoryview(buf_np[start:end])}
            else:
                miss_positions.append(pos)

        if miss_positions:
            with env.begin(buffers=True) as txn:
                for pos in miss_positions:
                    val = txn.get(keys[pos].encode("utf-8"))
                    if val is not None:
                        results[pos] = pickle.loads(val)

        return [r for r in results if r is not None]

    def _get_decode_pool(self) -> Optional[ThreadPoolExecutor]:
        if self.decode_threads <= 1:
            return None
        if self._decode_pool is None:
            self._decode_pool = ThreadPoolExecutor(max_workers=self.decode_threads)
        return self._decode_pool

    def _decode_rgb_frames_cv2(
        self, videos: List[Dict[str, Any]], target_hw: Tuple[int, int] = (256, 768)
    ) -> torch.Tensor:
        """Giải mã trực tiếp các JPEG bytes sang uint8 Tensor (T, 3, H, W) bằng OpenCV/libjpeg-turbo DCT 1/2 song song."""
        target_h, target_w = target_hw
        n = min(len(videos), self.sequence_len)
        arr = np.empty((self.sequence_len, target_h, target_w, 3), dtype=np.uint8)

        def _decode_one(i: int) -> None:
            raw = videos[i]["image"]
            buf = np.frombuffer(raw, dtype=np.uint8)
            mat = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_2)
            if mat is None or mat.shape[0] < target_h or mat.shape[1] < target_w:
                mat = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if mat is None:
                pil_img = Image.open(io.BytesIO(raw)).convert("RGB").resize((target_w, target_h), Image.BILINEAR)
                arr[i] = np.asarray(pil_img, dtype=np.uint8)
                return
            if mat.shape[0] != target_h or mat.shape[1] != target_w:
                mat = cv2.resize(mat, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            cv2.cvtColor(mat, cv2.COLOR_BGR2RGB, dst=arr[i])

        pool = self._get_decode_pool() if n >= 4 else None
        if pool is not None:
            list(pool.map(_decode_one, range(n)))
        else:
            for i in range(n):
                _decode_one(i)

        for i in range(n, self.sequence_len):
            arr[i] = arr[n - 1]
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()

    def _decode_bg_masks_cv2(
        self, bg_masks: List[Dict[str, Any]], target_hw: Tuple[int, int] = (32, 96)
    ) -> torch.Tensor:
        """Giải mã trực tiếp PNG mask sang float32 Tensor (T_mask, 1, H, W) trong [0, 1]."""
        target_h, target_w = target_hw
        expected_len = max(1, self.sequence_len // self.mask_every_frame)
        n = min(len(bg_masks), expected_len)
        arr = np.empty((expected_len, 1, target_h, target_w), dtype=np.uint8)
        for i in range(n):
            buf = np.frombuffer(bg_masks[i]["image"], dtype=np.uint8)
            mat = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if mat is None:
                pil_m = Image.open(io.BytesIO(bg_masks[i]["image"])).convert("L").resize((target_w, target_h), Image.NEAREST)
                arr[i, 0] = np.asarray(pil_m, dtype=np.uint8)
                continue
            if mat.shape[0] != target_h or mat.shape[1] != target_w:
                mat = cv2.resize(mat, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            arr[i, 0] = mat
        for i in range(n, expected_len):
            arr[i, 0] = arr[n - 1, 0]
        return torch.from_numpy(arr).float().div_(255.0)

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        """Fetch strided clip frames and ground-truth targets."""
        real_idx = self.data_infos[idx]["lmdb_idx"]
        path = self.videos_path[real_idx]
        label = path.get("label") or self.label[path["scenario_key"]]

        rgb_env = self._get_lmdb_env(path["rgb_path"])
        bg_env = self._get_lmdb_env(path["mask_bg_path"])

        videos_clips = path.get("videos", [])
        segs_clips = path.get("segs", [])

        if videos_clips:
            if self.split == "train":
                sample_idx = self._clip_rng.randint(0, len(videos_clips) - 1)
            else:
                sample_idx = len(videos_clips) // 2

            seq_video_keys = videos_clips[sample_idx]
            seq_seg_all_keys = segs_clips[sample_idx]
            seq_seg_keys = [
                seq_seg_all_keys[i]
                for i in range(0, self.sequence_len, self.mask_every_frame)
                if i < len(seq_seg_all_keys)
            ]

            videos = self._fetch_samples_by_keys_cached(rgb_env, seq_video_keys)
            bg_masks = self._fetch_samples_by_keys_cached(bg_env, seq_seg_keys)
        else:
            videos = self.get_first_n_images_by_prefix(rgb_env, path["rgb_prefix"], num_images=self.sequence_len)
            raw_bg = self.get_first_n_images_by_prefix(bg_env, path["bg_prefix"], num_images=self.sequence_len)
            bg_masks = [s for i, s in enumerate(raw_bg) if i % self.mask_every_frame == 0]

        # Chỉ giữ scenario_key nhẹ trong path để tránh pickle & quét to_device qua 1,600 chuỗi clip dư thừa mỗi sample
        target: Dict[str, Any] = {
            "bg_seg": [],
            "obj_masks": [],
            "raw": [],
            "ego": torch.tensor(label["ego"]),
            "actor": torch.FloatTensor(label["agents"]),
            "path": {"scenario_key": path["scenario_key"]},
        }

        if self._use_fast_cv2:
            data: Any = self._decode_rgb_frames_cv2(videos, self._fast_rgb_hw) if videos else []
            if bg_masks:
                target["bg_seg"] = self._decode_bg_masks_cv2(bg_masks, self._fast_bg_hw)
            return {"inputs": data, "targets": target}

        data = []

        if videos:
            for sample in videos:
                img = Image.open(io.BytesIO(sample["image"])).convert("RGB")
                data.append(img)

        if bg_masks:
            for sample in bg_masks:
                img = Image.open(io.BytesIO(sample["image"])).convert("L")
                target["bg_seg"].append(img)

        # Guarantee exact sequence length and background mask count across all batch items
        if data:
            while len(data) < self.sequence_len:
                data.append(data[-1].copy())
            if len(data) > self.sequence_len:
                data = data[:self.sequence_len]

        expected_bg_len = max(1, self.sequence_len // self.mask_every_frame)
        if target["bg_seg"]:
            while len(target["bg_seg"]) < expected_bg_len:
                target["bg_seg"].append(target["bg_seg"][-1].copy())
            if len(target["bg_seg"]) > expected_bg_len:
                target["bg_seg"] = target["bg_seg"][:expected_bg_len]

        if self.use_obj_mask and path.get("mask_obj_path"):
            obj_env = self._get_lmdb_env(path["mask_obj_path"])
            obj_masks = self.get_first_n_images_by_prefix(obj_env, path["obj_prefix"], num_images=self.sequence_len)
            for sample in obj_masks:
                mask = self.get_obj_mask(sample)
                target["obj_masks"].append(mask)

        return {"inputs": data, "targets": target}

    def get_obj_mask(self, obj_masks):
        """Process object segmentation mask and pad to 64 slots."""
        if hasattr(obj_masks, "shape") and obj_masks.shape[0] == 0:
            obj_masks = torch.zeros([64, 32, 96], dtype=torch.int32)
        else:
            obj_masks = torch.from_numpy(np.stack(obj_masks, 0))

        obj_masks = obj_masks.type(torch.int)
        pad_num = 64 - obj_masks.shape[0]
        if pad_num > 0:
            obj_masks = torch.cat((obj_masks, torch.zeros([pad_num, 32, 96], dtype=torch.int32)), dim=0)
        obj_masks = obj_masks.type(torch.float32)

        return obj_masks

    def __getstate__(self):
        """Clear unpicklable LMDB environments, numpy views, and thread pools for DataLoader multiprocessing."""
        state = self.__dict__.copy()
        state["env_cache"] = {}
        state["_decode_pool"] = None
        state["_ram_cache_buf_np"] = None
        return state

    def __setstate__(self, state):
        """Restore dataset state in worker processes."""
        self.__dict__.update(state)
        self.env_cache = {}
        self._decode_pool = None
        self._ram_cache_buf_np = None
        self._clip_rng = random.Random(self.seed)
