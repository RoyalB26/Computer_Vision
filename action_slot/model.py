"""COCO / Hand Digit Object Detection Model predicting bounding boxes and class labels with FPN."""
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops
from torch import Tensor
from model_parts.backbones import X3DBackbone
from model_parts.factorized_head import FactorizedMotionObjectHead
from model_parts.heads import Allocated_Head, ReduceAllocatedHead
from model_parts.slot_attention import SlotAttention
from model_parts.x3d_baseline import X3D_Baseline
from model_parts.yolo_injector import SparseYOLOValueInjector
from model_parts.Mamba.model import Mamba, MambaConfig
from loss import ActionSlotLoss
from typing import Dict, List, Optional, Union

from BaseModel.core import MODELS
from BaseModel.model import BaseModel


def build_2d_sincos_position_embedding(H: int, W: int, embed_dim: int, device=None, dtype=torch.float32) -> Tensor:
    """
    Tạo 2D Sin-Cos Positional Encoding hoàn toàn bằng PyTorch trên device thích hợp.
    Output shape: [1, embed_dim, H, W]
    """
    assert embed_dim % 4 == 0, f"embed_dim ({embed_dim}) phải chia hết cho 4."
    dim_per_axis = embed_dim // 2
    # Tọa độ lưới
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing='ij'
    )
    grid_x = grid_x.reshape(-1)  # [H * W]
    grid_y = grid_y.reshape(-1)  # [H * W]

    def get_1d_sincos(grid: Tensor, dim: int) -> Tensor:
        omega = torch.arange(dim // 2, device=device, dtype=dtype)
        omega /= (dim / 2.0)
        omega = 1.0 / (10000.0 ** omega)  # [dim // 2]
        out = torch.einsum('n, d -> nd', grid, omega)  # [H * W, dim // 2]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=-1)  # [H * W, dim]

    emb_x = get_1d_sincos(grid_x, dim_per_axis)  # [H * W, dim_per_axis]
    emb_y = get_1d_sincos(grid_y, dim_per_axis)  # [H * W, dim_per_axis]
    pos_emb = torch.cat([emb_x, emb_y], dim=-1)  # [H * W, embed_dim]
    # Đổi về format chuẩn ảnh: [1, embed_dim, H, W]
    pos_emb = pos_emb.view(H, W, embed_dim).permute(2, 0, 1).unsqueeze(0)
    return pos_emb

@MODELS.register_module(name="ActionSlotModel")
class ActionSlotModel(BaseModel):
    """Spatiotemporal Action-Slot model.

    Modularly connects:
        1. Backbone (X3D, VideoSwin, etc.)
        2. Spatiotemporal Projection & Ego Branch
        3. Slot Attention (Iterative Object/Action feature clustering)
        4. Multi-task Classification Head (Linear, Allocated, Deformable)
    """

    def __init__(
        self,
        num_ego_class: int = 4,
        num_actor_class: int = 64,
        num_slots: int = 64,
        slot_dim: int = 256,
        ego_c: int = 128,
        bg_slot: bool = False,
        resolution3d: tuple = (16, 8, 24),
        dropout: float = 0.5,
        **kwargs
    ):
        super().__init__()
        self.num_ego_class = num_ego_class
        self.num_actor_class = num_actor_class
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.ego_c = ego_c

        finetune_last_n_stages = kwargs.get('finetune_last_n_stages', 2)
        freeze_stages = kwargs.get('freeze_stages', None)
        freeze_all = kwargs.get('freeze_all', False)
        unfreeze_all = kwargs.get('unfreeze_all', False)
        freeze_bn = kwargs.get('freeze_bn', True)
        pretrained_backbone = kwargs.get('pretrained_backbone', True)
        pretrained_backbone_path = kwargs.get('pretrained_backbone_path', None)

        self.backbone = X3DBackbone(
            pretrained=pretrained_backbone,
            pretrained_path=pretrained_backbone_path,
            finetune_last_n_stages=finetune_last_n_stages,
            freeze_stages=freeze_stages,
            freeze_all=freeze_all,
            unfreeze_all=unfreeze_all,
            freeze_bn=freeze_bn,
        )
        in_c = self.backbone.out_channels

        # 2. Ego Feature Branch
        if self.num_ego_class > 0:
            self.conv3d_ego = nn.Sequential(
                nn.ReLU(),
                nn.BatchNorm3d(in_c),
                nn.Conv3d(in_c, self.ego_c, (1, 1, 1), stride=1),
            )
            self.pool_ego = nn.AdaptiveAvgPool3d(output_size=1)
        else:
            self.conv3d_ego = None
            self.pool_ego = None

        # 3. Spatiotemporal Feature Projection
        self.conv3d = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm3d(in_c),
            nn.Conv3d(in_c, self.slot_dim, (1, 1, 1), stride=1),
            nn.ReLU(),
        )

        self.use_factorized_motion = bool(kwargs.get('use_factorized_motion', False))
        self._last_factorized_ctx: Optional[Dict[str, Tensor]] = None
        if self.use_factorized_motion:
            self.num_slots = 20
            bg_slot = True

        # 3b. Position-free appearance projection for attention-conditioned object classification
        if self.use_factorized_motion:
            self.conv3d_obj = nn.Sequential(
                nn.ReLU(),
                nn.BatchNorm3d(in_c),
                nn.Conv3d(in_c, self.slot_dim, (1, 1, 1), stride=1),
                nn.ReLU(),
            )
        else:
            self.conv3d_obj = None

        # 4. Slot Attention
        actual_slots = self.num_slots + 1 if bg_slot else self.num_slots
        allocated_flag = False if self.use_factorized_motion else kwargs.get('allocated_slot', True)
        self.slot_attention = SlotAttention(
            num_slots=actual_slots,
            dim=self.slot_dim,
            eps=1e-8,
            input_dim=self.slot_dim,
            resolution=list(resolution3d),
            num_actor_class=num_actor_class,
            allocated_slot=allocated_flag,
            slot_dropout=kwargs.get('slot_dropout', 0.0),
        )

        # 5. Modular Classification Head
        if self.use_factorized_motion:
            self.head = FactorizedMotionObjectHead(
                slot_dim=slot_dim,
                num_ego_classes=num_ego_class,
                ego_channel=ego_c,
                num_veh_motions=12,
                num_ped_motions=8,
                geom_dim=int(kwargs.get('geom_dim', 32)),
                dropout=float(kwargs.get('factorized_dropout', 0.3)),
                shared_motion_head=bool(kwargs.get('shared_motion_head', False)),
                use_world_tube_geom=bool(kwargs.get('use_world_tube_geom', False)),
                factorized_obj_head=bool(kwargs.get('factorized_obj_head', False)),
            )
        else:
            self.head = Allocated_Head(
                in_channel=slot_dim,
                num_ego_classes=num_ego_class,
                num_actor_classes=num_actor_class,
                ego_channel=ego_c,
                num_slots=self.num_slots,
            )

        self.drop = nn.Dropout(p=dropout)

        self.loss_fn = ActionSlotLoss(
            num_actor_class=num_actor_class,
            attention_res=(resolution3d[1], resolution3d[2]),
            bce_pos_weight=10,
            num_slots=self.num_slots,
            motion_loss_weight=float(kwargs.get('motion_loss_weight', 0.5)),
            obj_cond_loss_weight=float(kwargs.get('obj_cond_loss_weight', 0.5)),
            deconf_cf_weight=float(kwargs.get('deconf_cf_weight', 0.1)),
            deconf_orth_weight=float(kwargs.get('deconf_orth_weight', 0.1)),
            deconf_ego_var_weight=float(kwargs.get('deconf_ego_var_weight', 0.2)),
            use_logit_adjust=bool(kwargs.get('use_logit_adjust', False)),
            logit_adjust_tau=float(kwargs.get('logit_adjust_tau', 0.5)),
        )

        self.use_yolo_v_inject = bool(kwargs.get('use_yolo_v_inject', False))
        self.use_gpu_augment = bool(kwargs.get('use_gpu_augment', False))
        self.use_bg_augment = bool(kwargs.get('use_bg_augment', False))
        self.bg_aug_prob = float(kwargs.get('bg_aug_prob', 0.4))
        if self.use_yolo_v_inject:
            self.yolo_injector = SparseYOLOValueInjector(
                slot_dim=self.slot_dim,
                weights_path=kwargs.get('yolo_weights', 'yolo11n.pt'),
                keyframe_stride=int(kwargs.get('yolo_keyframe_stride', 4)),
                proj_dim=int(kwargs.get('yolo_proj_dim', 128)),
                use_fp16=bool(kwargs.get('yolo_fp16', True)),
            )
        else:
            self.yolo_injector = None

        # mambaCfg = MambaConfig(d_model= self.slot_dim, n_layer= 1, d_state= 8, num_slot= 192)
        # self.mamba = Mamba(mambaCfg)
        # self.mamba_grad_scale = float(kwargs.get("mamba_grad_scale", 10.0))
        # self.backbone_grad_scale = float(kwargs.get("backbone_grad_scale", 1.0))

    def init_weights(self) -> None:
        """Initialize trainable non-pretrained modules without overwriting pretrained X3D or YOLO weights."""
        skip_modules = set()
        if hasattr(self, "backbone") and self.backbone is not None:
            skip_modules.update(self.backbone.modules())
        if getattr(self, "yolo_injector", None) is not None:
            skip_modules.update(self.yolo_injector.yolo_backbone.modules())
            skip_modules.update(self.yolo_injector.yolo_neck.modules())

        for m in self.modules():
            if m in skip_modules:
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


    @torch.no_grad()
    def _augment_on_gpu(self, videos_01: Tensor, bg_seg: Optional[Tensor] = None) -> Tensor:
        """Apply temporally consistent, geometry-preserving augmentation on GPU for (B, T, C, H, W) in [0, 1]."""
        bsz, seq_t, ch, h, w = videos_01.shape
        dev = videos_01.device
        dtype = videos_01.dtype
        x = videos_01.clone()

        do_cj = torch.rand(bsz, 1, 1, 1, 1, device=dev) < 0.8
        b_scale = torch.where(
            do_cj,
            torch.empty(bsz, 1, 1, 1, 1, device=dev, dtype=dtype).uniform_(0.7, 1.3),
            torch.ones(bsz, 1, 1, 1, 1, device=dev, dtype=dtype),
        )
        x.mul_(b_scale)

        c_scale = torch.where(
            do_cj,
            torch.empty(bsz, 1, 1, 1, 1, device=dev, dtype=dtype).uniform_(0.7, 1.3),
            torch.ones(bsz, 1, 1, 1, 1, device=dev, dtype=dtype),
        )
        mean = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean) * c_scale + mean

        if ch == 3:
            s_scale = torch.where(
                do_cj,
                torch.empty(bsz, 1, 1, 1, 1, device=dev, dtype=dtype).uniform_(0.7, 1.3),
                torch.ones(bsz, 1, 1, 1, 1, device=dev, dtype=dtype),
            )
            gray = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
            x = (x - gray) * s_scale + gray

            do_gray = torch.rand(bsz, 1, 1, 1, 1, device=dev) < 0.1
            if do_gray.any():
                gray2 = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
                x = torch.where(do_gray, gray2.expand_as(x), x)

        x.clamp_(0.0, 1.0)

        # Causal Pixel-level BG Intervention: perturb only BG pixels (bg_seg == 1) while keeping FG 100% intact
        if self.use_bg_augment and bg_seg is not None and self.bg_aug_prob > 0.0:
            do_bg = (torch.rand(bsz, 1, 1, 1, 1, device=dev) < self.bg_aug_prob).to(dtype)
            if do_bg.any():
                if bg_seg.ndim == 5:
                    # (B, T_seg, 1, H_seg, W_seg) -> (B, 1, T_seg, H_seg, W_seg)
                    mask = bg_seg.to(device=dev, dtype=dtype).permute(0, 2, 1, 3, 4)
                elif bg_seg.ndim == 4:
                    mask = bg_seg.to(device=dev, dtype=dtype).unsqueeze(1)
                else:
                    mask = None
                if mask is not None:
                    mask_bg = F.interpolate(mask, size=(seq_t, h, w), mode="nearest").permute(0, 2, 1, 3, 4)
                    # Temporally consistent per-channel color/brightness shift on BG
                    bg_rgb_scale = torch.empty(bsz, 1, ch, 1, 1, device=dev, dtype=dtype).uniform_(0.35, 1.35)
                    bg_bias = torch.empty(bsz, 1, ch, 1, 1, device=dev, dtype=dtype).uniform_(-0.12, 0.12)
                    x_bg = (x * bg_rgb_scale + bg_bias).clamp_(0.0, 1.0)
                    # Optional BG spatial blur (50% of BG-perturbed clips) to suppress Town texture shortcuts
                    do_blur = (torch.rand(bsz, 1, 1, 1, 1, device=dev) < 0.5).to(dtype)
                    if do_blur.any():
                        x_blur = F.avg_pool2d(
                            x_bg.reshape(bsz * seq_t, ch, h, w), kernel_size=7, stride=1, padding=3
                        ).reshape(bsz, seq_t, ch, h, w)
                        x_bg = x_bg * (1.0 - do_blur) + x_blur * do_blur
                    apply_bg = mask_bg * do_bg
                    x = x * (1.0 - apply_bg) + x_bg * apply_bg
                    x.clamp_(0.0, 1.0)

        area = h * w
        for b in range(bsz):
            if torch.rand((), device=dev).item() < 0.25:
                target_area = (0.02 + 0.06 * torch.rand((), device=dev).item()) * area
                aspect = 0.5 + 1.5 * torch.rand((), device=dev).item()
                eh = min(h, max(1, int(round(math.sqrt(target_area * aspect)))))
                ew = min(w, max(1, int(round(math.sqrt(target_area / aspect)))))
                top = int(torch.randint(0, max(1, h - eh + 1), (1,), device=dev).item())
                left = int(torch.randint(0, max(1, w - ew + 1), (1,), device=dev).item())
                x[b, :, :, top:top + eh, left:left + ew] = 0.45

        return x

    def extract_features(
        self,
        videos: Union[List[torch.Tensor], torch.Tensor],
        bg_seg: Optional[Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(videos, list):
            videos = torch.stack(videos, dim=0)
        need_01 = (self.yolo_injector is not None) or (self.training and self.use_gpu_augment)
        videos_01 = None
        if need_01:
            if videos.dtype == torch.uint8:
                videos_01 = videos.float().div_(255.0)
            else:
                videos_01 = (videos.float() * 0.225 + 0.45).clamp_(0.0, 1.0)
            if self.training and self.use_gpu_augment:
                videos_01 = self._augment_on_gpu(videos_01, bg_seg=bg_seg)
            videos = (videos_01 - 0.45) / 0.225
        elif videos.dtype == torch.uint8:
            # Chuyển uint8 [0, 255] -> float32 chuẩn hóa (mean=0.45, std=0.225) trên GPU để giảm 4x băng thông CPU->GPU
            videos = videos.float().mul_(1.0 / (255.0 * 0.225)).add_(-0.45 / 0.225)
        videos = videos.permute(0, 2, 1, 3, 4)
        seq_len = videos.shape[2]
        batch_size = videos.shape[0]

        # 1. Backbone feature extraction: (B, C, T_feat, H_feat, W_feat)
        feats = self.backbone(videos)


        # 2. Ego feature branch
        ego_x = None
        if self.conv3d_ego is not None:
            ego_feat = self.conv3d_ego(feats)
            ego_feat = self.pool_ego(ego_feat)
            ego_x = torch.reshape(ego_feat, (batch_size, self.ego_c))

        new_seq_len = feats.shape[2]
        new_h, new_w = feats.shape[3], feats.shape[4]

        # 3. Project to slot dimension: (B, T_feat, H_feat, W_feat, slot_dim)
        x = self.conv3d(feats)
        x = x.permute(0, 2, 3, 4, 1).contiguous()

        yolo_v_extra = (
            self.yolo_injector(videos_01, (new_seq_len, new_h, new_w))
            if self.yolo_injector is not None
            else None
        )

        # 4. Slot Attention & Factorized Pooling in FP32 (prevents FP16 underflow on eps=1e-8)
        x_app = self.conv3d_obj(feats).permute(0, 2, 3, 4, 1).contiguous() if self.use_factorized_motion else None
        amp_dev = x.device.type if x.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            x_fp32 = x.float()
            yolo_v_fp32 = yolo_v_extra.float() if yolo_v_extra is not None else None
            slots, attn_masks = self.slot_attention(x_fp32, v_extra=yolo_v_fp32)

            if self.use_factorized_motion:
                motion_slots = slots[:, :self.num_slots]
                s_bg = slots[:, self.num_slots]
                x_app_flat = x_app.float().reshape(batch_size, new_seq_len * new_h * new_w, self.slot_dim)
                attn_mot_raw = attn_masks[:, :self.num_slots, :]
                attn_mot_norm = attn_mot_raw / (attn_mot_raw.sum(dim=-1, keepdim=True) + 1e-8)
                obj_feats = torch.einsum("bmn,bnd->bmd", attn_mot_norm, x_app_flat)
                attn_mot_vol = attn_mot_raw.reshape(batch_size, self.num_slots, new_seq_len, new_h, new_w)
                self._last_factorized_ctx = {
                    "s_bg": s_bg,
                    "obj_feats": obj_feats,
                    "attn_mot_vol": attn_mot_vol,
                }
            else:
                self._last_factorized_ctx = None

        if ego_x is not None:
            ego_x = ego_x.float()

        # 5. Attention map upsampling back to input frame count
        b, n, _ = attn_masks.shape
        attn_masks = attn_masks.view(b * n, 1, new_seq_len, new_h, new_w)
        if seq_len > new_seq_len:
            attn_masks = F.interpolate(attn_masks, size=(seq_len, new_h, new_w), mode='trilinear')
        attn_masks = torch.reshape(attn_masks, (b, n, seq_len, new_h, new_w))
        attn_masks = attn_masks.permute((0, 2, 1, 3, 4))  # (B, T, num_slots, H, W)

        # 6. Apply Dropout & Head
        if ego_x is not None:
            ego_x = self.drop(ego_x)

        if self.use_factorized_motion:
            motion_slots = self.drop(motion_slots)
            return motion_slots, ego_x, attn_masks

        slots = self.drop(slots)
        slots = slots[:, :self.num_actor_class]

        return slots, ego_x, attn_masks



    def _process_output(
        self,
        pred: Tensor
    ) -> Tensor:
  
        """
        pred: shape (B, 32, 3) - raw logits (or (B, 64) for Allocated_Head)
        return: shape (B, 64) - logits đã hiệu chỉnh theo background, đúng thứ tự gốc
        """
        if pred.ndim == 2:
            return pred
        B = pred.shape[0]
        
        # 1. Hiệu chỉnh logits 2 lớp đầu dựa trên lớp background (index 2)
        fg_logits = pred[:, :, :2] - pred[:, :, 2:3]  # shape: (B, 32, 2)
        
        # 2. Tách thành 3 cụm (12, 12, 8) và đảo ngược transpose + reshape
        p1 = fg_logits[:, 0:12, :].transpose(1, 2).reshape(B, 24)   # khôi phục index 0..23
        p2 = fg_logits[:, 12:24, :].transpose(1, 2).reshape(B, 24)  # khôi phục index 24..47
        p3 = fg_logits[:, 24:32, :].transpose(1, 2).reshape(B, 16)  # khôi phục index 48..63
        
        # 3. Ghép lại thành (B, 64)
        logits_64 = torch.cat([p1, p2, p3], dim=1)
        return logits_64

    def _compute_losses(
        self, 
        pred, 
        label, 
        validate=False
    ) -> Dict[str, torch.Tensor]:

        # print(label)
        
        label = {k: [d[k] for d in label] for k in label[0]} if label else {}
        label['ego'] = torch.stack(label['ego'], dim = 0)
        label['actor'] = torch.stack(label['actor'], dim = 0)
        label['bg_seg'] = torch.stack(label['bg_seg'], dim = 0)

        loss = self.loss_fn(pred, label, validate)

        # Attach predictions and ground truth for metric evaluation (e.g., train actor mAP)
        if isinstance(loss, dict):
            if "actor" in pred:
                pred = self._process_output(pred['actor'])
                loss["pred_actor"] = pred.detach()
            if "actor" in label and isinstance(label["actor"], torch.Tensor):
                loss["target_actor"] = label["actor"].detach()
        
        return loss

    def _post_process(self, pred: Optional[Dict[str, Any]] = None):
        if pred is None:
            return None
        pred['actor'] = self._process_output(pred['actor'])
        return pred

    def _encode_predictions(
        self,
        inputs: torch.Tensor,
        bg_seg: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        """Extract slot representations and run classification head."""
        slots, ego_x, attn_masks = self.extract_features(inputs, bg_seg=bg_seg)
        amp_dev = slots.device.type if slots.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            if self.use_factorized_motion:
                ctx = self._last_factorized_ctx or {}
                pred_ego, pred_actor, factorized_aux = self.head(slots.float(), ego_x=ego_x.float() if ego_x is not None else None, **ctx)
                return {
                    "actor": pred_actor,
                    "ego": pred_ego,
                    "attn": attn_masks,
                    "factorized_aux": factorized_aux,
                }
            pred_ego, pred_actor = self.head(slots.float(), ego_x=ego_x.float() if ego_x is not None else None)
            return {
                "actor": pred_actor,
                "ego": pred_ego,
                "attn": attn_masks,
            }

    def forward_train(
        self,
        inputs: torch.Tensor,
        targets: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Tính toán Detection Loss trong quá trình huấn luyện với FPN và Deformable Sampling Loss."""
        bg_seg = None
        if self.use_gpu_augment and self.use_bg_augment and targets:
            if isinstance(targets, list) and isinstance(targets[0], dict) and "bg_seg" in targets[0]:
                bg_seg = torch.stack([d["bg_seg"] for d in targets], dim=0)
            elif isinstance(targets, dict) and "bg_seg" in targets:
                bg_seg = targets["bg_seg"]
        pred = self._encode_predictions(inputs, bg_seg=bg_seg)
        return self._compute_losses(pred, targets)

    def predict(
        self,
        inputs: torch.Tensor,
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        """Dự đoán bounding box, class label và confidence score khi suy luận / đánh giá."""
        pred = self._encode_predictions(inputs)
        return self._post_process(pred)

    def forward_val(
        self,
        inputs: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Validation forward pass: tính validation losses và trích xuất preds phục vụ tính mAP."""
        pred = self._encode_predictions(inputs)

        output = {}
        if targets is not None:
            loss_dict = self._compute_losses(pred, targets)
            output.update(loss_dict)

        preds = self._post_process(pred)
        output["preds"] = preds
        return output

    def forward(
        self,
        inputs: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        **kwargs,
    ):
        """Standard nn.Module forward dispatching to forward_train or forward_val."""
        if self.training:
            return self.forward_train(inputs, targets=targets, **kwargs)
        else:
            return self.forward_val(inputs, targets=targets, **kwargs)
