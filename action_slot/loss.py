import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def inter_and_union(pred, mask, num_class=1, start_class=0):
    pred = pred.data.cpu().numpy().squeeze().astype(np.uint8)
    mask = mask.data.cpu().numpy().astype(np.uint8)
    pred = np.asarray(pred, dtype=np.uint8).copy()
    mask = np.asarray(mask, dtype=np.uint8).copy()
    inter = pred * (pred == mask)
    (area_inter, _) = np.histogram(inter, bins=num_class, range=(start_class, num_class))
    (area_pred, _) = np.histogram(pred, bins=num_class, range=(start_class, num_class))
    (area_mask, _) = np.histogram(mask, bins=num_class, range=(start_class, num_class))
    area_union = area_pred + area_mask - area_inter
    return (area_inter, area_union)



class ActionSlotLoss(nn.Module):
    def __init__(
        self,
        num_actor_class,
        attention_res=None,
        bce_pos_weight=10,
        num_slots: int = 32,
        device=None,
        motion_loss_weight: float = 0.5,
        obj_cond_loss_weight: float = 0.5,
        deconf_cf_weight: float = 0.1,
        deconf_orth_weight: float = 0.1,
        deconf_ego_var_weight: float = 0.2,
        use_logit_adjust: bool = False,
        logit_adjust_tau: float = 0.5,
    ):
        super(ActionSlotLoss, self).__init__()
        self.num_actor_class = num_actor_class
        self.num_slots = num_slots
        self.attention_res = attention_res
        self.bce_pos_weight = bce_pos_weight
        self.motion_loss_weight = motion_loss_weight
        self.obj_cond_loss_weight = obj_cond_loss_weight
        self.deconf_cf_weight = deconf_cf_weight
        self.deconf_orth_weight = deconf_orth_weight
        self.deconf_ego_var_weight = deconf_ego_var_weight
        self.use_logit_adjust = bool(use_logit_adjust)
        self.logit_adjust_tau = float(logit_adjust_tau)

        # Online EMA buffers for train class priors (used only when use_logit_adjust=True)
        self.register_buffer("ema_actor_prior", torch.full((num_actor_class,), 0.05))
        self.register_buffer("ema_type_prior", torch.full((2,), 0.5))
        self.register_buffer("ema_card_prior", torch.full((2, 2), 0.5))
        self._ema_momentum = 0.01

        self.bg_mask = True
        self.bg_slot = True
        self.obj_mask = False
        self.action_attn_weight = 1
        self.bg_attn_weight = 0.5

        self.seq_len = 16
        self.mask_every_frame = 4
        self.bg_upsample = 4
        if self.attention_res: self.attention_res = (self.attention_res[0] * self.bg_upsample, self.attention_res[1] * self.bg_upsample)

        self.device = device

        self.ego_ce = nn.CrossEntropyLoss(reduction='mean')
        self.actor_loss_type =  self._parse_actor_loss()
        self.attn_loss_type = self._parse_attn_loss()

    def _parse_actor_loss(self):
        pos_weight = torch.ones([self.num_actor_class])*self.bce_pos_weight
        self.bce = nn.BCEWithLogitsLoss(reduction='mean', pos_weight=pos_weight)
        self.motion_bce = nn.BCEWithLogitsLoss(reduction='mean', pos_weight=torch.ones([20]) * 4.0)
        self.obj_cond_bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.cf_bce = nn.BCEWithLogitsLoss(reduction='mean')

        weight_matrix = torch.tensor([
            [6.76, 6.34, 1.0],  [8.04, 6.30, 1.0],  [6.43, 16.30, 1.0], [6.52, 5.44, 1.0],
            [7.71, 6.34, 1.0],  [7.19, 5.53, 1.0],  [6.65, 7.18, 1.0],  [6.67, 21.65, 1.0],
            [9.00, 7.12, 1.0],  [7.56, 5.82, 1.0],  [6.29, 5.83, 1.0],  [6.66, 6.71, 1.0],

            [5.72, 13.46, 1.0], [7.31, 6.79, 1.0],  [6.42, 6.64, 1.0],  [8.49, 5.11, 1.0],
            [10.88, 7.17, 1.0], [10.70, 5.64, 1.0], [7.31, 7.00, 1.0],  [8.72, 5.56, 1.0],
            [11.18, 5.01, 1.0], [10.34, 7.10, 1.0], [6.78, 5.00, 1.0],  [10.24, 5.42, 1.0],
            
            [6.13, 5.88, 1.0],  [6.54, 5.15, 1.0],  [5.64, 6.53, 1.0],  [7.05, 7.35, 1.0],
            [8.69, 5.95, 1.0],  [6.82, 6.07, 1.0],  [6.43, 5.52, 1.0],  [6.68, 6.29, 1.0]
        ], device=self.device)

        self.register_buffer('weight_matrix', weight_matrix)  # Tự động chuyển device theo model
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        return 0

    def _parse_attn_loss(self):
        flag = 0
        if not self.bg_mask and self.action_attn_weight>0:
            flag = 2
        elif self.obj_mask:
            flag = 1
        elif self.bg_slot and self.bg_mask and self.action_attn_weight>0. and self.bg_attn_weight>0.:
            flag = 3
        elif self.bg_slot and self.bg_mask and self.bg_attn_weight>0. and not self.action_attn_weight > 0.:
            flag = 4
        if flag >0:
            self.obj_bce = nn.BCELoss()
        return flag
    
    def ego_loss(self,pred, label):
        if pred is None:
            return None
        return self.ego_ce(pred, label)

    def actor_loss(self, pred, label):
        if self.actor_loss_type == 1:
            bs, num_queries = pred.shape[:2]
            out_prob = pred.clone().detach().flatten(0, 1).softmax(-1)
            actor_gt_np = label.clone().detach()
            tgt_ids = torch.cat([v for v in actor_gt_np.detach()])
            C = -out_prob[:, tgt_ids].clone().detach()
            C = C.view(bs, num_queries, -1).cpu()
            sizes = [len(v) for v in actor_gt_np]
            indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
            indx = [(torch.as_tensor(i, dtype=torch.int64).detach(), torch.as_tensor(j, dtype=torch.int64).detach()) for i, j in indices]
            batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indx)]).detach()
            src_idx = torch.cat([src for (src, _) in indx]).detach()
            idx = (batch_idx, src_idx)
            target_classes_o = torch.cat([t[J] for t, (_, J) in zip(label, indx)]).to(pred.device)
            target_classes = torch.full(pred.shape[:2], self.num_actor_class,
                                dtype=torch.int64, device=out_prob.device)

            target_classes[idx] = target_classes_o
            actor_loss = self.bce(pred.transpose(1, 2), target_classes)
        else:
            actor_loss = self.bce(pred, label)
        return actor_loss

    def attn_loss(self, attn, label, validate):
        attn_loss = None
        bg_attn_loss = None
        action_attn = None
        bg_attn = None

        # prepare background mask
        if self.bg_attn_weight>0:
            bg_seg = []
            bg_seg: Tensor = label['bg_seg']
            b, l, _, h, w = bg_seg.shape
            bg_seg = torch.reshape(bg_seg, (b, l, h, w))
            
        # object mask supervision for action slot
        if self.attn_loss_type == 1:
            obj_mask_list = []
            obj_mask = label['obj_masks']
            for i in range(self.seq_len//self.mask_every_frame):
                obj_mask_list.append(obj_mask[i].to(attn.device, dtype=torch.float32))
            obj_mask_list = torch.stack(obj_mask_list, 0)
            obj_mask_list = torch.permute(obj_mask_list, (1, 0, 2, 3, 4)) #[batch, len, n, h, w]
            b, l, n, h, w = obj_mask_list.shape

            attn_loss = 0.0
            # 8, 16, 64, 8, 24
            b, l, n, h, w = attn.shape
            attn = torch.reshape(attn, (-1, 1 ,8, 24))
            attn = F.interpolate(attn, size=(32, 96))
            attn = torch.reshape(attn, (b, l , n, 32, 96))

            # sup_idx = [1,3,5,7,9,11,13,15]
            # attn = attn[:,sup_idx,:,:,:].reshape((b,8,n,32,96))
            attn = attn[:, ::self.mask_every_frame, :, :, :].reshape(b, -1, n, 32, 96)

            b, seq, n_obj, h, w = obj_mask_list.shape
            mask_detach = attn.detach().flatten(3,4)
            mask_detach = mask_detach.cpu().numpy()
            mask_gt_np = obj_mask_list.flatten(3,4)
            mask_gt_np = mask_gt_np.detach().cpu().numpy()
            scores = np.zeros((b, 4, n, n_obj))
            for i in range(b):
                for j in range(4):
                    cross_entropy_cur = np.matmul(np.log( mask_detach[i,j]), mask_gt_np[i,j].T) + np.matmul(np.log(1 - mask_detach[i,j]), (1 - mask_gt_np[i,j]).T)
                    scores[i,j] += cross_entropy_cur
            for i in range(b):
                for j in range(4):
                    matches = linear_sum_assignment(-scores[i,j])
                    id_slot, id_gt = matches 
                    attn_loss += self.obj_bce(attn[i,j,id_slot,:,:], obj_mask_list[i,j,id_gt,:,:])

        elif self.attn_loss_type == 2:
            b, l, n, h, w = attn.shape
            if self.bg_upsample != 1:
                attn = attn.reshape(-1, 1, h, w)
                attn = F.interpolate(attn, size=self.attention_res, mode='bilinear')
                _, _, h, w = attn.shape
                attn = attn.reshape(b, l, n, h, w)
            action_attn = attn[:, :, :self.num_actor_class, :, :]

            class_idx = label['actor'] == 0.0
            class_idx = class_idx.view(b, self.num_actor_class, 1, 1, 1).repeat(1, 1, l, h, w)
            class_idx = torch.permute(class_idx, (0, 2, 1, 3, 4))

            attn_gt = torch.zeros([b, l, self.num_actor_class, h, w], dtype=torch.float32, device=action_attn.device)
            attn_loss = self.obj_bce(action_attn[class_idx], attn_gt[class_idx])

        # Action-slot, background mask + negative mask
        elif self.attn_loss_type == 3:
            b, l, n, h, w = attn.shape


            if self.bg_upsample != 1:
                attn = attn.reshape(-1, 1, h, w)
                attn = F.interpolate(attn, size=self.attention_res, mode='bilinear')
                _, _, h, w = attn.shape
                attn = attn.reshape(b, l, n, h, w)

            action_attn = attn[:, :, :self.num_slots, :, :]
            bg_attn = attn[:, ::self.mask_every_frame, -1, :, :].reshape(b, -1, h, w)

            mask_64 = (label['actor'] == 0.0)  # shape: (B, 64), dtype: torch.bool
            B = mask_64.shape[0]

            if self.num_slots == 32 and self.num_actor_class == 64:
                p1 = mask_64[:, 0:24].reshape(B, 2, 12).transpose(1, 2)
                p2 = mask_64[:, 24:48].reshape(B, 2, 12).transpose(1, 2)
                p3 = mask_64[:, 48:64].reshape(B, 2, 8).transpose(1, 2)
                fg_mask = torch.cat([p1, p2, p3], dim=1)  # shape: (B, 32, 2)
                class_idx = fg_mask.all(dim=-1)          # shape: (B, 32), dtype: torch.bool
            elif self.num_slots == 20 and self.num_actor_class == 64:
                veh_neg = mask_64[:, 0:48].reshape(B, 4, 12).all(dim=1)  # (B, 12)
                ped_neg = mask_64[:, 48:64].reshape(B, 2, 8).all(dim=1)   # (B, 8)
                class_idx = torch.cat([veh_neg, ped_neg], dim=1)          # (B, 20)
            else:
                class_idx = mask_64[:, :self.num_slots]  # shape: (B, num_slots), dtype: torch.bool

            class_idx = class_idx.view(b, self.num_slots, 1, 1, 1).repeat(1, 1, l, h, w)
            class_idx = torch.permute(class_idx, (0, 2, 1, 3, 4))

            attn_gt = torch.zeros([b, l, self.num_slots, h, w], dtype=torch.float32, device=action_attn.device)
            action_attn_clamped = action_attn.clamp(0.0, 1.0)
            bg_attn_clamped = bg_attn.clamp(0.0, 1.0)

            if class_idx.any():
                attn_loss = self.obj_bce(action_attn_clamped[class_idx], attn_gt[class_idx])
            else:
                attn_loss = action_attn_clamped.sum() * 0.0
            bg_attn_loss = self.obj_bce(bg_attn_clamped, bg_seg)
        # background mask only
        elif self.attn_loss_type == 4:
            b, l, n, h, w = attn.shape

            if self.bg_upsample != 1:
                attn = attn.reshape(-1, 1, h, w)
                attn = F.interpolate(attn, size=self.attention_res, mode='bilinear')
                _, _, h, w = attn.shape
                attn = attn.reshape(b, l, n, h, w)

            bg_attn = attn[:, ::self.mask_every_frame, -1, :, :].reshape(b, l//self.mask_every_frame, h, w)
            bg_attn_loss = self.obj_bce(bg_attn, bg_seg)
            loss = {'bg_attn_loss': 0.5 * bg_attn_loss}
            return loss

        loss = {'attn_loss':attn_loss,'bg_attn_loss': 0.5 * bg_attn_loss}

        if validate:
            loss['action_inter'] = None
            loss['action_union'] = None
            loss['bg_inter'] = None
            loss['bg_union'] = None

            if action_attn is not None:
                action_attn_pred = action_attn[class_idx] > 0.5
                inter, union = inter_and_union(action_attn_pred.reshape(-1, h, w), attn_gt[class_idx].reshape(-1, h, w), 1, 0)
                loss['action_inter'] = inter
                loss['action_union'] = union
            if bg_attn is not None:
                bg_attn_pred = bg_attn > 0.5
                inter, union = inter_and_union(bg_attn_pred, bg_seg, 1, 1)
                loss['bg_inter'] = inter
                loss['bg_union'] = union

        return loss

    def actor_loss_reduce(self, pred, label):
        # logits: (B, 32, 3), targets: (B, 32)
        raw_loss = self.criterion(pred.reshape(-1, 3), label.reshape(-1)).view(-1, 32)  # shape: (B, 32)

        # Tra cứu trọng số tương ứng cho từng slot (0..31) và từng target (0, 1, 2)
        slot_indices = torch.arange(32, device=pred.device).unsqueeze(0)  # shape: (1, 32)
        sample_weights = self.weight_matrix[slot_indices, label]          # shape: (B, 32)

        # Nhân trọng số và chuẩn hóa (nên chia cho tổng trọng số để learning rate không bị biến động mạnh)
        loss = (raw_loss * sample_weights).sum() / sample_weights.sum()
        return loss

    def _factorized_losses(self, aux: dict, actor: Tensor, ego: Tensor, validate: bool = False) -> dict:
        """Compute direct motion, conditional object, and context-deconfounding losses."""
        B = actor.shape[0]
        y_veh = actor[:, 0:48].reshape(B, 4, 12).transpose(1, 2).float()  # (B, 12, 4)
        y_ped = actor[:, 48:64].reshape(B, 2, 8).transpose(1, 2).float()   # (B, 8, 2)

        y_mot_veh = (y_veh.max(dim=-1).values > 0.5).float()  # (B, 12)
        y_mot_ped = (y_ped.max(dim=-1).values > 0.5).float()  # (B, 8)
        y_motion = torch.cat([y_mot_veh, y_mot_ped], dim=1)   # (B, 20)

        loss_motion = self.motion_bce(aux["motion_logits"], y_motion)

        veh_active = y_mot_veh > 0.5
        ped_active = y_mot_ped > 0.5
        obj_terms = []
        if veh_active.any():
            obj_terms.append(self.obj_cond_bce(aux["veh_obj_logits"][veh_active], y_veh[veh_active]))
        if ped_active.any():
            obj_terms.append(self.obj_cond_bce(aux["ped_obj_logits"][ped_active], y_ped[ped_active]))
        if obj_terms:
            loss_obj_cond = sum(obj_terms) / len(obj_terms)
        else:
            loss_obj_cond = aux["veh_obj_logits"].sum() * 0.0 + aux["ped_obj_logits"].sum() * 0.0

        loss_deconf_cf = self.cf_bce(aux["bg_cf_logits"], torch.zeros_like(aux["bg_cf_logits"]))
        loss_deconf_orth = (
            F.cosine_similarity(
                aux["motion_slots_deconf"],
                aux["s_bg_detached"].unsqueeze(1),
                dim=-1,
            )
            .pow(2)
            .mean()
        )

        p_mot = torch.sigmoid(aux["motion_logits"])
        neg_mot = y_motion < 0.5
        loss_deconf_ego_var = p_mot.sum() * 0.0
        if B >= 2:
            diff_ego = ego.unsqueeze(1) != ego.unsqueeze(0)
            upper = torch.triu(
                torch.ones((B, B), dtype=torch.bool, device=p_mot.device), diagonal=1
            )
            valid = (diff_ego & upper).unsqueeze(-1) & (neg_mot.unsqueeze(1) & neg_mot.unsqueeze(0))
            if valid.any():
                sq_diff = (p_mot.unsqueeze(1) - p_mot.unsqueeze(0)).pow(2)
                loss_deconf_ego_var = sq_diff[valid].mean()

        losses = {
            "loss_motion": self.motion_loss_weight * loss_motion,
            "loss_obj_cond": self.obj_cond_loss_weight * loss_obj_cond,
            "loss_deconf_cf": self.deconf_cf_weight * loss_deconf_cf,
            "loss_deconf_orth": self.deconf_orth_weight * loss_deconf_orth,
            "loss_deconf_ego_var": self.deconf_ego_var_weight * loss_deconf_ego_var,
        }

        if "veh_type_logits" in aux and "card_logits" in aux:
            # Direct supervision for 3-factor Object Head: Type (car/bike) & Shared Cardinality ([single, group+])
            if veh_active.any():
                y_type = torch.stack(
                    [y_veh[:, :, 0:2].amax(dim=-1), y_veh[:, :, 2:4].amax(dim=-1)], dim=-1
                )
                type_logits_act = aux["veh_type_logits"][veh_active]
                if self.use_logit_adjust and self.training and not validate:
                    with torch.no_grad():
                        batch_p = y_type[veh_active].mean(dim=0).clamp(1e-3, 1.0 - 1e-3)
                        self.ema_type_prior.mul_(1.0 - self._ema_momentum).add_(batch_p, alpha=self._ema_momentum)
                        p_t = self.ema_type_prior.clamp(1e-3, 1.0 - 1e-3)
                        type_bias = self.logit_adjust_tau * torch.log(p_t / (1.0 - p_t))
                    type_logits_act = type_logits_act + type_bias.unsqueeze(0)
                loss_obj_type = self.obj_cond_bce(type_logits_act, y_type[veh_active])
            else:
                loss_obj_type = aux["veh_type_logits"].sum() * 0.0

            all_active = y_motion > 0.5
            if all_active.any():
                y_single_veh = torch.maximum(y_veh[:, :, 0], y_veh[:, :, 2])  # c or b
                y_group_veh = torch.maximum(y_veh[:, :, 1], y_veh[:, :, 3])   # c+ or b+
                y_card_veh = torch.stack([y_single_veh, y_group_veh], dim=-1)  # (B, 12, 2)
                y_card = torch.cat([y_card_veh, y_ped], dim=1)                 # (B, 20, 2) [single, group+]
                card_logits_in = aux["card_logits"]
                if self.use_logit_adjust and self.training and not validate:
                    with torch.no_grad():
                        if veh_active.any():
                            bp_v = y_card_veh[veh_active].mean(dim=0).clamp(1e-3, 1.0 - 1e-3)
                            self.ema_card_prior[0].mul_(1.0 - self._ema_momentum).add_(bp_v, alpha=self._ema_momentum)
                        if ped_active.any():
                            bp_p = y_ped[ped_active].mean(dim=0).clamp(1e-3, 1.0 - 1e-3)
                            self.ema_card_prior[1].mul_(1.0 - self._ema_momentum).add_(bp_p, alpha=self._ema_momentum)
                        p_c = self.ema_card_prior.clamp(1e-3, 1.0 - 1e-3)
                        log_p_c = self.logit_adjust_tau * torch.log(p_c / (1.0 - p_c))  # (2, 2)
                        card_bias = torch.cat([
                            log_p_c[0].view(1, 1, 2).expand(1, 12, 2),
                            log_p_c[1].view(1, 1, 2).expand(1, 8, 2),
                        ], dim=1)  # (1, 20, 2)
                    card_logits_in = card_logits_in + card_bias
                loss_obj_card = self.obj_cond_bce(card_logits_in[all_active], y_card[all_active])
            else:
                loss_obj_card = aux["card_logits"].sum() * 0.0

            losses["loss_obj_type"] = 0.3 * self.obj_cond_loss_weight * loss_obj_type
            losses["loss_obj_card"] = 0.5 * self.obj_cond_loss_weight * loss_obj_card

        return losses

    def forward(self, pred, label, validate=False):
        pred_actor = pred['actor']
        amp_dev = pred_actor.device.type if pred_actor.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            ego_logits = pred['ego'].float() if pred.get('ego') is not None else None
            ego_loss = self.ego_loss(ego_logits, label['ego'])

            pred_actor = pred_actor.float()
            actor = label['actor']  # shape: (B, 64)
            if pred_actor.ndim == 3:
                # ReduceAllocatedHead: (B, 32, 3)
                B = actor.shape[0]
                part1 = actor[:, 0:24].reshape(B, 2, 12).transpose(1, 2)
                part2 = actor[:, 24:48].reshape(B, 2, 12).transpose(1, 2)
                part3 = actor[:, 48:64].reshape(B, 2, 8).transpose(1, 2)
                fg = torch.cat([part1, part2, part3], dim=1)  # shape: (B, 32, 2)
                targets = torch.where(
                    fg.sum(dim=-1) == 0,
                    2,
                    fg.argmax(dim=-1)
                ).long()  # shape: (B, 32), dtype: torch.long
                actor_loss = self.actor_loss_reduce(pred_actor, targets)
            else:
                # Allocated_Head / FactorizedMotionObjectHead: (B, 64)
                actor_logits_for_loss = pred_actor
                if self.use_logit_adjust and self.training and not validate:
                    with torch.no_grad():
                        batch_ap = actor.float().mean(dim=0).clamp(1e-3, 1.0 - 1e-3)
                        self.ema_actor_prior.mul_(1.0 - self._ema_momentum).add_(batch_ap, alpha=self._ema_momentum)
                        p_a = self.ema_actor_prior.clamp(1e-3, 1.0 - 1e-3)
                        log_odds_a = torch.log(p_a / (1.0 - p_a))
                        centered_adj = self.logit_adjust_tau * (log_odds_a - log_odds_a.mean())
                    actor_logits_for_loss = pred_actor + centered_adj.unsqueeze(0)
                actor_loss = self.actor_loss(actor_logits_for_loss, actor.float())

            attention_loss = self.attn_loss(pred['attn'].float(), label, validate)

            loss = {"loss_actor": actor_loss}
            if ego_loss is not None:
                loss["loss_ego"] = 0.5 * ego_loss
            loss |= attention_loss

            factorized_aux = pred.get("factorized_aux")
            if factorized_aux is not None:
                aux_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in factorized_aux.items()}
                loss |= self._factorized_losses(aux_fp32, actor, label['ego'], validate=validate)

            return loss
