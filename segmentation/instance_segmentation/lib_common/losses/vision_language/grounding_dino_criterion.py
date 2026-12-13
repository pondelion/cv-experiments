"""P6(Grounding DINO + Mask DINO 型のマスクの head)の損失。

分類と枠は MM-Grounding-DINO(configs/mm_grounding_dino の GroundingDINOHead・HungarianAssigner)、マスクは Mask DINO
(MaskDINO の公式の設定の重みと、点を選んで計算するマスクの損失)に合わせる:
    1. 割り当て(ハンガリアン法。encoder で選んだクエリと decoder の各層で別々に): 費用 = 2 × 文のトークンごとの focal の費用
       (正解の物体の名前のトークンを 1、ほかの有効なトークンを 0 とする)+ 5 × 枠の L1 + 2 × (−GIoU) + 5 × マスクの BCE +
       5 × マスクの Dice(マスクは画像ごとに無作為に選んだ 12544 点で比べる)
    2. 分類: 全部のクエリ × 有効なトークンの sigmoid の focal(α 0.25・γ 2)。割り当てたクエリは名前のトークンが 1。
       合計を割り当てた数で割る(重み 1)
    3. 枠: 割り当てた組の L1(重み 5)と 1 − GIoU(重み 2)。割り当てた数で割る
    4. マスク: 割り当てた組だけ、不確かな点を多めに選んだ点で BCE(重み 5)と Dice(重み 5)。割り当てた数で割る
    5. denoising: 正例のクエリは自分の正解(割り当てをしない)、負例のクエリは全部のトークンが 0 の分類だけ

形の記号: B = 画像の数、Q = クエリの数、L = 文のトークンの数、T = 正解の物体の数、P = 点の数、C = 特徴の次元、h・w = マスクの縦・横
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from scipy.optimize import linear_sum_assignment
from torch import nn
from torchvision.ops import box_convert, generalized_box_iou, sigmoid_focal_loss

from segmentation.instance_segmentation.lib_common.losses.mask2former_criterion import (
    N_POINTS, dice_loss, point_sample, uncertain_points)
from segmentation.instance_segmentation.lib_common.losses.rfdetr_criterion import targets_from_masks

W_CLS, W_L1, W_GIOU, W_MASK, W_DICE = 1.0, 5.0, 2.0, 5.0, 5.0  # 損失の重み
C_CLS, C_L1, C_GIOU, C_MASK, C_DICE = 2.0, 5.0, 2.0, 5.0, 5.0  # 割り当ての費用の重み
ALPHA, GAMMA = 0.25, 2.0

xyxy = lambda b: box_convert(b, "cxcywh", "xyxy")


@torch.no_grad()
def match(logits, boxes, emb, feats, pmap, valid, tboxes, tmasks) -> tuple[torch.Tensor, torch.Tensor]:
    """1 枚の画像の割り当て。

    Args:
        logits: (Q, L) トークンごとの値。
        boxes: (Q, 4) 予測の枠。
        emb: (Q, C) マスクの埋め込み。
        feats: (C, h, w) 画素の埋め込み。
        pmap: (T, L) 正解ごとの名前のトークン。
        valid: (L,) 有効なトークン。
        tboxes: (T, 4) 正解の枠。
        tmasks: (T, H, W) 正解のマスク。

    Returns:
        (クエリの番号, 正解の番号)。
    """
    p = logits[:, valid].float().sigmoid()  # (Q, L')
    g = pmap[:, valid]  # (T, L')
    neg = -(1 - p + 1e-12).log() * (1 - ALPHA) * p ** GAMMA
    pos = -(p + 1e-12).log() * ALPHA * (1 - p) ** GAMMA
    cost_cls = pos @ g.T + neg @ (1 - g).T  # (Q, T)(MM-Grounding-DINO の BinaryFocalLossCost)
    cost_l1 = torch.cdist(boxes.float(), tboxes, p=1)
    cost_giou = -generalized_box_iou(xyxy(boxes.float()), xyxy(tboxes))
    coords = torch.rand(1, N_POINTS, 2, device=logits.device)
    fp = point_sample(feats.float(), coords.expand(len(feats), -1, -1))  # (C, P) 点ごとの画素の埋め込み
    pm = emb.float() @ fp  # (Q, P) 点ごとのマスクの値
    tm = point_sample(tmasks, coords.expand(len(tmasks), -1, -1))  # (T, P)
    cost_mask = F.softplus(pm).mean(-1, keepdim=True) - pm @ tm.T / N_POINTS
    ps = pm.sigmoid()
    cost_dice = 1 - (2 * ps @ tm.T + 1) / (ps.sum(-1, keepdim=True) + tm.sum(-1) + 1)
    cost = C_CLS * cost_cls + C_L1 * cost_l1 + C_GIOU * cost_giou + C_MASK * cost_mask + C_DICE * cost_dice
    qi, ti = linear_sum_assignment(cost.cpu().numpy())
    dev = logits.device
    return torch.as_tensor(qi, dtype=torch.long, device=dev), torch.as_tensor(ti, dtype=torch.long, device=dev)


class GroundingDINOCriterion(nn.Module):
    """全部の予測(encoder で選んだクエリ + decoder の 6 層、denoising の 6 層)の損失の合計。"""

    def _layer(self, lay: dict, q0: int, q1: int, feats, valid, pmaps, tg: dict, indices: list | None) -> dict:
        """1 つの層の損失。

        Args:
            lay: {"logits": (B, Q', L), "boxes": (B, Q', 4), "mask_embed": (B, Q', C)}。
            q0, q1: この損失で使うクエリの範囲(denoising とそれ以外を分ける)。
            feats: (B, C, h, w) 画素の埋め込み。
            valid: (B, L) 有効なトークン。
            pmaps: 画像ごとの (T_i, L)。
            tg: targets_from_masks の出力(画像ごとに分けたもの "boxes_i"・"masks_i")。
            indices: 画像ごとの (クエリの番号, 正解の番号)。None ならここで割り当てる。

        Returns:
            {"cls", "l1", "giou", "mask", "dice"}。
        """
        logits, boxes, emb = (lay[k][:, q0:q1] for k in ("logits", "boxes", "mask_embed"))
        if indices is None:
            indices = [match(logits[i], boxes[i], emb[i], feats[i], pmaps[i], valid[i], tg["boxes_i"][i], tg["masks_i"][i])
                       if len(pmaps[i]) else (torch.zeros(0, dtype=torch.long, device=logits.device),) * 2
                       for i in range(len(logits))]
        n = max(sum(len(q) for q, _ in indices), 1)
        target = torch.zeros_like(logits, dtype=torch.float)
        for i, (qi, ti) in enumerate(indices):
            target[i, qi] = pmaps[i][ti]
        m = valid[:, None].expand_as(logits)
        cls = sigmoid_focal_loss(logits[m].float(), target[m], ALPHA, GAMMA, reduction="sum") / n
        sb = torch.cat([boxes[i, qi] for i, (qi, _) in enumerate(indices)]).float()
        tb = torch.cat([tg["boxes_i"][i][ti] for i, (_, ti) in enumerate(indices)])
        if len(sb) == 0:
            zero = logits.sum() * 0 + emb.sum() * 0
            return {"cls": cls, "l1": zero, "giou": zero, "mask": zero, "dice": zero}
        l1 = F.l1_loss(sb, tb, reduction="sum") / n
        giou = (1 - torch.diag(generalized_box_iou(xyxy(sb), xyxy(tb)))).sum() / n
        sm = torch.cat([torch.einsum("mc,chw->mhw", emb[i, qi], feats[i]) for i, (qi, _) in enumerate(indices)]).float()
        tm = torch.cat([tg["masks_i"][i][ti] for i, (_, ti) in enumerate(indices)])
        with torch.no_grad():
            coords = uncertain_points(sm)
            tp = point_sample(tm, coords)
        sp = point_sample(sm, coords)
        mask = F.binary_cross_entropy_with_logits(sp, tp, reduction="none").mean(-1).sum() / n
        return {"cls": cls, "l1": l1, "giou": giou, "mask": mask, "dice": dice_loss(sp, tp).sum() / n}

    def forward(self, outs: dict, targets: list[dict]) -> tuple[torch.Tensor, dict]:
        """損失の合計と内訳。

        Args:
            outs: GroundingDINOSeg.forward の出力。
            targets: 画像ごとの {"masks": (T_i, S, S), "labels"}。

        Returns:
            (合計, 内訳 {"cls", "l1", "giou", "mask", "dice", "dn"})。
        """
        size = targets[0]["masks"].shape[-2:]
        tg = targets_from_masks(targets, size)
        tg["boxes_i"], tg["masks_i"] = tg["boxes"].split(tg["counts"]), tg["masks"].float().split(tg["counts"])
        feats, valid, pmaps = outs["mask_features"], ~outs["text_pad"], outs["positive_maps"]
        d = outs["num_dn"]
        weights = {"cls": W_CLS, "l1": W_L1, "giou": W_GIOU, "mask": W_MASK, "dice": W_DICE}
        parts = {k: 0.0 for k in weights}
        parts["dn"] = 0.0
        for j, lay in enumerate(outs["layers"]):
            q0 = 0 if j == 0 else d  # encoder で選んだクエリには denoising がない
            for k, v in self._layer(lay, q0, lay["logits"].shape[1], feats, valid, pmaps, tg, None).items():
                parts[k] = parts[k] + v
            if j > 0 and d > 0:  # denoising: 正例は自分の正解(まとまり c の j 番目の正例 = 画像の j 番目の正解)
                meta = outs["dn_meta"]
                idx = [(p, torch.arange(n, device=p.device).repeat(meta["num_group"]))
                       for p, n in zip(meta["positive"], tg["counts"])]
                dn = self._layer(lay, 0, d, feats, valid, pmaps, tg, idx)
                parts["dn"] = parts["dn"] + sum(weights[k] * v for k, v in dn.items())
        total = sum(weights[k] * parts[k] for k in weights) + parts["dn"]
        return total, {k: float(v.detach()) if torch.is_tensor(v) else v for k, v in parts.items()}
