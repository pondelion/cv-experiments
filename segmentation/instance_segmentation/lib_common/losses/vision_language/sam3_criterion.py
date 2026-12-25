"""SAM 3 型の検出器(models/vision_language/sam3.py)の損失。値は公式の検出のデータでの微調整のマスクありの設定(roboflow_v100 の
full_ft の「segmentation のときの損失」)と同じ:

    - 割り当て: 1 対 1 のクエリはハンガリアン法(費用 = 2 × focal の分類 + 5 × 枠の L1 + 2 × (−GIoU))。1 対多の複製の最後の層は
      確率と IoU の重み付きの和(0.3 × 確率 + 0.7 × IoU)の上位 4 個で 0.4 を超えるもの。複製の途中の層はハンガリアン法
    - 分類(IABCE。重み 20): 割り当てたクエリは、確率^0.25 × IoU^0.75 を教師の値(target)にした BCE × 10、割り当てないクエリは
      0 を教師の値にした BCE × 確率²。名前に合う物体がないプロンプトは、クエリの分類の損失をかけない(presence で学ぶ)
      hard_target=True のときだけ、割り当てたクエリの教師の値を 1 にする(公式との違い。ランダムな初期値の encoder・decoder から
      学習すると、確率に依存する教師の値では割り当てたクエリの確信度が上がらないため。公式は学習済みの SAM 3 から微調整する)
    - presence(重み 20): 名前に合う物体があるかを、α = 0.5 の BCE で当てる
    - 枠: L1 × 5、GIoU × 2
    - マスク(最後の層だけ): 予測を入力の大きさに拡大して、focal(α 0.25、γ 2)× 200、dice × 10
    - 意味のマスク: プロンプトの名前の物体の和のマスクを、focal(α 0.6、γ 2)× 20(物体のあるプロンプトだけ)
    - 1 対多の複製の損失は 2 倍(マスクも含む。presence はない)。途中の層は分類・presence・枠だけ
    - 割る数は、全部のプロンプトの物体の数。全体を √(プロンプトの数) 倍する(scale_by_find_batch_size)

形の記号: P = プロンプトの数、Q = 1 対 1 のクエリの数、N = 物体の数、S = 入力の一辺
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_convert, box_iou, generalized_box_iou

from segmentation.instance_segmentation.lib_common.losses.gtr_criterion import paired_iou_giou
from segmentation.instance_segmentation.lib_common.losses.rfdetr_criterion import targets_from_masks

W = dict(ce=20.0, presence=20.0, bbox=5.0, giou=2.0, mask=200.0, dice=10.0, semantic=20.0)
POS_WEIGHT, ALPHA, GAMMA, O2M_WEIGHT = 10.0, 0.25, 2.0, 2.0
COST_CLASS, COST_BBOX, COST_GIOU = 2.0, 5.0, 2.0
O2M_ALPHA, O2M_THRESHOLD, O2M_TOPK = 0.3, 0.4, 4


def focal(logits: torch.Tensor, target: torch.Tensor, alpha: float, gamma: float) -> torch.Tensor:
    """要素ごとの sigmoid の focal の損失(alpha で正・負の重みを分ける)。"""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    return (alpha * target + (1 - alpha) * (1 - target)) * ce * (1 - p_t) ** gamma


def dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """行ごとの dice の損失 (N, M) → (N,)。"""
    p = logits.sigmoid()
    return 1 - (2 * (p * target).sum(-1) + 1) / (p.sum(-1) + target.sum(-1) + 1)


@torch.no_grad()
def hungarian(logits: torch.Tensor, boxes: torch.Tensor, gt: list[torch.Tensor]) -> list[tuple]:
    """1 対 1 の割り当て。

    Args:
        logits: (P, Q)。boxes: (P, Q, 4) cx, cy, w, h。gt: プロンプトごとの正解の枠 (N_p, 4)。

    Returns:
        プロンプトごとの (クエリの番号, 正解の番号)。
    """
    out = []
    p = logits.float().sigmoid()
    cost_cls = -ALPHA * (1 - p) ** GAMMA * F.logsigmoid(logits.float()) \
        + (1 - ALPHA) * p ** GAMMA * F.logsigmoid(-logits.float())  # (P, Q)
    for i, g in enumerate(gt):
        if len(g) == 0:
            out.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
            continue
        b = boxes[i].float()
        c = COST_BBOX * torch.cdist(b, g, p=1) + COST_CLASS * cost_cls[i][:, None] \
            - COST_GIOU * generalized_box_iou(box_convert(b, "cxcywh", "xyxy"), box_convert(g, "cxcywh", "xyxy"))
        qi, ti = linear_sum_assignment(c.cpu().numpy())
        out.append((torch.as_tensor(qi, dtype=torch.long), torch.as_tensor(ti, dtype=torch.long)))
    return out


@torch.no_grad()
def one_to_many(logits: torch.Tensor, boxes: torch.Tensor, gt: list[torch.Tensor]) -> list[tuple]:
    """1 対多の割り当て(DAC): 0.3 × 確率 + 0.7 × IoU が、正解ごとにクエリの上位 O2M_TOPK 個に入り、かつ 0.4 を超える組。"""
    out = []
    p = logits.float().sigmoid()
    q = logits.shape[1]
    for i, g in enumerate(gt):
        if len(g) == 0:
            out.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
            continue
        iou = box_iou(box_convert(boxes[i].float(), "cxcywh", "xyxy"), box_convert(g, "cxcywh", "xyxy"))  # (Q, N)
        c = O2M_ALPHA * p[i][:, None] + (1 - O2M_ALPHA) * iou
        m = (c > torch.quantile(c, 1 - O2M_TOPK / q, dim=0, keepdim=True)) & (c > O2M_THRESHOLD)
        qi, ti = m.nonzero(as_tuple=True)
        out.append((qi.cpu(), ti.cpu()))
    return out


class SAM3Criterion(nn.Module):
    """SAM 3 型の損失(モジュールの説明)。呼び方は criterion(モデルの出力, 画像ごとの正解) → (損失, 内訳)。

    Args:
        hard_target: 割り当てたクエリの分類の教師の値を 1 にする(既定は公式どおり 確率^0.25 × IoU^0.75)。
    """

    def __init__(self, hard_target: bool = False):
        super().__init__()
        self.hard_target = hard_target

    def forward(self, out: dict, targets: list[dict]) -> tuple[torch.Tensor, dict]:
        size = tuple(targets[0]["masks"].shape[-2:])
        tg = targets_from_masks(targets, size)
        owner, labels = tg["owner"], tg["labels"].long()
        # プロンプトごとの正解: プロンプトの画像で、プロンプトのクラスの物体
        sel = [((owner == i) & (labels == c)).nonzero()[:, 0] for i, c in zip(out["img"].tolist(), out["cls"].tolist())]
        gt_boxes = [tg["boxes"][s].float() for s in sel]
        num = max(sum(len(s) for s in sel), 1)
        has = torch.tensor([len(s) > 0 for s in sel], device=out["logits"].device)
        # 全部の物体にはアノテーションを付けていない(LVIS の not_exhaustive_category_ids)プロンプト: 割り当てのないクエリを負例にしない(公式の weak_loss)
        weak = torch.tensor([c in targets[i].get("not_exhaustive_labels", torch.empty(0)).tolist()
                             for i, c in zip(out["img"].tolist(), out["cls"].tolist())], device=has.device)
        q = out["logits"].shape[-1] // 2  # 学習は 1 対 1 の Q 個 + 1 対多の複製 Q 個
        n_layers = out["logits"].shape[0]
        parts = {k: out["logits"].new_zeros(()) for k in ("ce", "presence", "bbox", "giou", "mask", "dice")}
        for layer in range(n_layers):
            last = layer == n_layers - 1
            for o2m in (False, True):
                lg = out["logits"][layer][:, q:] if o2m else out["logits"][layer][:, :q]
                bx = out["boxes"][layer][:, q:] if o2m else out["boxes"][layer][:, :q]
                idx = (one_to_many if o2m and last else hungarian)(lg.detach(), bx.detach(), gt_boxes)
                scale = O2M_WEIGHT if o2m else 1.0
                pi = torch.cat([torch.full_like(qi, i) for i, (qi, _) in enumerate(idx)]).to(lg.device)
                qi = torch.cat([qi for qi, _ in idx]).to(lg.device)
                ti = torch.cat([sel[i][ti.to(sel[i].device)] for i, (_, ti) in enumerate(idx)])
                part = self.detection(lg.float(), bx.float(), pi, qi, tg["boxes"][ti].float(), has, num, weak, self.hard_target)
                if not o2m:
                    part["presence"] = self.presence(out["presence"][layer].float(), has)
                if last:
                    m = (out["masks"][:, q:] if o2m else out["masks"][:, :q])[pi, qi]
                    part |= self.masks(m, tg["masks"][ti], num)
                for k, v in part.items():
                    parts[k] = parts[k] + scale * v
        if "enc_logits" in out:  # two-stage の encoder の候補: ハンガリアン法で割り当て、分類と枠の損失(DINO と同じ)
            lg, bx = out["enc_logits"], out["enc_boxes"]
            idx = hungarian(lg.detach(), bx.detach(), gt_boxes)
            pi = torch.cat([torch.full_like(qi, i) for i, (qi, _) in enumerate(idx)]).to(lg.device)
            qi = torch.cat([qi for qi, _ in idx]).to(lg.device)
            ti = torch.cat([sel[i][ti.to(sel[i].device)] for i, (_, ti) in enumerate(idx)])
            for k, v in self.detection(lg.float(), bx.float(), pi, qi, tg["boxes"][ti].float(), has, num, weak,
                                       self.hard_target).items():
                parts[k] = parts[k] + v
        parts["semantic"] = self.semantic(out["semantic"], tg["masks"], sel, has)
        total = sum(W[k] * v for k, v in parts.items()) * len(sel) ** 0.5
        return total, {k: float(v.detach()) for k, v in parts.items()}  # 記録(JSON)に書くので数にする

    @staticmethod
    def detection(logits, boxes, pi, qi, tgt_boxes, has, num, weak, hard=False) -> dict:
        """分類(IABCE)と枠の損失。

        Args:
            logits: (P, Q)。boxes: (P, Q, 4)。pi・qi: 割り当てたプロンプト・クエリの番号 (A,)。
            tgt_boxes: 割り当てた正解の枠 (A, 4)。has: プロンプトに物体があるか (P,)。num: 割る数。
            weak: プロンプトのクラスに全部の物体のアノテーションがないか (P,)。そのプロンプトの負例の項は数えない(公式の weak_loss)。
            hard: 割り当てたクエリの教師の値を 1 にするか。
        """
        prob = logits.sigmoid()
        pred = boxes[pi, qi]
        with torch.no_grad():
            iou = paired_iou_giou(box_convert(pred, "cxcywh", "xyxy"), box_convert(tgt_boxes, "cxcywh", "xyxy"))[0]
            pos = torch.zeros_like(logits)
            pos[pi, qi] = 1.0
            soft = pos.clone()
            if not hard:
                soft[pi, qi] = (prob[pi, qi] ** ALPHA * iou ** (1 - ALPHA)).clamp(min=0.01)
        loss = F.binary_cross_entropy_with_logits(logits, soft, reduction="none") * pos * POS_WEIGHT \
            + F.binary_cross_entropy_with_logits(logits, pos, reduction="none") * (1 - pos) * prob ** GAMMA
        keep = ~(weak[:, None] & (pos < 0.5))  # (P, Q) 数える要素(公式と同じく、物体のないプロンプトは 0 にした上で分母には入れる)
        ce = (loss * has[:, None].float() * keep).sum() / (keep.sum() + 1e-6)
        giou = 1 - paired_iou_giou(box_convert(pred, "cxcywh", "xyxy"), box_convert(tgt_boxes, "cxcywh", "xyxy"))[1]
        return {"ce": ce, "bbox": F.l1_loss(pred, tgt_boxes, reduction="sum") / num, "giou": giou.sum() / num}

    @staticmethod
    def presence(logits: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
        """presence の損失: α = 0.5、γ = 0 の focal(= BCE の半分)をプロンプトで平均。"""
        return focal(logits, has.float(), 0.5, 0.0).mean()

    @staticmethod
    def masks(pred: torch.Tensor, gt: torch.Tensor, num: int) -> dict:
        """マスクの損失: 予測 (A, H, W) を正解の大きさ (S, S) に拡大して、focal と dice。"""
        if len(pred) == 0:
            z = pred.sum() * 0
            return {"mask": z, "dice": z}
        p = F.interpolate(pred[:, None].float(), size=gt.shape[-2:], mode="bilinear", align_corners=False).flatten(1)
        g = gt.flatten(1).float()
        return {"mask": focal(p, g, 0.25, 2.0).mean(1).sum() / num, "dice": dice(p, g).sum() / num}

    @staticmethod
    def semantic(pred: torch.Tensor, gt_masks: torch.Tensor, sel: list[torch.Tensor], has: torch.Tensor) -> torch.Tensor:
        """意味のマスクの損失: プロンプトごとに正解の和のマスクを作り、予測 (P, 1, H, W) を拡大して focal(物体のあるプロンプトだけ)。"""
        size = gt_masks.shape[-2:]
        union = torch.stack([gt_masks[s].amax(0) if len(s) else gt_masks.new_zeros(size) for s in sel]).float()
        p = F.interpolate(pred.float(), size=size, mode="bilinear", align_corners=False)[:, 0]
        loss = focal(p.flatten(1), union.flatten(1), 0.6, 2.0).mean(1)  # (P,)
        return (loss * has.float()).sum() / (has.sum() + 1e-6)
