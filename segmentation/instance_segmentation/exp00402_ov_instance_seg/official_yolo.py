"""exp00402: 公式の YOLOE-26-seg・YOLO-World(ultralytics。backbone だけ timm の ConvNeXt-T に差し替え)を、P1・P5(自作)と
同じデータで学習して評価する。自作の P1・P5 の実装が妥当かを確かめるための、比べる相手の公式の実装。

コードは vendor/ultralytics(公式の 8.4.211 に、timm のモデルを backbone にする部品 TimmBackbone を足したもの。exp00101 と同じ)。
    yoloe: yoloe-26-seg-timm-cnxtt.yaml(公式の yoloe-26-seg.yaml の backbone だけを差し替え)。学習は公式の文のプロンプトの
           学習(YOLOESegTrainerFromScratch)と、公式の文書の学習の設定(AdamW 2e-3・weight decay 0.025・最後の 2 エポックは
           Mosaic を止める)。P1 と比べる(mask AP)
    world: yolov8-worldv2-timm-cnxtt.yaml(公式の yolov8-worldv2.yaml の backbone だけを差し替え)。ultralytics の YOLO-World は
           検出だけなので、学習は公式の WorldTrainerFromScratch と、YOLO-World の論文の設定(AdamW 2e-3・weight decay 0.05。
           ultralytics の既定の optimizer=auto は学習率を 0.002 × 5 / (4 + クラスの数) にし、866 クラスでは 1.1e-5 と小さすぎる)。
           P5 とは box AP で比べる
自作とそろえる条件: 学習データ(lvis_train_10k)・入力 512・40 エポック・1 回の更新あたり 16 枚(nbs = バッチ。ultralytics の
既定 nbs=64 は 64 枚ためて更新する)・混合精度は bf16(ultralytics の既定の fp16 では、YOLOE の proto の 3×3 の畳み込みが
4 エポック目に fp16 の上限を超えて NaN になった)・backbone の学習率は 0.03 倍(ultralytics にない仕組みなので、学習の処理の
optimizer を作る関数だけを派生させて足す)・4 エポックごとの重みを lvis_val の全部で評価して最良を選ぶ(P1 は mask AP、
world は box AP。学習の途中で、重みを残したその場で評価して学習のログに出す)・最良の重みで lvis_test を 1 回・評価は同じ
コード(LVIS の数え方、1 枚 300 個まで、スコアの閾値なし)・推論では 1,203 クラスの全部の名前を与える。
モデルの出力から予測を作る処理は自作と同じ(確信度の上位 300、NMS なし。入力は左上に寄せて 0 で padding)。yoloe は自作の P1 と
同じく one-to-one head を使う(predict_yoloe)。world は one-to-one head がないので、one-to-many head の出力をそのまま使う
(predict_world。NMS を前提に学習したモデルなので、この処理では不利になる)。
学習で与える名前は、学習に含まれる 866 クラスだけ(公式の学習は、写っていないクラスの名前もデータの名前の一覧から選んで
混ぜるので、一覧を 866 クラスにして、学習に含まれないクラスの名前を学習で見せない)。名前の書き方は自作と同じ
(yoloe: 同義語の先頭、world: 同義語の全部を "/" でつなぐ。公式は学習で無作為に 1 つ選ぶ。推論は先頭)。
ultralytics の既定のまま使うもの(方式の一部とみなす): データ拡張(Mosaic など)・学習率の変化・EMA・損失。
ultralytics の学習中の評価も毎エポック出す(val の 100 枚・学習に含まれる 866 クラスの名前。様子を見るためだけで、最良の重みは
上の自作と同じ評価で選ぶ)。

段:
    data:  ultralytics の形式のデータ(images/・labels/ の train・val と data.yaml)を datasets/yolo/ に作る
    train: 学習する(runs/{名前}/weights/ に 4 エポックごとの重み ep{N}.pt)
    eval:  4 エポックごとの重みを lvis_val で評価し、最良の重みで lvis_test を評価する(results/{名前}.json)

使い方(リポジトリ直下で):
    .venv/bin/python -u segmentation/instance_segmentation/exp00402_ov_instance_seg/official_yolo.py --method yoloe \
        --name ov_p1_yoloe_official_cnxtt_lvis10k_ep40
    (動作確認: --epochs 4 --fraction 0.002 --batch-size 2 --eval-max-images 10 --name SMOKETEST_yoloe)
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import common

# ultralytics が足りないパッケージを勝手に入れたり、外部と通信したりしないようにする(import より前に決める)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "1")

import torch  # noqa: E402
from einops import rearrange  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

from lib_common import DATASETS_DIR, REPO_ROOT  # noqa: E402
from lib_common.datasets import load_set, set_path  # noqa: E402
from lib_common.masks import mask_to_rle  # noqa: E402
from segmentation.instance_segmentation.lib_common.data import InstanceDataset, collate  # noqa: E402
from segmentation.instance_segmentation.lib_common.evaluate import save_metrics  # noqa: E402
from segmentation.instance_segmentation.lib_common.models.vision_language.yolo_world import class_texts  # noqa: E402
from segmentation.instance_segmentation.lib_common.postprocess import yolo_to_predictions  # noqa: E402
from segmentation.instance_segmentation.lib_common.train import subset_set  # noqa: E402
from segmentation.instance_segmentation.lib_common.transforms import MEAN, STD, eval_transforms  # noqa: E402
from segmentation.instance_segmentation.lib_common.vision_language_eval import MAX_DETS as LVIS_MAX_DETS, evaluate_lvis  # noqa: E402

WEIGHTS = REPO_ROOT / "vendor" / "weights"  # 文の符号化器の重み(mobileclip2_b.ts・clip/ViT-B-32.pt)
MODELS = {"yoloe": common.EXP_DIR / "yoloe-26-seg-timm-cnxtt.yaml", "world": common.EXP_DIR / "yolov8-worldv2-timm-cnxtt.yaml"}
SAVE_EVERY = 4  # 何エポックごとに重みを残して評価するか(自作の評価の間隔と同じ)
BACKBONE_LR_MULT = 0.03  # backbone の学習率の倍率(自作の P1・P5 と同じ)


def use_local_weights() -> None:
    """ultralytics が文の符号化器の重みを外から取りに行かず、vendor/weights/ のものを読むようにする。"""
    import ultralytics.nn.text_model as tm
    import ultralytics.utils.downloads as dl

    tm.WEIGHTS_DIR = WEIGHTS  # CLIP(clip.load の置き場所 = WEIGHTS_DIR / "clip")
    original = dl.attempt_download_asset
    dl.attempt_download_asset = lambda file, *a, **k: str(WEIGHTS / file) if (WEIGHTS / str(file)).exists() else original(file, *a, **k)


def names_of(categories: list[dict], method: str) -> list[str]:
    """クラスの名前の文字列(自作の P1・P5 と同じ書き方)。

    Args:
        categories: クラスの一覧。
        method: "yoloe"(同義語の先頭)/ "world"(同義語の全部を "/" でつなぐ。ultralytics は学習で 1 つを無作為に選ぶ)。

    Returns:
        クラスごとの名前。
    """
    texts = class_texts(categories)
    return [t[0] if method == "yoloe" else "/".join(t) for t in texts]


def prepare_data(method: str, root: Path) -> Path:
    """lvis_train_10k を、学習に含まれる 866 クラスだけの ultralytics の形式にし、data.yaml のパスを返す(作ってあれば使う)。

    val(ultralytics の学習中の評価だけに使う)は lvis_val の先頭 100 枚。アノテーションの変換は公式の
    convert_coco に任せる(exp00101 と同じ)。画像はリンクにする。

    Args:
        method: "yoloe" / "world"(名前の書き方が違う)。
        root: 作るフォルダ。

    Returns:
        data.yaml のパス。
    """
    from ultralytics.data.converter import convert_coco

    data_yaml = root / "data.yaml"
    if data_yaml.exists():
        return data_yaml
    train = load_set("lvis_train_10k")
    used = sorted({a["category_id"] for a in train["annotations"]})  # 学習に含まれるクラス(866)
    cats = [c for c in train["categories"] if c["id"] in used]
    index = {cid: i + 1 for i, cid in enumerate(used)}  # convert_coco はクラスの番号を category_id - 1 にする
    with tempfile.TemporaryDirectory() as tmp:
        for split, data in (("train", train), ("val", load_set(subset_set("lvis_val", 100)))):
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            images = []
            for im in data["images"]:
                link = root / "images" / split / Path(im["file_name"]).name
                if not link.exists():
                    os.symlink(os.path.relpath(DATASETS_DIR / im["file_name"], link.parent), link)
                images.append(dict(im, file_name=link.name))
            anns = [dict(a, category_id=index[a["category_id"]]) for a in data["annotations"] if a["category_id"] in index]
            (Path(tmp) / f"{split}.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                 "categories": [dict(c, id=index[c["id"]]) for c in cats]}))
        conv = root / "converted"
        convert_coco(labels_dir=tmp, save_dir=str(conv), use_segments=True, cls91to80=False)
    (conv / "labels").rename(root / "labels")
    shutil.rmtree(conv)
    names = "\n".join(f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(names_of(cats, method)))
    data_yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return data_yaml


def with_backbone_lr(base: type) -> type:
    """ultralytics の学習の処理 base を派生させ、backbone(層 0 の TimmBackbone)の学習率だけを BACKBONE_LR_MULT 倍にする。

    ultralytics が作る optimizer のグループ(weight・bn・bias)を、それぞれ backbone とそれ以外に分け直すだけ(グループの
    ほかの設定はそのまま)。学習率の変化(warmup・減衰)はグループごとの最初の学習率に掛かるので、倍率は最後まで保たれる。
    """
    from ultralytics.utils.torch_utils import unwrap_model

    class Trainer(base):
        def build_optimizer(self, model, *args, **kwargs):
            opt = super().build_optimizer(model, *args, **kwargs)
            bb = {id(p) for p in unwrap_model(model).model[0].parameters()}
            groups = []
            for g in opt.param_groups:
                for in_bb in (False, True):
                    ps = [p for p in g["params"] if (id(p) in bb) == in_bb]
                    if ps:
                        groups.append({**g, "params": ps, "lr": g["lr"] * (BACKBONE_LR_MULT if in_bb else 1.0)})
            print(f"[optimizer] backbone の学習率 × {BACKBONE_LR_MULT}: "
                  + ", ".join(f"{g['param_group']} lr {g['lr']:.2e} ({len(g['params'])})" for g in groups), flush=True)
            opt.param_groups.clear()  # まだ 1 回も更新していないので、グループを入れ替えるだけでよい
            for g in groups:
                opt.add_param_group(g)
            return opt

    Trainer.__name__ = base.__name__
    return Trainer


def train(method: str, data_yaml: Path, a: argparse.Namespace) -> None:
    """公式の学習処理で学習し、SAVE_EVERY エポックごとの重みを weights/ep{N}.pt に残して、その場で lvis_val で評価する。"""
    from ultralytics import YOLOE, YOLOWorld
    from ultralytics.models.yolo.world.train_world import WorldTrainerFromScratch
    from ultralytics.models.yolo.yoloe import YOLOESegTrainerFromScratch

    torch.cuda.set_per_process_memory_fraction(a.max_vram_gb * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    data = {"train": {"yolo_data": [str(data_yaml)]}, "val": {"yolo_data": [str(data_yaml)]}}
    common_args = dict(data=data, epochs=a.epochs, batch=a.batch_size, nbs=a.batch_size, imgsz=a.size, device=0,
                       workers=8, project=str(common.RUNS_DIR), name=a.name, exist_ok=True, fraction=a.fraction,
                       plots=False, val=True, amp="bf16")

    def keep(trainer) -> None:  # 毎エポックの last.pt のうち、SAVE_EVERY エポックごとのものを残して評価する
        if (trainer.epoch + 1) % SAVE_EVERY == 0:
            ckpt = trainer.wdir / f"ep{trainer.epoch + 1}.pt"
            shutil.copy(trainer.last, ckpt)
            torch.cuda.empty_cache()
            eval_checkpoint(method, ckpt, a)
            torch.cuda.empty_cache()

    if method == "yoloe":
        model = YOLOE(str(MODELS[method]))
        model.add_callback("on_model_save", keep)
        model.train(trainer=with_backbone_lr(YOLOESegTrainerFromScratch), optimizer="AdamW", lr0=2e-3,
                    warmup_bias_lr=0.0, weight_decay=0.025, momentum=0.9, close_mosaic=2, **common_args)
    else:
        model = YOLOWorld(str(MODELS[method]))
        model.add_callback("on_model_save", keep)
        model.train(trainer=with_backbone_lr(WorldTrainerFromScratch), optimizer="AdamW", lr0=a.lr0 or 2e-3,
                    warmup_bias_lr=0.0, weight_decay=0.05, momentum=0.9, mosaic=a.mosaic,
                    warmup_epochs=a.warmup_epochs, **common_args)


@torch.no_grad()
def predict_yoloe(model, set_name: str, size: int) -> list[dict]:
    """公式の YOLOE の予測を、自作の P1(lib_common/train.py の predict)と同じ処理で作る。

    ultralytics の predict はアプリで使うための設定(one-to-many head、class-agnostic NMS、1 つの bounding box に 1 クラス)で、
    自作の評価と条件が違うので使わない。同じにするもの:
        - 入力: eval_transforms(長い辺を size にし、左上に寄せて 0 で padding)
        - one-to-one head の anchor × クラスの確信度の上位 300(NMS なし、閾値なし)と、マスクの作り方(yolo_to_predictions)
    画素の値の範囲だけは、このモデルが学習した 0〜1 に戻す(ImageNet の平均・標準偏差の正規化をしない)。

    Args:
        model: 名前を与えた ultralytics の YOLOE。
        set_name: 評価のセット名。
        size: 入力の一辺。

    Returns:
        COCO の結果の形式の予測のリスト。
    """
    net = model.model.eval()
    head = net.model[-1]
    head.end2end = True  # box の decode を x0, y0, x1, y1 の形にする
    device = next(net.parameters()).device
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    loader = DataLoader(InstanceDataset(set_path(set_name), eval_transforms(size)), batch_size=8, num_workers=2, collate_fn=collate)
    preds = []
    for batch in tqdm(loader, desc=f"predict {set_name}", mininterval=60):
        raw = net(batch["image"].to(device) * std + mean)[1]["one2one"]  # one-to-one head の、後処理の前の出力
        boxes = head._get_decode_boxes(raw)  # (B, 4, A) 入力の画素
        preds += yolo_to_predictions(rearrange(raw["scores"], "b k a -> b a k"), rearrange(boxes, "b c a -> b a c"),
                                     rearrange(raw["mask_coefficient"], "b m a -> b a m"), raw["proto"], batch["meta"], size,
                                     top_k=LVIS_MAX_DETS)
    return preds


@torch.no_grad()
def predict_world(model, set_name: str, size: int) -> list[dict]:
    """公式の YOLO-World の予測(bounding box だけ)を、自作の P5 と同じ後処理で作る。

    同じにするもの: 入力(eval_transforms。長い辺を size にし、左上に寄せて 0 で padding)と、anchor × クラスの確信度の
    上位 300(NMS なし、閾値なし)。画素の値の範囲だけは、このモデルが学習した 0〜1 に戻す。
    違いとして残るもの: 公式の YOLO-World は one-to-many head しかなく(NMS を前提に学習)、自作の P5 は one-to-one head を使う。

    Args:
        model: 名前を与えた ultralytics の YOLOWorld。
        set_name: 評価のセット名。
        size: 入力の一辺。

    Returns:
        COCO の結果の形式の予測のリスト(segmentation なし)。
    """
    net = model.model.eval()
    device = next(net.parameters()).device
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    loader = DataLoader(InstanceDataset(set_path(set_name), eval_transforms(size)), batch_size=8, num_workers=2, collate_fn=collate)
    preds = []
    for batch in tqdm(loader, desc=f"predict {set_name}", mininterval=60):
        y = net(batch["image"].to(device) * std + mean)[0].float()  # (B, 4 + K, A): 入力の画素の cx, cy, w, h と確率
        for i, meta in enumerate(batch["meta"]):
            prob = y[i, 4:]  # (K, A)
            k = prob.shape[0]
            scores, idx = rearrange(prob, "k a -> (a k)").topk(min(LVIS_MAX_DETS, prob.numel()))
            ai, labels = idx // k, idx % k  # (R,)
            cx, cy, w, h = y[i, :4, ai]  # 各 (R,)
            xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).clamp(0, size)  # (R, 4)
            h0, w0 = meta["orig_size"]
            xywh = xyxy / (size / max(h0, w0))  # 元の画像の画素
            xywh[:, 2:] -= xywh[:, :2]
            preds += [{"image_id": meta["image_id"], "category_id": c + 1, "score": s, "bbox": b}
                      for s, c, b in zip(scores.tolist(), labels.tolist(), xywh.tolist())]
    return preds


@torch.no_grad()
def predict_set(model, method: str, set_name: str, size: int, max_images: int | None) -> list[dict]:
    """学習した公式のモデルに 1,203 クラスの名前を与えて評価のセットを予測する(スコアの閾値なし、1 枚 300 個まで)。

    yoloe は自作の P1 と同じ処理(predict_yoloe)、world は自作の P5 と同じ後処理(predict_world)。それ以外の method は
    ultralytics の predict(NMS あり)。

    Args:
        model: 名前を与えた ultralytics のモデル。
        method: "yoloe"(マスクも出す)/ "world"(枠だけ)。
        set_name: 評価のセット名。
        size: 推論の入力の大きさ(長い辺)。
        max_images: 動作確認用に、先頭の何枚だけ予測するか。

    Returns:
        COCO の結果の形式の予測のリスト。
    """
    if method == "yoloe":
        return predict_yoloe(model, subset_set(set_name, max_images) if max_images else set_name, size)
    if method == "world":
        return predict_world(model, subset_set(set_name, max_images) if max_images else set_name, size)
    data = load_set(set_name)
    ids = [c["id"] for c in data["categories"]]
    preds = []
    for im in tqdm(data["images"][:max_images], desc=f"predict {set_name}", mininterval=60):
        # retina_masks=True: マスクを元の画像の大きさで返す。conf=0.0: 閾値で落とさず上位 max_det 個を出す
        r = model.predict(str(DATASETS_DIR / im["file_name"]), imgsz=size, conf=0.0, max_det=300, retina_masks=True,
                          verbose=False)[0]
        masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else [None] * len(r.boxes)  # (N, H, W)
        for m, s, c, b in zip(masks, r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist()):
            p = {"image_id": im["id"], "category_id": ids[int(c)], "score": float(s),
                 "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            if m is not None:
                p["segmentation"] = mask_to_rle(m)
            preds.append(p)
    return preds


def metric_key(method: str) -> str:
    """最良の重みを選ぶ指標(P1 と比べる yoloe は mask AP、world は box AP)。"""
    return "segm" if method == "yoloe" else "bbox"


def load_for_eval(method: str, ckpt: Path):
    """保存した重みを読み、1,203 クラスの全部の名前(同義語の先頭。自作と同じ)を与えたモデルを返す。"""
    from ultralytics import YOLOE, YOLOWorld

    names = names_of(load_set("lvis_val")["categories"], "yoloe")
    if method == "yoloe":
        model = YOLOE(str(ckpt))
        model.set_classes(names, model.get_text_pe(names))
    else:
        model = YOLOWorld(str(ckpt))
        model.set_classes(names)
    return model.to("cuda")  # ultralytics は CPU に読むので、GPU で推論するように移す


def eval_set(model, method: str, set_name: str, a: argparse.Namespace) -> dict:
    """評価のセットを予測して LVIS の評価をし、結果を表示して返す。

    予測が 1 つもなければ AP は 0(自作の学習の途中の評価と同じ扱い。ultralytics の seg の推論は、マスクが空の予測を捨てるので、
    ほとんど学習していない重みでは起きうる)。
    """
    key = metric_key(method)
    preds = predict_set(model, method, set_name, a.size, a.eval_max_images)
    m = evaluate_lvis(set_name, preds, segm=method == "yoloe") if preds else {key: {"AP": 0.0, "AP_novel": 0.0, "AP_base": 0.0}}
    print(f"[eval] {set_name}: {key} AP {m[key]['AP']:.4f} AP_base {m[key].get('AP_base', 0.0):.4f} "
          f"AP_novel {m[key]['AP_novel']:.4f}", flush=True)
    return m


def eval_checkpoint(method: str, ckpt: Path, a: argparse.Namespace) -> dict:
    """ep{N}.pt を lvis_val で評価し、runs/{名前}/eval_log.jsonl に 1 行足す(評価し終えた重みはやり直さない)。"""
    epoch = int(ckpt.stem[2:])
    log_path = ckpt.parent.parent / "eval_log.jsonl"
    done = {json.loads(line)["epoch"]: json.loads(line) for line in log_path.read_text().splitlines()} if log_path.exists() else {}
    if epoch in done:
        return done[epoch]
    key = metric_key(method)
    rec = {"epoch": epoch, "set": "lvis_val", key: eval_set(load_for_eval(method, ckpt), method, "lvis_val", a)[key]}
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[eval] epoch {epoch} {json.dumps(rec)}", flush=True)
    return rec


def evaluate(method: str, a: argparse.Namespace) -> None:
    """SAVE_EVERY エポックごとの重み(学習中に評価していないものは評価する)から lvis_val で最良を選び、その重みで lvis_val・
    lvis_test の結果を results/ に書く。"""
    wdir = common.RUNS_DIR / a.name / "weights"
    key = metric_key(method)
    history = [eval_checkpoint(method, c, a) for c in sorted(wdir.glob("ep*.pt"), key=lambda p: int(p.stem[2:]))]
    best = max(history, key=lambda h: (h[key]["AP"], h["epoch"]))  # 同じ値なら後のエポック(自作と同じ)
    model = load_for_eval(method, wdir / f"ep{best['epoch']}.pt")
    result = {"name": a.name, "model": f"official ultralytics 8.4.211 ({MODELS[method].name})", "method": method,
              "history": history, "best_epoch": best["epoch"],
              "eval": {s: eval_set(model, method, s, a) for s in ("lvis_val", "lvis_test")}}
    save_metrics(common.RESULTS_DIR / f"{a.name}.json", result)


def main() -> None:
    """引数を読み、data・train・eval の段を順に行う。"""
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=list(MODELS), required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--max-vram-gb", type=float, default=30.0, help="この学習が使う GPU のメモリの上限")
    p.add_argument("--backbone-lr-mult", type=float, default=None,
                   help="backbone の学習率の倍率(原因の切り分け用。指定しなければ自作と同じ 0.03)")
    p.add_argument("--lr0", type=float, default=None, help="world の学習率(原因の切り分け用。指定しなければ論文の 2e-3)")
    p.add_argument("--mosaic", type=float, default=1.0, help="world の Mosaic の確率(原因の切り分け用。ultralytics の既定は 1.0)")
    p.add_argument("--warmup-epochs", type=float, default=3.0, help="world の warmup のエポック数(原因の切り分け用。ultralytics の既定は 3)")
    p.add_argument("--model-yaml", default=None, help="モデルの yaml(このディレクトリの中。原因の切り分け用。指定しなければ MODELS)")
    p.add_argument("--fraction", type=float, default=1.0, help="動作確認用: 学習データのうち使う割合")
    p.add_argument("--eval-max-images", type=int, default=None, help="動作確認用: 評価で予測する枚数")
    p.add_argument("--stage", choices=["data", "train", "eval", "all"], default="all")
    a = p.parse_args()
    if a.backbone_lr_mult is not None:
        globals()["BACKBONE_LR_MULT"] = a.backbone_lr_mult
    if a.model_yaml:
        MODELS[a.method] = common.EXP_DIR / a.model_yaml
    use_local_weights()
    if a.stage in ("data", "train", "all"):
        # フォルダの名前に "lvis" を入れない(ultralytics の WorldTrainerFromScratch は、val のパスに "lvis" があると公式の
        # LVIS の minival を読もうとする)
        data_yaml = prepare_data(a.method, DATASETS_DIR / "yolo" / f"ov_train10k_866cls_{a.method}")
    if a.stage in ("train", "all"):
        train(a.method, data_yaml, a)
    if a.stage in ("eval", "all"):
        evaluate(a.method, a)


if __name__ == "__main__":
    main()
