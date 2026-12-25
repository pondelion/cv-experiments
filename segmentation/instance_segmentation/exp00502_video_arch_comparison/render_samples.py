"""exp00502: 学習済みの重みで予測し、正解と予測を左右に並べた見本(mp4 と、数フレームを並べた JPEG)を作る。

動画は、セットの 8 クラスそれぞれについて、そのクラスを含む動画から 1 本ずつ選ぶ(seed 0。同じ動画が重なれば次の候補)。
保存先: results/samples/{学習の名前}/{セット}/{動画の名前}.mp4・.jpg(lib_common/video_samples.py)。

使い方:
    .venv/bin/python -u segmentation/instance_segmentation/exp00502_video_arch_comparison/render_samples.py \
        --run videomt_vitb_dinov3_cls8_ep100_const --weights best.pt
    MinVIS(画像のモデルの学習 train_image.py の重み)は --minvis を付ける。SAM 3 型・DEVA 型(track_video を持つモデル)は、
    評価と同じく track_video・to_predictions で予測する(DEVA 型は設定の segmenter の画像のモデルと組み合わせる)。
    画像のモデル単体 + ByteTrack は --bytetrack-thresh 0.2 を付ける(eval_image_bytetrack.py の検出と、dev で選んだ track_thresh)。
"""
import argparse
import dataclasses
import json
import random

import common

import torch  # noqa: E402

from segmentation.instance_segmentation.lib_common.models.video.image_adapter import (ImageSegmenter,  # noqa: E402
                                                                                      reorder_classes, video_class_order)
from segmentation.instance_segmentation.lib_common.models.video.minvis import MinVIS  # noqa: E402
from segmentation.instance_segmentation.lib_common.train import TrainConfig, amp_autocast, build_model  # noqa: E402
from segmentation.instance_segmentation.lib_common.video_data import VideoEvalDataset, load_video_set  # noqa: E402
from segmentation.instance_segmentation.lib_common.video_infer import video_predictions  # noqa: E402
from segmentation.instance_segmentation.lib_common.video_samples import render_video_compare  # noqa: E402
from segmentation.instance_segmentation.lib_common.video_train import VideoTrainConfig, build_video_model  # noqa: E402


def main() -> None:
    """学習済みの重みで予測し、正解と予測を並べた見本を作る。"""
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", default="best.pt")
    p.add_argument("--set", default="vipseg_vis_cls8_val")
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--max-vram-gb", type=float, default=8.0)
    p.add_argument("--minvis", action="store_true", help="画像のモデルの学習(train_image.py)の重みに MinVIS の照合をかける")
    p.add_argument("--bytetrack-thresh", type=float, default=None,
                   help="画像のモデルの検出(eval_image_bytetrack.py で保存したもの)を ByteTrack でつなぐ。値は track_thresh")
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.max_vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    run = common.RUNS_DIR / a.run
    fields = {f.name for f in dataclasses.fields(VideoTrainConfig)}
    cfg_d = json.loads((run / "config.json").read_text())
    gt = load_video_set(a.set)
    names = {c["id"]: c["name"] for c in gt["categories"]}
    if a.bytetrack_thresh is not None:  # 画像のモデル + ByteTrack: 評価(eval_image_bytetrack.py)と同じ検出と追跡
        from eval_image_bytetrack import ByteTrackConfig, detections, track_video
        dets, cfg, model = detections(a.run, a.set, a.max_vram_gb), None, None
        bt_cfg = ByteTrackConfig(track_thresh=a.bytetrack_thresh, max_aspect=None)
    elif a.minvis:  # 画像のモデル(train_image.py): 学習中の動画の評価(train.evaluate_video)と同じく MinVIS の照合をかける
        cfg = TrainConfig(**{k: v for k, v in cfg_d.items() if k in TrainConfig.__dataclass_fields__})
        image_model = build_model(cfg, len(names)).cuda().eval()
        image_model.load_state_dict(torch.load(run / a.weights, map_location="cuda"))
        # 画像のセットと動画のセットのクラスの並びが違うことがあるので、出力のクラスの番号を動画のセットの並びにする
        reorder_classes(image_model, cfg.arch, video_class_order(cfg.train_json, a.set))
        seg =ImageSegmenter(image_model, cfg.arch, crop_to_box=cfg.arch == "gtr_seg" and cfg.gtr_mask_loss == "box_crop")
        model = MinVIS(seg, chunk=max(cfg.batch_size // cfg.grad_accum, 1))
        cfg.top_k = cfg.video_top_k
    else:
        cfg = VideoTrainConfig(**{k: v for k, v in cfg_d.items() if k in fields})
        cfg.init_weights = None
        model = build_video_model(cfg, len(names)).cuda().eval()
        model.load_state_dict(torch.load(run / a.weights, map_location="cuda"))
        if cfg.arch == "deva" and cfg.segmenter:  # DEVA は評価と同じく、固定した画像のモデルと組み合わせて予測する
            from segmentation.instance_segmentation.lib_common.models.video.deva.inference import DEVAVideo
            model = DEVAVideo(model, ImageSegmenter.from_run(cfg.segmenter, cfg.train_set).cuda().eval())
    rng, chosen = random.Random(0), []
    for cid in names:  # クラスごとに、そのクラスを含む動画から 1 本
        cand = sorted({x["video_id"] for x in gt["annotations"] if x["category_id"] == cid} - set(chosen))
        if cand:
            chosen.append(rng.choice(cand))
    ds = VideoEvalDataset(a.set, cfg.size if cfg else 512)  # ByteTrack は画像を使わない(アノテーションと元の画像の大きさだけ使う)
    index = {v["id"]: i for i, v in enumerate(ds.videos)}
    out_dir = common.RESULTS_DIR / "samples" / a.run / a.set
    for vid in chosen:
        item = ds[index[vid]]
        if model is None:  # ByteTrack: 予測の並びの番号を ID(見本の色分けに使う "query")にする
            preds = [{**p, "query": i} for i, p in enumerate(track_video(dets[vid], len(names), bt_cfg, vid, list(names)))]
        elif hasattr(model, "track_video"):  # SAM 3 型・DEVA 型: ID ごとの予測を直接作る(評価の evaluate_video_set と同じ)
            valid, orig = tuple(item["valid_size"]), tuple(item["orig_size"])
            with torch.no_grad(), amp_autocast(cfg):
                tracks = model.track_video(item["images"].cuda(), valid, orig)
            preds = model.to_predictions(tracks, vid, list(names), cfg.size, valid, orig, len(item["images"]))
        else:
            with torch.no_grad(), amp_autocast(cfg):
                logits, masks = model.predict_video(item["images"].cuda())
            preds = video_predictions(logits, masks, vid, list(names), cfg.size, item["valid_size"], item["orig_size"],
                                      cfg.top_k, getattr(model, "activation", "softmax"))
        video = ds.videos[index[vid]]
        render_video_compare(video, [x for x in gt["annotations"] if x["video_id"] == vid], preds, names, out_dir,
                             a.score_thr)
        print("saved", out_dir / video["name"], flush=True)


if __name__ == "__main__":
    main()
