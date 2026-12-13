"""exp00201 固有の処理。

ここでリポジトリ直下を import の探索パスに追加するので、各スクリプトは `import common` の後で
`from lib_common.xxx import ...`(CV で共通)や `from mot.lib_common.xxx import ...`(mot/ で共通)と書ける。
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]  # common → exp00201 → mot → リポジトリ直下
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

EXP_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = EXP_DIR / "results"
RUNS_DIR = EXP_DIR / "runs"  # 計算した特徴・学習の重み(git の対象外)
DETECTIONS_DIR = EXP_DIR.parent / "exp00003_detections" / "runs"  # 保存した検出(exp00003)
GT_DETECTIONS_DIR = RUNS_DIR / "gt_detections"  # 正解の物体の枠を検出の形にしたもの(make_gt_detections.py)


def detections_file(detector: str, dataset: str, video: str) -> Path:
    """検出のファイルのパス。

    Args:
        detector: 検出のモデルの名前。"gt" なら正解の物体の枠(make_gt_detections.py)。
        dataset: "mot17"・"dancetrack"・"kitti_mots"。
        video: 動画の名前。

    Returns:
        {動画}.json.gz のパス。
    """
    return (GT_DETECTIONS_DIR if detector == "gt" else DETECTIONS_DIR / detector) / dataset / f"{video}.json.gz"
