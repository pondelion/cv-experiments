"""COCO 公式 scorer と同梱 Java プログラムを、明示的な資源制約で実行する。"""

import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from ..data.io import sha256


from .. import CACHE

DEFAULT_CACHE = CACHE / "caption_evaluation"


def package_root() -> Path:
    """インストール済み pycocoevalcap の配置を返す。

    Returns:
        Python 3 移植版のパッケージディレクトリ。

    Raises:
        RuntimeError: 必要パッケージがインストールされていない場合。
    """
    try:
        return Path(importlib.metadata.distribution("pycocoevalcap").locate_file("pycocoevalcap"))
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("pycocoevalcap is required; see exp10102 requirements.txt") from error


def java_command(heap_mb: int) -> list[str]:
    """CPU 1 コア・明示された heap 上限の Java コマンドを作る。

    Args:
        heap_mb: JVM の最大 heap（MiB）。

    Returns:
        Java コマンドの引数 prefix。

    Raises:
        RuntimeError: Java が利用できない場合。
        ValueError: heap 上限が小さすぎる場合。
    """
    java = shutil.which("java")
    if not java:
        raise RuntimeError("Java is required for PTBTokenizer, METEOR and SPICE")
    if heap_mb < 128:
        raise ValueError("Java heap must be at least 128 MiB")
    return [java, f"-Xmx{heap_mb}m", "-XX:ActiveProcessorCount=1"]


def run_java(command: list[str], timeout: float, stdin: str | None = None) -> str:
    """タイムアウト付きで Java を実行し、失敗を例外として通知する。

    Args:
        command: 実行コマンド。
        timeout: 終了までの上限秒数。
        stdin: 標準入力へ渡す文字列。

    Returns:
        標準出力。

    Raises:
        RuntimeError: Java プログラムが失敗した場合。
        subprocess.TimeoutExpired: タイムアウトした場合。
    """
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(command, input=stdin, text=True, capture_output=True,
                            timeout=timeout, env=env, check=False)
    if result.returncode:
        raise RuntimeError(f"Java evaluator failed ({result.returncode}): {result.stderr[-4000:]}")
    return result.stdout


def tokenize(captions: dict[int, list[str]], cache_dir: Path, timeout: float) -> dict[int, list[str]]:
    """COCO と同じ Stanford PTBTokenizer・句読点除去を適用する。

    Args:
        captions: 画像ごとの caption のリスト。
        cache_dir: 一時ファイルの親ディレクトリ。
        timeout: Java 実行の上限秒数。

    Returns:
        token を空白区切りにした caption のリスト。

    Raises:
        RuntimeError: tokenizer の出力件数が入力と一致しない場合。
    """
    from pycocoevalcap.tokenizer.ptbtokenizer import PUNCTUATIONS

    ids = [i for i, values in captions.items() for _ in values]
    # Preserve empty lines: empty model outputs remain evaluation examples.
    text = "\n".join(c.replace("\r", " ").replace("\n", " ")
                     for values in captions.values() for c in values) + "\n"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix="ptb-") as temporary:
        path = Path(temporary) / "captions.txt"
        path.write_text(text, encoding="utf-8")
        jar = package_root() / "tokenizer/stanford-corenlp-3.4.1.jar"
        command = java_command(512) + ["-cp", str(jar), "edu.stanford.nlp.process.PTBTokenizer",
                                      "-preserveLines", "-lowerCase", str(path)]
        output = run_java(command, timeout)
    lines = output.splitlines()
    if len(lines) != len(ids):
        raise RuntimeError(f"PTB line count mismatch: expected {len(ids)}, got {len(lines)}")
    result = {i: [] for i in captions}
    for image_id, line in zip(ids, lines):
        result[image_id].append(" ".join(t for t in line.split() if t not in PUNCTUATIONS))
    return result


def meteor(references: dict[int, list[str]], predictions: dict[int, list[str]],
           timeout: float, heap_mb: int) -> tuple[float, list[float]]:
    """公式 METEOR 1.5 の SCORE / EVAL プロトコルで集計する。

    Args:
        references: PTB token 化済みの参照文。
        predictions: PTB token 化済みの予測文（各 ID に 1 件）。
        timeout: scorer 全体の上限秒数。
        heap_mb: JVM の最大 heap（MiB）。

    Returns:
        corpus score と、ID 順の sentence score。

    Raises:
        RuntimeError: METEOR が無効な応答を返した場合。
        TimeoutError: scorer が制限時間に終了しなかった場合。
    """
    folder = package_root() / "meteor"
    command = java_command(heap_mb) + ["-jar", str(folder / "meteor-1.5.jar"),
                                      "-", "-", "-stdio", "-l", "en", "-norm"]
    # A watchdog also bounds blocking readline() calls if the child stops responding.
    with tempfile.TemporaryFile(mode="w+b") as errors:
        process = subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
        expired = threading.Event()

        def stop() -> None:
            """制限時間超過時に child process を確実に停止する。"""
            expired.set()
            process.kill()

        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            stats = []
            for image_id in references:
                hypothesis = predictions[image_id][0].replace("|||", "").replace("  ", " ")
                line = " ||| ".join(["SCORE", *references[image_id], hypothesis])
                process.stdin.write(line + "\n")
                process.stdin.flush()
                response = process.stdout.readline().strip()
                if not response:
                    raise RuntimeError("METEOR returned no SCORE statistics")
                stats.append(response)
            process.stdin.write("EVAL ||| " + " ||| ".join(stats) + "\n")
            process.stdin.flush()
            scores = [float(process.stdout.readline().strip()) for _ in references]
            overall = float(process.stdout.readline().strip())
            if not math.isfinite(overall) or not all(math.isfinite(v) for v in scores):
                raise RuntimeError("METEOR returned non-finite scores")
            return overall, scores
        except (ValueError, RuntimeError) as error:
            if expired.is_set():
                raise TimeoutError("METEOR exceeded timeout") from error
            errors.seek(0)
            detail = errors.read().decode(errors="replace")[-4000:]
            raise RuntimeError(f"METEOR protocol failed: {detail}") from error
        finally:
            timer.cancel()
            process.kill() if process.poll() is None else None
            process.communicate()


def spice(references: dict[int, list[str]], predictions: dict[int, list[str]],
          cache_dir: Path, timeout: float, heap_mb: int) -> tuple[float, list[dict]]:
    """公式 SPICE JAR を実行する。評価中の自動ダウンロードは行わない。

    Args:
        references: PTB token 化済みの参照文。
        predictions: PTB token 化済みの予測文。
        cache_dir: 一時ファイル用ディレクトリ。
        timeout: scorer の上限秒数。
        heap_mb: JVM の最大 heap（MiB）。

    Returns:
        All/F1 の corpus mean と、ID 順の詳細スコア。

    Raises:
        FileNotFoundError: CoreNLP の JAR が準備されていない場合。
        RuntimeError: scorer が無効な集計値を返した場合。
    """
    folder = package_root() / "spice"
    for name in ("stanford-corenlp-3.6.0.jar", "stanford-corenlp-3.6.0-models.jar"):
        if not (folder / "lib" / name).is_file():
            raise FileNotFoundError(f"Missing {name}; run exp10102 setup_resources.py")
    ids = list(references)
    payload = [{"image_id": i, "test": predictions[i][0], "refs": references[i]} for i in ids]
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix="spice-") as temporary:
        source, destination = Path(temporary) / "input.json", Path(temporary) / "output.json"
        source.write_text(json.dumps(payload), encoding="utf-8")
        # Old Stanford serializers use reflection restricted by modern Java.
        version = subprocess.run([shutil.which("java"), "-version"], capture_output=True,
                                 text=True, timeout=10, check=True).stderr
        flags = [] if 'version "1.' in version else [
            f"--add-opens=java.base/{name}=ALL-UNNAMED"
            for name in ("java.lang", "java.util", "java.io", "java.nio")]
        compatibility = cache_dir / "java_compat"
        if not (compatibility / "nashorn-core-15.4.jar").is_file():
            raise FileNotFoundError("Nashorn compatibility JAR missing; run setup_resources.py")
        classpath = os.pathsep.join((str(folder / "spice-1.0.jar"),
                                    str(folder / "lib/*"), str(compatibility / "*")))
        command = java_command(heap_mb) + flags + ["-cp", classpath, "edu.anu.spice.SpiceScorer",
                    str(source), "-out", str(destination), "-subset", "-silent"]
        # No LMDB cache: it modifies site-packages and adds native/JDK compatibility issues.
        run_java(command, timeout)
        result = json.loads(destination.read_text())
    indexed = {item["image_id"]: item["scores"] for item in result}
    if set(indexed) != set(ids):
        raise RuntimeError("SPICE returned different image IDs")
    scores = [indexed[i] for i in ids]
    values = [float(item["All"]["f"]) if item["All"]["f"] is not None else float("nan")
              for item in scores]
    # Undefined category scores remain null in JSON, but a misleading corpus NaN is rejected.
    overall = sum(values) / len(values)
    if not math.isfinite(overall):
        raise RuntimeError("SPICE All/F1 is undefined for at least one evaluation image")
    return overall, scores


def provenance(metrics: list[str], cache_dir: Path = DEFAULT_CACHE) -> dict:
    """scorer のバージョン・実装ハッシュと Java のバージョンを記録する。

    Args:
        metrics: 実行する metric 名。
        cache_dir: Java 互換 JAR の保存先。

    Returns:
        再現に必要な scorer 情報。
    """
    root = package_root()
    relative = ["tokenizer/ptbtokenizer.py", "tokenizer/stanford-corenlp-3.4.1.jar"]
    for metric, names in {
        "bleu": ["bleu/bleu_scorer.py"], "rouge": ["rouge/rouge.py"],
        "cider": ["cider/cider_scorer.py"], "meteor": ["meteor/meteor-1.5.jar"],
        "spice": ["spice/spice-1.0.jar", "spice/lib/stanford-corenlp-3.6.0.jar",
                  "spice/lib/stanford-corenlp-3.6.0-models.jar"],
    }.items():
        if metric in metrics:
            relative.extend(names)
    java = subprocess.run([shutil.which("java"), "-version"], text=True, capture_output=True,
                          timeout=10, check=True).stderr.strip()
    return {"pycocoevalcap": importlib.metadata.version("pycocoevalcap"), "java": java,
            "backend_sha256": {name: sha256(root / name) for name in relative},
            "tokenizer": "Stanford PTBTokenizer 3.4.1 + COCO punctuation removal",
            "cider_implementation": "CIDEr-D (backend class name: Cider), n=4, sigma=6.0",
            "spice_parser_cache": False,
            "java_compat_sha256": ({p.name: sha256(p) for p in
                                   sorted((cache_dir / "java_compat").glob("*.jar"))}
                                  if "spice" in metrics else {})}
