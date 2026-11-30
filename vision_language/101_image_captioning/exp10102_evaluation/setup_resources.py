"""評価用の固定版辞書・JAR を明示的に準備する。パッケージの install は行わない。"""

import argparse
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib_common"))

from captioning.evaluation.backends import DEFAULT_CACHE, package_root
from captioning.data.io import save_json, sha256


CORENLP = "https://repo.maven.apache.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0"
CHAIR_COMMIT = "6e4d33c4bedf6dfcd24c61bf527f40714717be47"


def download(url: str, target: Path, limit: int) -> dict:
    """上限付きで配布物を取得し、既存ファイルは再利用する。

    Args:
        url: HTTPS の取得元。
        target: 保存先。
        limit: Content-Length と実際の取得 byte 数の上限。

    Returns:
        出典・byte 数・SHA-256。

    Raises:
        ValueError: 配布サイズが上限を超えた場合。
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".download")
        try:
            with urllib.request.urlopen(
                url,
                timeout=60,
            ) as response, temporary.open(
                'wb',
            ) as stream:
                expected = int(response.headers.get("Content-Length", "0"))
                if expected > limit:
                    raise ValueError(f"Download too large: {expected} > {limit}")
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"Download exceeds cap: {url}")
                    stream.write(chunk)
                if expected and size != expected:
                    raise ValueError(f"Incomplete download: {url}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return {"url": url, "file": target.name, "bytes": target.stat().st_size,
            "sha256": sha256(target)}


def prepare(cache_dir: Path) -> dict:
    """SPICE の固定版モデル、CHAIR 辞書、NLTK tokenizer を準備する。

    Args:
        cache_dir: tokenizer と CHAIR 辞書の保存先。

    Returns:
        取得物の provenance。
    """
    package_root()  # Require explicit package installation first.
    artifacts = []
    lib = package_root() / "spice/lib"
    for filename, limit in [("stanford-corenlp-3.6.0.jar", 10_000_000),
                            ("stanford-corenlp-3.6.0-models.jar", 400_000_000)]:
        artifacts.append(download(f"{CORENLP}/{filename}", lib / filename, limit))
    # Standalone Nashorn restores the JavaScript engine removed from recent JDKs.
    compatibility = cache_dir / "java_compat"
    jars = [("org/openjdk/nashorn/nashorn-core/15.4/nashorn-core-15.4.jar", 2_500_000)]
    jars += [(f"org/ow2/asm/{name}/7.3.1/{name}-7.3.1.jar", 200_000)
             for name in ("asm", "asm-commons", "asm-tree", "asm-util", "asm-analysis")]
    for relative, limit in jars:
        artifacts.append(download(f"https://repo.maven.apache.org/maven2/{relative}",
                                  compatibility / relative.rsplit("/", 1)[-1], limit))
    # Load only Pattern's unchanged inflection module; avoid its automatic WordNet downloads.
    pattern_file = Path(distribution("patternfork-nosql").locate_file("pattern/text/en/inflect.py"))
    if not pattern_file.is_file():
        raise FileNotFoundError("patternfork-nosql's inflect.py is missing")
    punkt = cache_dir / "punkt_tab.zip"
    artifacts.append(download("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
                              "packages/tokenizers/punkt_tab.zip", punkt, 6_000_000))
    nltk_root = cache_dir / "nltk_data"
    with zipfile.ZipFile(punkt) as archive:
        # Only English is needed; never unpack unrelated languages or arbitrary paths.
        for name in archive.namelist():
            if name.startswith("punkt_tab/english/") and not name.endswith("/"):
                target = nltk_root / "tokenizers" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
    chair_dir = cache_dir / "chair"
    source = chair_dir / "source.json"
    if source.exists():
        commit = json.loads(source.read_text())["commit"]
    else:
        commit = CHAIR_COMMIT
    item = download(f"https://raw.githubusercontent.com/LisaAnne/Hallucination/{commit}/data/synonyms.txt",
                    chair_dir / "synonyms.txt", 100000)
    save_json(source, {"commit": commit, **item})
    artifacts.append(item)
    report = {"artifacts": artifacts, "chair_source_commit": commit,
              "pattern_inflect_sha256": sha256(pattern_file),
              "nltk_data": "nltk_data"}
    save_json(cache_dir / "resources.json", report)
    return report


def main() -> None:
    """明示的な CLI 操作で評価資源を取得する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    report = prepare(args.cache_dir.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
