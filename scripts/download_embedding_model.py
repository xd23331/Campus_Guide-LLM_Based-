"""第九天公开模型下载入口：默认只显示计划，显式--download才访问网络。

使用说明（项目根目录，先安装requirements-embedding.txt）：
    .\\.venv\\Scripts\\python.exe -B scripts/download_embedding_model.py
    核对并允许下载后：
    .\\.venv\\Scripts\\python.exe -B scripts/download_embedding_model.py --download

    只从Hugging Face官方公开仓库下载固定提交的safetensors与配置，不需要账号。
    不读取学校通知、DeepSeek密钥或Hugging Face令牌；下载站只收到公共文件请求。
    默认输出data/models/bge-small-zh-v1.5，现有不完整下载可继续；不自动删除或覆盖校验通过的模型。
    可能下载百MB以上；不调用付费模型、不训练、不执行远程仓库代码。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.embeddings import (  # noqa: E402
    MODEL_DIR, MODEL_FILES, MODEL_ID, MODEL_REVISION,
    EmbeddingError, file_sha256, verify_model_files,
)


def main(argv: list[str] | None = None) -> int:
    """下载与本地编码入口分开，避免生成向量时自动访问网络。"""
    parser = argparse.ArgumentParser(description="公开Embedding模型下载，默认不联网。")
    parser.add_argument("--download", action="store_true", help="明确允许下载公开模型")
    args = parser.parse_args(argv)
    print("Model: " + MODEL_ID)
    print("Revision: " + MODEL_REVISION)
    if not args.download:
        print("仅显示计划，未联网。确认下载后加--download。")
        return 0
    try:
        manifest_path = MODEL_DIR / "download_manifest.json"
        if manifest_path.exists():
            verify_model_files(MODEL_DIR)
            print("PASS: 本机模型已完整，无需联网重新下载。")
            return 0
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=MODEL_ID, revision=MODEL_REVISION,
            allow_patterns=list(MODEL_FILES), local_dir=MODEL_DIR,
            token=False, max_workers=2, endpoint="https://huggingface.co",
        )
        manifest = {
            "model_id": MODEL_ID, "revision": MODEL_REVISION,
            "files": {name: file_sha256(MODEL_DIR / name) for name in MODEL_FILES},
        }
        with manifest_path.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
            file.write("\n")
        verify_model_files(MODEL_DIR)
    except (ImportError, OSError, ValueError, RuntimeError):
        # 原始下载异常可能携带代理或账号信息，不回显异常字符串。
        print("FAIL: 公开模型下载或校验失败；请检查依赖、网络和磁盘，未上传学校资料。", file=sys.stderr)
        return 1
    print("PASS: 固定版本模型已下载并记录SHA-256，后续生成向量无需联网。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
