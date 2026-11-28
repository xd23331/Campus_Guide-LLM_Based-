"""初始化公开版的合成示例，不读取学校通知或问答密钥。

使用说明（在解压后的项目根目录运行，先安装依赖）：
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/prepare_demo.py
        先检查本地模型，再解析examples/notices、切分并生成data下的演示索引。
    ... scripts/prepare_demo.py --documents-only
        只解析、切分，不加载模型；供自动测试或分步准备使用。
        后续需单独运行scripts/embed_documents.py，不能直接重复初始化。
    输出目录已有内容时拒绝覆盖，退出1；不会删除、联网下载或调用问答模型。
    普通使用者应先运行download_embedding_model.py --download，再运行本脚本。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.chunks import ChunkSettings
from scripts.check_environment import SafeParser
from scripts.chunk_documents import chunk_batch
from scripts.process_documents import process_batch


def prepare(root: Path, documents_only: bool = False) -> dict:
    """先检查全部目标，避免解析完成后才发现旧向量；不自动清理失败产物。"""
    targets = [root / "data" / name for name in ("processed", "chunks", "embeddings")]
    if any(path.exists() and (not path.is_dir() or any(path.iterdir())) for path in targets):
        raise ValueError("目标已有资料；请使用全新解压目录，或先人工备份并处理旧资料。")
    if not documents_only:
        from app.embeddings import verify_model_files

        # 缺模型时在写资料前停止；下载由使用者通过独立命令明确发起。
        verify_model_files(root / "data/models/bge-small-zh-v1.5")
    report = process_batch(root / "examples/notices", targets[0])
    if report["status"] != "complete":
        raise ValueError("示例解析失败，请检查输出报告；不自动覆盖重试。")
    batch = chunk_batch(targets[0], targets[1], ChunkSettings())
    if not documents_only:
        from scripts.embed_documents import generate

        generate(targets[0], targets[1], targets[2], root / "data/models/bge-small-zh-v1.5")
    return {"documents": len(batch.documents), "chunks": len(batch.chunks), "vectors": not documents_only}


def main(argv: list[str] | None = None) -> int:
    """只输出固定错误，不回显本机路径、输入正文或配置。"""
    parser = SafeParser(description="初始化合成演示资料，不外发、不覆盖已有数据")
    parser.add_argument("--documents-only", action="store_true", help="只生成结构化资料和片段")
    args = parser.parse_args(argv)
    try:
        result = prepare(ROOT, args.documents_only)
    except (OSError, ValueError, RuntimeError, ImportError):
        print("FAIL: 请检查依赖、本地模型及输出目录；已有文件不会删除或覆盖。", file=sys.stderr)
        return 1
    print(f"PASS: {result['documents']}篇合成示例，{result['chunks']}个片段；向量生成：{result['vectors']}。")
    print("未读取问答密钥、未调用外部模型；完整准备后请运行check_environment.py --deep。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
