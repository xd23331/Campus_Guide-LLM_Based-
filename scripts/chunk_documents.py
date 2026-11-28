"""第八天批量切分入口：读取结构化JSON，生成data/chunks/chunks.json。

使用说明（项目根目录PowerShell）：
    .\\.venv\\Scripts\\python.exe scripts/chunk_documents.py
    自定义参数或重新生成请指定新目录：
    .\\.venv\\Scripts\\python.exe scripts/chunk_documents.py --chunk-size 400 --overlap 60 --output-dir data/chunks_400

    默认输入data/processed；--input-dir可指定其他第三天格式的JSON目录。
    不覆盖非空目录，不修改原文；只生成片段，不联网、不调用模型、不新增接口。
    成功退出0，输入错误、参数错误或输出冲突退出1（命令行格式错误退出2）。
    重复核验已有结果请运行 scripts/verify_day8.py，不要重复生成。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.chunks import ChunkBatch, ChunkSettings, build_batch  # noqa: E402
from app.document_store import load_documents  # noqa: E402


def chunk_batch(input_dir: Path, output_dir: Path, settings: ChunkSettings) -> ChunkBatch:
    """先读完并验证输入、完成切分，再排他创建文件；失败不清理用户目录。"""
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if input_dir == output_dir or output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError("输入输出目录不能相同或相互包含。")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError("输出目录已有内容，请指定新目录，不覆盖已有资料。")
    batch = build_batch(load_documents(input_dir), settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "chunks.json").open("x", encoding="utf-8", newline="\n") as file:
        file.write(batch.model_dump_json(indent=2) + "\n")
    return batch


def main(argv: list[str] | None = None) -> int:
    """参数集中在CLI，不增加与模型密钥混合的配置文件。"""
    parser = argparse.ArgumentParser(description="第八天离线文档切分，不调用模型。")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/chunks")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args(argv)
    try:
        settings = ChunkSettings(chunk_size=args.chunk_size, overlap=args.overlap)
        batch = chunk_batch(args.input_dir, args.output_dir, settings)
    except (OSError, ValueError):
        print("FAIL: 请检查输入JSON、切分参数或输出目录；不会覆盖已有结果。", file=sys.stderr)
        return 1
    print(f"PASS: {len(batch.documents)} documents -> {len(batch.chunks)} chunks.")
    print(f"Settings: chunk_size={settings.chunk_size}, overlap={settings.overlap} characters.")
    print("Output: 指定输出目录/chunks.json；复查请运行scripts/verify_day8.py。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
