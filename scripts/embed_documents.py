"""第九天：用已下载的本机模型生成向量，不联网、不调用DeepSeek。

使用说明（在项目根目录，先安装requirements-embedding.txt并显式下载模型）：
    .\\.venv\\Scripts\\python.exe -B scripts/embed_documents.py
    再生成时指定新目录，原结果不覆盖：
    .\\.venv\\Scripts\\python.exe -B scripts/embed_documents.py --output-dir data/embeddings_again

    默认核对data/processed与data/chunks/chunks.json，输出data/embeddings。
    自定义数据须同时指定--input-dir与--chunks-dir；模型可用--model-dir指定。
    失败退出1，成功退出0；资料只在本地CPU计算，缺模型时不自动下载。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.document_store import load_documents  # noqa: E402
from app.embeddings import MODEL_DIR, LocalEncoder, load_batch, save_vectors  # noqa: E402
from scripts.verify_day8 import validate_batch  # noqa: E402


def generate(
    input_dir: Path, chunks_dir: Path, output_dir: Path,
    model_dir: Path = MODEL_DIR, batch_size: int = 8,
) -> tuple[int, float]:
    """在模型加载前先检查参数与数据，避免重复生成或误写进输入/模型目录。"""
    output_dir = output_dir.resolve()
    protected = [input_dir, chunks_dir, model_dir, PROJECT_ROOT / "data/raw"]
    for source in protected:
        source = source.resolve()
        if output_dir.is_relative_to(source) or source.is_relative_to(output_dir):
            raise ValueError("输出不能与资料或模型目录相同或相互包含。")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError("输出非空，请指定新目录。")
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("批次必须是1至32的整数。")
    batch = load_batch(chunks_dir / "chunks.json")
    validate_batch(batch, load_documents(input_dir))
    start = perf_counter()
    encoder = LocalEncoder(model_dir)
    # 仅编码片段原文；标题和查询提示词不混入文档向量。
    vectors, token_counts = encoder.encode([chunk.text for chunk in batch.chunks], batch_size)
    save_vectors(output_dir, batch, vectors, token_counts, encoder.manifest)
    return len(batch.chunks), perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第九天本地离线向量化，不自动下载。")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--chunks-dir", type=Path, default=PROJECT_ROOT / "data/chunks")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/embeddings")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        count, elapsed = generate(
            args.input_dir, args.chunks_dir, args.output_dir, args.model_dir, args.batch_size,
        )
    except (OSError, ValueError):
        print("FAIL: 请检查本机模型、片段、依赖或输出目录；不会覆盖现有结果。", file=sys.stderr)
        return 1
    print(f"PASS: {count} chunks -> {count} x 512 float32 normalized vectors.")
    print(f"Local CPU generation and saving: {elapsed:.2f}s; no external model calls.")
    print("Output: 指定输出目录/vectors.npy 与 index.json；请独立运行verify_day9.py。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
