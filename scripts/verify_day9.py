"""第九天独立进程验收：只重载文件，不载入推理模型、不重新生成向量。

使用说明（项目根目录）：
    .\\.venv\\Scripts\\python.exe -B scripts/verify_day9.py
    自定义索引用--vectors-dir，自定义片段用--chunks-dir，原文用--input-dir。
    --model-dir指定本机模型；--report指定Markdown报告。
    默认报告data/evaluation/day9_report.md；失败退出1，不写新的通过报告。
    验收核对原文来源、片段快照、模型文件、矩阵和token记录，不评估检索效果。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.document_store import load_documents  # noqa: E402
from app.embeddings import MODEL_DIR, MODEL_ID, load_batch, load_vectors  # noqa: E402
from scripts.verify_day8 import validate_batch  # noqa: E402


def verify(
    input_dir: Path, chunks_dir: Path, vectors_dir: Path,
    model_dir: Path, report: Path,
) -> dict[str, int | float]:
    """先完成所有检查，再写报告；报告不能进入受保护的数据/模型目录。"""
    report = report.resolve()
    if report.suffix.lower() != ".md" or any(
        report.is_relative_to(path.resolve())
        for path in (input_dir, chunks_dir, vectors_dir, model_dir, PROJECT_ROOT / "data/raw")
    ):
        raise ValueError("报告路径不合法。")
    batch = load_batch(chunks_dir / "chunks.json")
    validate_batch(batch, load_documents(input_dir))
    vectors, manifest = load_vectors(vectors_dir, batch, model_dir)
    norms = np.linalg.norm(vectors, axis=1)
    stats = {
        "documents": len(batch.documents), "chunks": len(batch.chunks),
        "dimension": vectors.shape[1], "min_tokens": min(manifest["token_counts"]),
        "max_tokens": max(manifest["token_counts"]),
        "min_norm": float(norms.min()), "max_norm": float(norms.max()),
        "vector_file_bytes": (vectors_dir / "vectors.npy").stat().st_size,
    }
    inference_loaded = "torch" in sys.modules or "sentence_transformers" in sys.modules
    # 本验收应在新进程中独立运行，不能用已经加载模型的进程伪称无模型重载。
    if inference_loaded:
        raise ValueError("验收进程已载入推理库，请单独运行此脚本。")
    lines = [
        "# 第九天本地向量验收", "",
        f"- 模型：{MODEL_ID}；提交：{manifest['model_revision']}。",
        f"- 文档：{stats['documents']}；片段/向量：{stats['chunks']}；维度：{stats['dimension']}。",
        "- 类型：float32；所有数值有限；每行L2归一化。",
        f"- 范数范围：{stats['min_norm']:.8f} 至 {stats['max_norm']:.8f}。",
        f"- token范围（包含特殊符号）：{stats['min_tokens']} 至 {stats['max_tokens']}；上限512；截断0。",
        f"- vectors.npy大小：{stats['vector_file_bytes']}字节。",
        "- 原文/元信息、片段顺序、完整片段快照、切分参数、模型版本及本机模型文件摘要均匹配。",
        f"- 向量文件SHA-256：{manifest['vectors_sha256']}。",
        "- 当前独立验收进程未导入Torch/Sentence Transformers，未执行编码，证明保存后可重新加载。",
        "", "## 范围与限制", "",
        "- 本报告检查本地持久化和一致性，不是检索命中率或模型回答准确率。",
        "- 文档原文不加查询前缀；未来查询需使用清单记录的同模型和query_prefix。",
        "- token记录来自生成前的不截断预检；本次加载不运行tokenizer、不重新编码。",
        "- SHA-256用于发现文件变化，不是数字签名，也不防止恶意同时替换文件和清单。",
        "- 未改变Web接口；未调用DeepSeek；未上传学校资料；未训练模型。",
        "- 失败时请看本次退出码；旧报告不代表失败后的最新状态。",
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第九天离线重载验收，无模型推理。")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--chunks-dir", type=Path, default=PROJECT_ROOT / "data/chunks")
    parser.add_argument("--vectors-dir", type=Path, default=PROJECT_ROOT / "data/embeddings")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "data/evaluation/day9_report.md")
    args = parser.parse_args(argv)
    try:
        stats = verify(args.input_dir, args.chunks_dir, args.vectors_dir, args.model_dir, args.report)
    except (OSError, ValueError, KeyError, TypeError):
        print("FAIL: 本次向量验收失败，未写新的通过报告；请检查资料、模型和索引。", file=sys.stderr)
        return 1
    print(f"PASS: {stats['chunks']} vectors, dimension {stats['dimension']}; finite, normalized, checksums matched.")
    print(f"PASS: max tokens {stats['max_tokens']} <= 512; zero truncation; reloaded without inference.")
    print("Report: 指定报告路径（默认data/evaluation/day9_report.md）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
