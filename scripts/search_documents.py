"""第十天本地检索入口，不调用DeepSeek、不联网、不写提问日志。

使用说明（项目根目录PowerShell，已完成第九天）：
    .\\.venv\\Scripts\\python.exe -B scripts/search_documents.py --question "学生普通话测试需要带哪些证件？"
    .\\.venv\\Scripts\\python.exe -B scripts/search_documents.py --question "科创双选会在哪里？" --top-k 5
    不传--question时终端提示输入问题。默认返回3条，--top-k允许1至20。
    输出JSON包含相关原文、来源链接、日期、页码、偏移、排名及余弦分数。
    结果是候选材料，不是答案；学校历史通知不能直接当成当前规定。
    退出0表示成功检索，失败退出1；命令行格式错误退出2，缺模型不自动下载。
    含个人信息的提问建议交互输入，避免问题被PowerShell命令历史记录。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.embeddings import MODEL_DIR  # noqa: E402
from app.retrieval import LocalRetriever, validate_query  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """目录参数只用于本机实验，不是HTTP接口，也不接受外部模型服务配置。"""
    parser = argparse.ArgumentParser(description="本地Top-K相关片段检索，不生成答案。")
    parser.add_argument("--question", help="不传时在终端交互输入")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--chunks-dir", type=Path, default=PROJECT_ROOT / "data/chunks")
    parser.add_argument("--vectors-dir", type=Path, default=PROJECT_ROOT / "data/embeddings")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args(argv)
    try:
        question = args.question if args.question is not None else input("请输入问题：")
        question = validate_query(question, args.top_k)
        start = perf_counter()
        retriever = LocalRetriever(args.input_dir, args.chunks_dir, args.vectors_dir, args.model_dir)
        loaded = perf_counter()
        hits = retriever.search(question, args.top_k)
        result = {
            "notice": "仅为相关候选片段，不是答案；分数不是概率，不代表片段含有所需信息。",
            "requested_top_k": args.top_k, "returned_count": len(hits),
            "load_seconds": round(loaded - start, 4),
            "search_seconds": round(perf_counter() - loaded, 4),
            "results": [hit.to_dict() for hit in hits],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, EOFError):
        # 不回显原始异常或问题，避免路径、正文、终端误填的敏感信息泄露。
        print("FAIL: 请检查问题/Top-K、本机依赖、原文、片段、模型及索引；未调用外部服务。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
