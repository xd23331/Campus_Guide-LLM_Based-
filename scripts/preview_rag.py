"""第十二天材料预览，全程本地，不读密钥、不调用问答模型。

使用说明（项目根目录，已完成第八至十一天）：
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/preview_rag.py --question "普通话测试要带哪些证件？"
    可用--top-k 1至8比较材料；默认3。不传--question则终端交互输入。
    直接输出/rag/ask将使用的完整材料及字符数，不写报告或日志。
    预览不等于发送授权；检查可外发和费用后，需在/docs请求中明确设置true。
    当前数据变化会导致再次请求时重新检索，预览不是固定快照令牌；不要在两步间改资料。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.rag import RagRequest, prepare_context  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """复用接口参数模型和上下文函数，预览不会导入配置内容或发起HTTP调用。"""
    parser = argparse.ArgumentParser(description="本地预览RAG外发候选，不调用问答模型。")
    parser.add_argument("--question")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        question = args.question if args.question is not None else input("请输入问题：")
        request = RagRequest(question=question, top_k=args.top_k)
        material, candidates = prepare_context(request.question, request.top_k)
    except (ImportError, OSError, ValueError, RuntimeError, EOFError):
        print("FAIL: 请检查问题、K、向量依赖、资料/模型/索引和材料预算；未外发。", file=sys.stderr)
        return 1
    print(f"Local preview: {len(candidates)} chunks; {len(material)}/6000 characters.")
    print(material)
    print("仅预览，未读取API Key、未调用问答模型；材料可能含个人信息，请检查后再决定是否外发。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
