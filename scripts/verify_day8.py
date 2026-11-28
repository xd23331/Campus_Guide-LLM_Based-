"""第八天独立验收：按原文偏移重建所有正文，不调用模型或读取密钥。

使用说明（项目根目录）：
    .\\.venv\\Scripts\\python.exe scripts/verify_day8.py
    自定义切分目录：
    .\\.venv\\Scripts\\python.exe scripts/verify_day8.py --chunks-dir data/chunks_400
    自定义输入同时指定 --input-dir；报告路径可用 --report 指向其他Markdown文件。

    默认只更新data/evaluation/day8_report.md，不修改原文或chunks.json。
    检查来源、字符偏移、全量重建、重叠与稳定编号；失败退出1，不写新的通过报告。
    引文是否完整包含在单一片段中单独记录，不把跨片引文覆盖说成检索成功。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.chunks import ChunkBatch, build_batch, document_fingerprint  # noqa: E402
from app.document_store import DocumentSummary, StoredDocument, load_documents  # noqa: E402


def require(condition: bool, message: str) -> None:
    """不用assert；python -O也不能跳过验收，不打印通知或敏感配置。"""
    if not condition:
        raise ValueError(message)


def validate_batch(batch: ChunkBatch, documents: list[StoredDocument]) -> dict[str, int]:
    """独立按区间与原文核对，不只依赖重新运行切分函数判断正确。"""
    source_by_id = {doc.document_id: doc for doc in documents}
    require(
        len(batch.documents) == len(source_by_id)
        and {item.document_id for item in batch.documents} == set(source_by_id),
        "输入清单不一致或文档重复。",
    )
    require(len({chunk.chunk_id for chunk in batch.chunks}) == len(batch.chunks), "片段编号重复。")
    grouped = defaultdict(list)
    for chunk in batch.chunks:
        require(chunk.document_id in source_by_id, "片段引用不存在的文档。")
        grouped[chunk.document_id].append(chunk)
    require(set(grouped) == set(source_by_id), "存在未切分的文档。")
    covered_chars = 0
    for source in batch.documents:
        document = source_by_id[source.document_id]
        fingerprint = document_fingerprint(document)
        require(source.document_sha256 == fingerprint, "原文或元信息变化，需重新生成切分。")
        chunks = grouped[source.document_id]
        require(source.chunk_count == len(chunks), "片段计数不一致。")
        require([c.chunk_index for c in chunks] == list(range(1, len(chunks) + 1)), "片段次序不连续。")
        require(
            source.skipped_page_numbers == [
                page.page_number for page in document.pages
                if not page.text.strip() and page.page_number is not None
            ], "空页记录不一致。",
        )
        metadata = document.model_dump(include=set(DocumentSummary.model_fields))
        page_chunks = defaultdict(list)
        for chunk in chunks:
            require(chunk.model_dump(include=set(DocumentSummary.model_fields)) == metadata, "来源元信息丢失。")
            require(chunk.document_sha256 == fingerprint and chunk.warnings == document.warnings, "指纹或警告丢失。")
            require(0 < len(chunk.text) <= batch.settings.chunk_size and bool(chunk.text.strip()), "片段长度异常。")
            require(
                0 <= chunk.document_start < chunk.document_end <= len(document.text)
                and document.text[chunk.document_start:chunk.document_end] == chunk.text,
                "全文定位不精确。",
            )
            page_chunks[chunk.page_number].append(chunk)
        require(
            set(page_chunks) == {page.page_number for page in document.pages if page.text.strip()},
            "PDF页码错误或TXT虚构页码。",
        )
        rebuilt_pages = []
        document_offset = 0
        for page in document.pages:
            if not page.text.strip():
                continue
            if rebuilt_pages:
                document_offset += 2
            previous_end = 0
            rebuilt = ""
            for index, chunk in enumerate(page_chunks[page.page_number]):
                start, end = chunk.page_start, chunk.page_end
                require(0 <= start < end <= len(page.text), "页内偏移越界。")
                require(page.text[start:end] == chunk.text, "片段不是原文精确子串。")
                require(
                    chunk.document_start == document_offset + start
                    and chunk.document_end == document_offset + end, "页内与全文定位不一致。",
                )
                expected_start = 0 if index == 0 else previous_end - batch.settings.overlap
                require(start == expected_start and end > previous_end, "片段存在缺口、错误重叠或顺序错误。")
                rebuilt += chunk.text[previous_end - start:]
                previous_end = end
            require(previous_end == len(page.text) and rebuilt == page.text, "去重拼接后丢字或改写。")
            rebuilt_pages.append(rebuilt)
            document_offset += len(page.text)
        require("\n\n".join(rebuilt_pages) == document.text, "合并页与全文不一致。")
        covered_chars += len(document.text)
    # 同一输入和参数应生成相同片段内容与ID；这是额外的确定性检查，而非唯一验收依据。
    require(build_batch(documents, batch.settings) == batch, "片段ID或切分结果不可复现。")
    return {"documents": len(documents), "chunks": len(batch.chunks), "covered_chars": covered_chars}


def verify(input_dir: Path, chunks_dir: Path, report_path: Path) -> dict[str, int]:
    """验收真实本地输入，记录既有评测引文是否能在单一片段找到。"""
    # 生成报告不能误写进输入/片段目录或覆盖已有其他类型资料。
    report_path = report_path.resolve()
    require(report_path.suffix.lower() == ".md", "报告必须是Markdown文件。")
    require(
        not report_path.is_relative_to(input_dir.resolve())
        and not report_path.is_relative_to(chunks_dir.resolve()), "报告不能写入输入或切分目录。",
    )
    documents = load_documents(input_dir)
    batch = ChunkBatch.model_validate_json((chunks_dir / "chunks.json").read_text(encoding="utf-8"))
    stats = validate_batch(batch, documents)
    lines = [
        "# 第八天文档切分验收", "",
        f"- 文档数：{stats['documents']}；片段数：{stats['chunks']}。",
        f"- 窗口上限：{batch.settings.chunk_size}字符；重叠：{batch.settings.overlap}字符。",
        f"- 原文覆盖：{stats['covered_chars']}字符，逐页去重拼接与处理后全文完全一致。",
        "- 来源、日期、标题、警告、真实PDF页码及TXT的null页码均核对。",
        "- 每片页内/全文偏移精确匹配；无缺口；编号唯一且可复现。",
        "- 偏移针对第三天处理后的Python字符串，不是原文件字节或PDF屏幕坐标。", "",
        "- 当前输入格式：" + "、".join(sorted({doc.format for doc in documents})) + "。",
        "- 本项目学校样本为TXT；PDF分页/空页规则另由第八天离线样本测试覆盖。", "",
        "## 文档与片段计数", "", "| 文档编号 | 片段数 |", "| --- | --- |",
    ]
    for source in batch.documents:
        lines.append(f"| {source.document_id} | {source.chunk_count} |")
    # 仅默认20篇数据关联第二天题库，自定义输入不擅自套用本校题库。
    if input_dir.resolve() == (PROJECT_ROOT / "data/processed").resolve():
        questions = json.loads((PROJECT_ROOT / "data/evaluation/questions.json").read_text(encoding="utf-8"))
        lines.extend(["", "## 有答案题引文覆盖", "", "| 题目编号 | 引文完整存在于单片 |", "| --- | --- |"])
        for question in questions["questions"]:
            if not question["answerable"]:
                continue
            texts = [c.text for c in batch.chunks if c.document_id == question["document_id"]]
            complete = all(any(quote in text for text in texts) for quote in question["evidence"])
            lines.append(f"| {question['question_id']} | {'是' if complete else '否（跨片，后续检索需评估）'} |")
        lines.append("\n引文全量覆盖由正文重建保证；单片包含率不是检索命中率或模型准确率。")
    lines.extend([
        "", "## 限制", "",
        "- 不调用模型、不生成向量、不新增检索或问答接口，不改变第一周行为。",
        "- 字符数不等于token；长表格/长段落仍可能被拆开，重叠不能保证每条语义完整。",
        "- PDF空白页记录但不生成片段，未做OCR；片段不能补全图片/附件内容。",
        "- 内容含学校资料，data继续仅本机保存，不默认公开或外发。",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第八天离线切分验收，不调用模型。")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--chunks-dir", type=Path, default=PROJECT_ROOT / "data/chunks")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "data/evaluation/day8_report.md")
    args = parser.parse_args(argv)
    try:
        stats = verify(args.input_dir, args.chunks_dir, args.report)
    except (OSError, ValueError, KeyError, TypeError):
        print("FAIL: 请检查输入、切分文件或参数；未生成新的通过报告。", file=sys.stderr)
        return 1
    print(f"PASS: {stats['documents']} documents, {stats['chunks']} chunks, {stats['covered_chars']} characters covered.")
    print("PASS: exact offsets, metadata, page numbers, overlap and deterministic IDs.")
    print("Report: 指定报告路径（默认data/evaluation/day8_report.md）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
