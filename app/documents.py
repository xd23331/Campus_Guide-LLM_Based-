"""TXT、PDF 文档读取与轻量清理，供第三天处理脚本调用。

使用说明：
    本文件是可导入模块，不要直接执行。请在项目根目录运行：
    .\\.venv\\Scripts\\python.exe scripts/process_documents.py

    也可在 Python 中调用 read_document(Path("example.pdf"))。
    返回字典可直接保存为 JSON：包含标题、编号、来源、正文及逐页内容。
    TXT 使用 UTF-8（允许 BOM），PDF 使用 pypdf，不联网、不做 OCR。
    文本不足、部分 PDF 页无文字时返回需人工检查的状态；
    损坏、加密或编码错误通过 DocumentReadError 报告。
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class DocumentReadError(ValueError):
    """可预期的文档读取错误；code 用于报告和测试，不包含密码或正文。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def clean_text(text: str) -> str:
    """只规范换行和空行，不改写文字、标题、编号、缩进和表格制表符。

    CRLF/CR 转为 LF，去掉行尾普通空格，多个空行合并成一个空行。
    不做全角半角转换、不删重复句、不合并段落，避免改变政策含义。
    """
    lines: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip(" ")
        if line.strip():
            lines.append(line)
        elif lines and lines[-1] != "":
            lines.append("")
    return "\n".join(lines).rstrip("\n")


def split_notice(text: str) -> tuple[dict, str]:
    """识别第二天采集的六行头部；普通 TXT 没有该头部时整篇保留。

    只有头部六个键都匹配时才去掉头部，避免误删正文里出现的“正文：”。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    header, marker, body = text.partition("\n正文：\n")
    keys = ("标题", "文档编号", "发布日期", "来源部门", "来源链接", "采集时间")
    lines = header.split("\n")
    if not marker or len(lines) != len(keys):
        return {}, text
    if not all(line.startswith(key + "：") for key, line in zip(keys, lines)):
        return {}, text
    values = [line.split("：", 1)[1] for line in lines]
    names = ("title", "document_id", "published_date", "publisher", "source_url", "collected_at")
    return dict(zip(names, values)), body


def read_document(path: Path, metadata: dict | None = None) -> dict:
    """读取一篇文档，保留来源和真实页码；不修改输入文件。

    metadata 为第二天 manifest 的单条记录。提供时核对原文件 SHA-256，
    TXT 还核对头部中的标题、编号、来源和日期，防止来源错配。
    无元信息的本地文件使用文件名作标题、生成稳定编号，来源链接为 null。
    """
    suffix = path.suffix.lower()
    if suffix not in {".txt", ".pdf"}:
        raise DocumentReadError("unsupported_format", "只支持 TXT 和 PDF。")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise DocumentReadError("read_error", "文件不存在或无法读取。") from error
    source_hash = hashlib.sha256(raw).hexdigest()
    metadata = metadata or {}
    if metadata.get("sha256") and metadata["sha256"] != source_hash:
        raise DocumentReadError("source_changed", "原文件与来源清单的校验值不同，请先人工核对。")

    embedded: dict = {}
    warnings: list[str] = []
    if suffix == ".txt":
        try:
            decoded = raw.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise DocumentReadError("invalid_encoding", "TXT 不是 UTF-8，请另存为 UTF-8 后重试。") from error
        if "\ufffd" in decoded:
            raise DocumentReadError("replacement_character", "TXT 已包含乱码替代字符，需检查原文。")
        embedded, body = split_notice(decoded)
        if metadata:
            for key in ("title", "document_id", "source_url", "published_date"):
                if embedded.get(key) != metadata.get(key):
                    raise DocumentReadError("metadata_mismatch", "TXT 头部与来源清单不匹配。")
        pages = [{"page_number": None, "text": clean_text(body)}]
    else:
        try:
            reader = PdfReader(BytesIO(raw))
            # 不尝试猜密码或解密；本任务只支持未加密的普通 PDF。
            if reader.is_encrypted:
                raise DocumentReadError("encrypted_pdf", "PDF 已加密，请使用有权读取的未加密版本。")
            pages = [
                {"page_number": number, "text": clean_text(page.extract_text() or "")}
                for number, page in enumerate(reader.pages, start=1)
            ]
        except DocumentReadError:
            raise
        except (PdfReadError, ValueError, OSError, KeyError, TypeError) as error:
            raise DocumentReadError("invalid_pdf", "PDF 无法解析，可能已损坏或使用不支持的结构。") from error

    for page in pages:
        # 空白页和扫描页都可能没有文本，不能仅凭 extract_text 结果区分。
        page["status"] = "ok" if page["text"].strip() else "empty_or_needs_ocr"
    text = "\n\n".join(page["text"] for page in pages if page["text"].strip())
    if not text.strip():
        status = "empty" if suffix == ".txt" else "empty_or_needs_ocr"
        warnings.append("未提取到可读正文；请检查空文件、空白页或需要 OCR 的扫描图片。")
    elif any(page["status"] != "ok" for page in pages):
        status = "needs_review"
        warnings.append("部分 PDF 页无可读文字；保留其页码，需检查空白页或扫描页。")
    else:
        status = "ok"
    if suffix == ".pdf":
        warnings.append("PDF 仅提取文字层；图片文字未做 OCR，复杂表格和阅读顺序需人工复核。")
    if metadata.get("image_count", 0):
        warnings.append("来源网页含图片标签；原采集未识别二维码、图片文字，也未下载附件。")

    # 本地编号基于文件名生成，与正文内容无关，文件名不变时编号稳定。
    local_id = "local_" + hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16]
    return {
        "schema_version": 1,
        "document_id": metadata.get("document_id") or embedded.get("document_id") or local_id,
        "title": metadata.get("title") or embedded.get("title") or path.stem,
        "source_url": metadata.get("source_url") or embedded.get("source_url") or None,
        "published_date": metadata.get("published_date") or embedded.get("published_date") or None,
        "publisher": metadata.get("publisher", embedded.get("publisher", "")),
        "collected_at": embedded.get("collected_at"),
        "source_file": path.name,
        "source_sha256": source_hash,
        "format": suffix.lstrip("."),
        "status": status,
        "warnings": warnings,
        "page_count": len(pages) if suffix == ".pdf" else None,
        "pages": pages,
        "text": text,
        "text_chars": len(text),
    }
