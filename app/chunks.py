"""第八天离线切分：按段落/换行优先、长段落窗口拆分，不跨PDF页。

使用说明：
    不要直接运行；由 scripts/chunk_documents.py 导入并处理第三天JSON。
    默认500个Python字符、重叠80字符，不是token数量；参数可由命令行修改。
    片段文字不清理、不改写，偏移量针对第三天处理后的正文，不是原TXT字节。
    本模块不联网、不读取密钥、不做Embedding、检索或模型问答。
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.document_store import DocumentSummary, StoredDocument


class ChunkError(ValueError):
    """切分不满足约束时明确终止，不能跳过正文后宣称成功。"""


class ChunkSettings(BaseModel):
    """限制窗口与重叠，保证每次迭代都前进；长度单位为Python字符。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    chunk_size: int = Field(default=500, ge=20, le=6000)
    overlap: int = Field(default=80, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("重叠必须小于片段长度。")
        return self


class DocumentChunk(DocumentSummary):
    """保留原元信息；start含首字符、end不含末字符，均从0开始。"""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=1, description="文档内从1开始的连续片段编号")
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_number: int | None = Field(ge=1, description="PDF真实页码；TXT为null")
    page_start: int = Field(ge=0)
    page_end: int = Field(gt=0)
    document_start: int = Field(ge=0)
    document_end: int = Field(gt=0)
    text: str = Field(min_length=1)
    warnings: list[str]


class ChunkSource(BaseModel):
    """输入快照摘要，方便后续向量索引发现原文或元信息已变化。"""

    model_config = ConfigDict(extra="forbid")
    document_id: str
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunk_count: int = Field(ge=1)
    skipped_page_numbers: list[int]


class ChunkBatch(BaseModel):
    """一份确定性的切分文件；没有模型密钥、向量或任意本机路径。"""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    algorithm_version: Literal["paragraph-window-v1"] = "paragraph-window-v1"
    settings: ChunkSettings
    documents: list[ChunkSource] = Field(min_length=1)
    chunks: list[DocumentChunk] = Field(min_length=1)


def document_fingerprint(document: StoredDocument) -> str:
    """对校验后的正文、分页和元信息一起算指纹，来源变化也能被发现。"""
    content = json.dumps(
        document.model_dump(mode="json"), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def split_spans(text: str, settings: ChunkSettings) -> list[tuple[int, int]]:
    """返回原文字串的半开区间；不strip，保留中文、空行、表格制表符。

    窗口后半部有段落边界时优先在那里结束，否则找换行；没有合适边界
    就按最大长度拆分。下一片从end-overlap开始，避免切分点附近上下文丢失。
    最短前进量由overlap+1保证，防止重叠较大时死循环。
    """
    if not text.strip():
        return []
    spans = []
    start = 0
    while start < len(text):
        end = min(start + settings.chunk_size, len(text))
        if end < len(text):
            minimum = start + max(settings.chunk_size // 2, settings.overlap + 1)
            for separator in ("\n\n", "\n"):
                # 仅在窗口后半部找边界，避免短行导致大量碎片；分隔符归入当前片。
                boundary = text.rfind(separator, minimum, end)
                if boundary >= minimum:
                    end = boundary + len(separator)
                    break
        if not text[start:end].strip():
            raise ChunkError("存在超长纯空白区间，请先检查第三天处理结果。")
        spans.append((start, end))
        if end == len(text):
            break
        start = end - settings.overlap
    return spans


def build_batch(documents: list[StoredDocument], settings: ChunkSettings) -> ChunkBatch:
    """逐文档、逐页切分。空白PDF页只记真实页码，不生成伪正文或跨页片段。"""
    if not documents or len({doc.document_id for doc in documents}) != len(documents):
        raise ChunkError("输入文档为空或编号重复。")
    chunks: list[DocumentChunk] = []
    sources = []
    for document in documents:
        fingerprint = document_fingerprint(document)
        metadata = document.model_dump(include=set(DocumentSummary.model_fields))
        count, document_offset, readable_pages = 0, 0, 0
        skipped = []
        for page in document.pages:
            if not page.text.strip():
                if page.page_number is not None:
                    skipped.append(page.page_number)
                continue
            # 第三天的全文由非空页以两个换行合并；此处使用同一定位约定。
            if readable_pages:
                document_offset += 2
            readable_pages += 1
            for start, end in split_spans(page.text, settings):
                count += 1
                identity = (
                    f"paragraph-window-v1:{fingerprint}:{settings.chunk_size}:"
                    f"{settings.overlap}:{page.page_number}:{start}:{end}"
                )
                digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                chunks.append(DocumentChunk(
                    **metadata,
                    chunk_id=f"{document.document_id}_{digest}",
                    chunk_index=count, document_sha256=fingerprint,
                    page_number=page.page_number, page_start=start, page_end=end,
                    document_start=document_offset + start, document_end=document_offset + end,
                    text=page.text[start:end], warnings=list(document.warnings),
                ))
            document_offset += len(page.text)
        sources.append(ChunkSource(
            document_id=document.document_id, document_sha256=fingerprint,
            chunk_count=count, skipped_page_numbers=skipped,
        ))
    return ChunkBatch(settings=settings, documents=sources, chunks=chunks)
