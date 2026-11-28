"""第四天：读取第三天的JSON，并定义文档接口的返回结构。

使用说明：
    本模块不要直接运行，由 app/main.py 导入。
    在项目根目录执行以下命令，然后访问 /documents：
    .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --reload

    只读 data/processed 的结构化文档，不修改原文，也不访问来源网站。
    每次请求重新读取，小规模20篇资料无需缓存，更新数据后即可看到结果。
    无目录、坏JSON、重复编号或结构不完整时抛出 DocumentStoreError，
    由接口转成不含文件路径和内部异常的503响应。
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, ValidationError, model_validator


class DocumentSummary(BaseModel):
    """列表只返回元信息，不返回正文，便于先找到需要的文档编号。"""

    document_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$", description="文档唯一编号")
    title: str = Field(min_length=1, description="原通知标题")
    source_url: str | None = Field(description="原文链接；纯本地文件可为空")
    published_date: date | None = Field(description="详情页发布日期")
    publisher: str = Field(description="来源部门；原资料未填写时为空字符串")
    format: Literal["txt", "pdf"] = Field(description="原文件格式")
    status: Literal["ok", "needs_review"] = Field(description="可读状态；needs_review表示部分页需人工检查")


class DocumentPage(BaseModel):
    """保留PDF真实页码；TXT没有页码，使用null。"""

    page_number: int | None = Field(ge=1, description="PDF页码从1开始；TXT为null")
    text: str = Field(description="该页或TXT全文的文字")
    status: Literal["ok", "empty_or_needs_ocr"] = Field(description="该页文字是否可读")


class DocumentDetail(DocumentSummary):
    """详情返回正文、分页与原有警告，不暴露本机文件路径或内部校验值。"""

    text: str = Field(min_length=1, description="清理后的完整正文")
    page_count: int | None = Field(ge=1, description="PDF总页数；TXT为null")
    pages: list[DocumentPage] = Field(min_length=1, description="逐页文字及页码")
    warnings: list[str] = Field(description="图片、OCR或部分页缺失等限制")


class StoredDocument(DocumentDetail):
    """读取文件时额外校验第三天格式版本及正文长度，不将这些字段发给前端。"""

    schema_version: Literal[1]
    text_chars: int = Field(ge=1)

    @model_validator(mode="after")
    def check_content(self) -> Self:
        """检查正文与分页一致，避免损坏JSON仍被当成有效文档提供。"""
        if not self.text.strip() or self.text_chars != len(self.text):
            raise ValueError("正文为空或长度不符。")
        joined = "\n\n".join(page.text for page in self.pages if page.text.strip())
        if joined != self.text:
            raise ValueError("逐页内容与全文不一致。")
        for page in self.pages:
            if (page.status == "ok") != bool(page.text.strip()):
                raise ValueError("分页状态与文字不一致。")
        if self.status == "ok" and any(page.status != "ok" for page in self.pages):
            raise ValueError("存在空页时不能标记为全部可读。")
        if self.format == "txt":
            if self.page_count is not None or len(self.pages) != 1 or self.pages[0].page_number is not None:
                raise ValueError("TXT不能虚构页码。")
        elif self.page_count != len(self.pages) or [
            page.page_number for page in self.pages
        ] != list(range(1, len(self.pages) + 1)):
            raise ValueError("PDF页码不连续或页数不符。")
        return self


class DocumentStoreError(ValueError):
    """内部数据不可用；具体原因不直接返回给接口调用者。"""


def load_documents(processed_dir: Path) -> list[StoredDocument]:
    """读取目录中的文档JSON，排除处理报告，并检查编号唯一性。

    document_id仅用于内存中比较，不参与拼接磁盘路径，因此不能通过
    ../之类的编号读取其他本地文件。清单按文件名稳定排序。
    """
    try:
        if not processed_dir.is_dir():
            raise DocumentStoreError("结构化资料目录不存在。")
        files = sorted(
            path for path in processed_dir.glob("*.json")
            if path.name != "processing_report.json"
        )
        if not files:
            raise DocumentStoreError("结构化资料目录中没有文档。")
        documents = [
            StoredDocument.model_validate(json.loads(path.read_text(encoding="utf-8")))
            for path in files
        ]
        ids = [doc.document_id for doc in documents]
        if len(set(ids)) != len(ids):
            raise DocumentStoreError("结构化资料存在重复编号。")
        return documents
    except (OSError, ValueError, ValidationError) as error:
        raise DocumentStoreError("结构化资料缺失、损坏或格式不正确。") from error
