"""第十天本地片段检索，不直接运行本文件。

使用说明：
    在项目根目录运行scripts/search_documents.py，或导入LocalRetriever使用。
    先完成第八、九天，安装requirements-embedding.txt；不需要API Key或Web服务。
    模型只从本机加载，查询加官方前缀后编码；复用已保存的文档向量，不重新编码正文。
    返回相关片段、余弦分数及来源，不生成答案、不判断答案是否存在、不自动下载模型。
    实例是加载时的数据快照；资料变化后须校验并重建索引、重新创建实例。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.chunks import DocumentChunk, build_batch
from app.document_store import load_documents
from app.embeddings import (
    MODEL_DIR, PROJECT_ROOT, QUERY_PREFIX, EmbeddingError, LocalEncoder,
    load_batch, load_vectors, validate_vectors,
)


def validate_query(question: str, top_k: int) -> str:
    """在读取资料、加载模型前校验；不接受bool充当整数，也不静默截断问题。"""
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        raise EmbeddingError("问题须为1至500字符的非空字符串。")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise EmbeddingError("top_k须为1至20的整数。")
    return question.strip()


def cosine_top_k(vectors: np.ndarray, query: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    """用已归一化向量的点积计算余弦，返回(原矩阵行号, 分数)。

    75行矩阵可精确全量计算，无需近似索引。稳定排序让同分片段保持原来的顺序；
    不去重同一文档的不同片段，避免丢掉含答案的另一片段。
    """
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise EmbeddingError("top_k须为1至20的整数。")
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or len(vectors) == 0:
        raise EmbeddingError("检索矩阵不能为空。")
    validate_vectors(vectors, len(vectors))
    validate_vectors(query, 1)
    # 浮点误差可能使单位向量点积略超出[-1, 1]，裁剪仅修正这种数值误差。
    scores = np.clip(vectors @ query[0], -1.0, 1.0)
    rows = np.argsort(-scores, kind="stable")[:top_k]
    return [(int(row), float(scores[row])) for row in rows]


@dataclass(frozen=True)
class SearchHit:
    """rank从1开始；score不是概率；chunk保留正文、日期、页码和精确原文偏移。"""

    rank: int
    score: float
    chunk: DocumentChunk

    def to_dict(self) -> dict:
        """JSON只包含片段的来源元信息，不含本机路径、模型配置或密钥。"""
        return {"rank": self.rank, "score": self.score, **self.chunk.model_dump(mode="json")}


class LocalRetriever:
    """加载一次索引和CPU模型，可连续检索多个问题，不保存提问或聊天历史。"""

    def __init__(
        self,
        input_dir: Path = PROJECT_ROOT / "data/processed",
        chunks_dir: Path = PROJECT_ROOT / "data/chunks",
        vectors_dir: Path = PROJECT_ROOT / "data/embeddings",
        model_dir: Path = MODEL_DIR,
    ) -> None:
        self.batch = load_batch(chunks_dir / "chunks.json")
        # 不能只看向量与片段一致：结构化原文或元信息变化也须停止使用旧结果。
        current = build_batch(load_documents(input_dir), self.batch.settings)
        if current != self.batch:
            raise EmbeddingError("当前原文与切分不一致，请先完成第八、九天验收。")
        self.vectors, manifest = load_vectors(vectors_dir, self.batch, model_dir)
        self.encoder = LocalEncoder(model_dir)
        if self.encoder.manifest["files"] != manifest["model_files_sha256"]:
            raise EmbeddingError("查询模型与文档向量模型不匹配。")
        # 实例内部使用只读矩阵，避免误改已加载的快照。
        self.vectors.setflags(write=False)

    def search(self, question: str, top_k: int = 3) -> list[SearchHit]:
        """问题只编码一次，包含前缀的真实token上限由第九天编码器预检。"""
        question = validate_query(question, top_k)
        query, _ = self.encoder.encode([QUERY_PREFIX + question], batch_size=1)
        ranked = cosine_top_k(self.vectors, query, top_k)
        return [
            SearchHit(rank, score, self.batch.chunks[row].model_copy(deep=True))
            for rank, (row, score) in enumerate(ranked, 1)
        ]
