"""第九天本地Embedding和向量持久化，不要直接执行本文件。

使用说明：
    安装requirements-embedding.txt，显式下载公开模型后运行scripts/embed_documents.py。
    复查运行scripts/verify_day9.py；载入向量不需要载入Torch或重新计算模型。
    本模块不读取DeepSeek配置、不上传材料、不训练模型、不实现检索接口。
    模型固定到仓库提交，实际推理强制本地CPU模式、不执行远程自定义代码。
    模型和依赖失败分别抛出EmbeddingError子类，供预览页面分类；旧调用仍可捕获父类。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from app.chunks import ChunkBatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
MODEL_DIR = PROJECT_ROOT / "data/models/bge-small-zh-v1.5"
DIMENSION = 512
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
MODEL_FILES = (
    "README.md", "1_Pooling/config.json", "config.json", "config_sentence_transformers.json",
    "model.safetensors", "modules.json", "sentence_bert_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)


class EmbeddingError(ValueError):
    """向外只提供安全说明，不回显原始模型异常、正文、账号或令牌。"""


class LocalModelError(EmbeddingError):
    """本地模型文件、加载或编码错误；供预览接口分类，不包含真实服务配置。"""


class VectorDependencyError(EmbeddingError):
    """本地推理依赖无法导入；与模型权重损坏分开提示。"""


def file_sha256(path: Path) -> str:
    """分块计算文件摘要，避免为大型权重文件额外占用整份内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batch_sha256(batch: ChunkBatch) -> str:
    """对片段内容、次序、元信息和切分参数共同做快照校验。"""
    content = json.dumps(
        batch.model_dump(mode="json"), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_batch(path: Path) -> ChunkBatch:
    """不修复坏数据，也不默默接受重复编号。原文定位另由第八天验收检查。"""
    try:
        batch = ChunkBatch.model_validate_json(path.read_text(encoding="utf-8"))
        if len({item.chunk_id for item in batch.chunks}) != len(batch.chunks):
            raise ValueError
        return batch
    except (OSError, ValueError):
        raise EmbeddingError("片段文件不可读、格式错误或编号重复，请先完成第八天验收。") from None


def verify_model_files(directory: Path) -> dict[str, Any]:
    """核对已下载的模型快照，缺失/变化时拒绝加载，不自动联网补文件。"""
    try:
        manifest = json.loads((directory / "download_manifest.json").read_text(encoding="utf-8"))
        if (
            manifest["model_id"] != MODEL_ID or manifest["revision"] != MODEL_REVISION
            or set(manifest["files"]) != set(MODEL_FILES)
        ):
            raise ValueError
        for name in MODEL_FILES:
            if file_sha256(directory / name) != manifest["files"][name]:
                raise ValueError
        modules = json.loads((directory / "modules.json").read_text(encoding="utf-8"))
        if [item["type"] for item in modules] != [
            "sentence_transformers.models.Transformer", "sentence_transformers.models.Pooling",
            "sentence_transformers.models.Normalize",
        ]:
            raise ValueError
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        raise LocalModelError("本机模型缺失、版本或摘要不符，请检查已确认下载的模型。") from None


class LocalEncoder:
    """只在真正生成向量时载入模型；文本过长时拒绝，不能静默截断。"""

    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        self.manifest = verify_model_files(model_dir)
        # 在导入Transformers前设置离线和禁用遥测；只允许本机已验证文件。
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            # 16GB普通笔记本使用CPU和较小批次，限制线程避免占满机器。
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            self.model = SentenceTransformer(
                str(model_dir.resolve()), device="cpu", local_files_only=True,
                trust_remote_code=False, model_kwargs={"use_safetensors": True},
            )
            self.model.eval()
            if (
                self.model.get_sentence_embedding_dimension() != DIMENSION
                or self.model.max_seq_length != 512
            ):
                raise ValueError
        except ImportError:
            raise VectorDependencyError("本地推理依赖无法导入，请检查向量化环境。") from None
        except (OSError, RuntimeError, ValueError):
            raise LocalModelError("无法加载本机模型，请检查权重和可用内存。") from None

    def encode(self, texts: list[str], batch_size: int = 8) -> tuple[np.ndarray, list[int]]:
        """文档不添加查询前缀；预检包含特殊符号的真实token数，避免丢失片段尾部。"""
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("待向量化文本不能为空。")
        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise EmbeddingError("batch_size应为1至32的整数。")
        try:
            encoded = self.model.tokenizer(
                texts, add_special_tokens=True, truncation=False, padding=False,
            )
            token_counts = [len(tokens) for tokens in encoded["input_ids"]]
            if max(token_counts) > self.model.max_seq_length:
                raise LocalModelError("存在超过模型token上限的片段，请用更小窗口重新切分，不自动截断。")
            vectors = self.model.encode(
                texts, batch_size=batch_size, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
                # 明确禁用文档prompt，避免未来模型配置默认prompt改变输入。
                prompt="",
            )
            vectors = np.asarray(vectors, dtype=np.float32)
            validate_vectors(vectors, len(texts), DIMENSION)
            return vectors, token_counts
        except EmbeddingError:
            raise
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            raise LocalModelError("本机向量计算失败，请检查依赖、文本长度和内存；未保存成功结果。") from None


def validate_vectors(vectors: np.ndarray, count: int, dimension: int = DIMENSION) -> None:
    """拒绝错行、错维度、NaN/Inf、全零和未归一化数据。"""
    if (
        vectors.dtype != np.dtype("float32") or vectors.shape != (count, dimension)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=1e-5)
    ):
        raise EmbeddingError("向量数量、维度、类型、数值或归一化校验失败。")


def save_vectors(
    directory: Path, batch: ChunkBatch, vectors: np.ndarray,
    token_counts: list[int], model_manifest: dict[str, Any],
) -> dict[str, Any]:
    """用NumPy非pickle格式保存，每行与清单中的chunk_id一一对应；非空目录拒绝覆盖。"""
    validate_vectors(vectors, len(batch.chunks))
    if len(token_counts) != len(batch.chunks) or any(type(n) is not int or not 1 <= n <= 512 for n in token_counts):
        raise EmbeddingError("token计数不完整或超过模型限制。")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise EmbeddingError("输出目录已有内容，请使用新目录，不覆盖原索引。")
    if (
        model_manifest.get("model_id") != MODEL_ID
        or model_manifest.get("revision") != MODEL_REVISION
        or not isinstance(model_manifest.get("files"), dict)
        or set(model_manifest["files"]) != set(MODEL_FILES)
    ):
        raise EmbeddingError("模型快照不匹配。")
    directory.mkdir(parents=True, exist_ok=True)
    vector_path = directory / "vectors.npy"
    # 先写向量，清单最后写入作为完成标志；中途失败留下的目录会被加载器拒绝。
    with vector_path.open("xb") as file:
        np.save(file, vectors, allow_pickle=False)
    manifest = {
        "schema_version": 1, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "dimension": DIMENSION, "dtype": "float32", "normalized": True, "device": "cpu",
        "document_prompt": "", "query_prefix": QUERY_PREFIX, "max_seq_length": 512,
        "chunk_batch_sha256": batch_sha256(batch),
        "chunk_settings": batch.settings.model_dump(),
        "chunk_algorithm_version": batch.algorithm_version,
        "chunk_ids": [chunk.chunk_id for chunk in batch.chunks],
        "token_counts": token_counts, "truncated_chunks": 0,
        "model_files_sha256": model_manifest["files"],
        "vectors_sha256": file_sha256(vector_path),
    }
    with (directory / "index.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return manifest


def load_vectors(
    directory: Path, batch: ChunkBatch, model_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """独立进程只需NumPy即可重载；模型/片段/文件不匹配时不允许混用。

    传入model_dir时额外验证本机模型文件，不会载入Torch或执行重新编码。
    np.load始终allow_pickle=False，避免把索引当作Python对象执行。
    """
    try:
        manifest = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if (
            manifest["schema_version"] != 1
            or manifest["model_id"] != MODEL_ID or manifest["model_revision"] != MODEL_REVISION
            or manifest["dimension"] != DIMENSION or manifest["dtype"] != "float32"
            or manifest["normalized"] is not True or manifest["device"] != "cpu"
            or manifest["document_prompt"] != ""
            or manifest["query_prefix"] != QUERY_PREFIX or manifest["max_seq_length"] != 512
            or manifest["truncated_chunks"] != 0
            or manifest["chunk_batch_sha256"] != batch_sha256(batch)
            or manifest["chunk_ids"] != [chunk.chunk_id for chunk in batch.chunks]
            or manifest["chunk_settings"] != batch.settings.model_dump()
            or manifest["chunk_algorithm_version"] != batch.algorithm_version
            or set(manifest["model_files_sha256"]) != set(MODEL_FILES)
            or file_sha256(directory / "vectors.npy") != manifest["vectors_sha256"]
        ):
            raise ValueError
        counts = manifest["token_counts"]
        if len(counts) != len(batch.chunks) or any(type(n) is not int or not 1 <= n <= 512 for n in counts):
            raise ValueError
        if model_dir is not None and verify_model_files(model_dir)["files"] != manifest["model_files_sha256"]:
            raise ValueError
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        validate_vectors(vectors, len(batch.chunks))
        return vectors, manifest
    except LocalModelError:
        # 模型校验失败不能在外层被重新归为索引错误。
        raise
    except (OSError, ValueError, KeyError, TypeError):
        raise EmbeddingError("向量文件损坏、缺失或与当前片段/模型不匹配，请检查后在新目录重建。") from None
