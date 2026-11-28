"""第二十天只读环境检查：不读取密钥，不联网，不加载推理模型。

使用说明（项目根目录PowerShell）：
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/check_environment.py
        检查Python、项目解释器、依赖元数据、网页、索引与模型文件是否存在。
    ... scripts/check_environment.py --deep
        额外核对结构化原文、切分、向量与模型摘要；只导入NumPy，不做推理。
    ... scripts/check_environment.py --deep --report
        全部通过才新建data/evaluation/day20/environment_时间/保存版本及结果。
    任一必需项失败退出1；没有自动安装/下载/重建，不覆盖历史报告。

普通检查不等于动态库可用、文件内容正确或真实模型可调用；深度检查也不验证
LLM密钥、余额或回答质量。仅列固定依赖版本，不读取环境变量或调用pip freeze，
避免把本机私有安装地址、令牌或其他无关配置写进可分享的版本记录。
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# 分发名与导入名不一定相同，例如beautifulsoup4实际导入bs4。
WEB_PACKAGES = {
    "fastapi": "fastapi", "uvicorn": "uvicorn", "httpx": "httpx",
    "pydantic": "pydantic", "starlette": "starlette",
    "pypdf": "pypdf", "beautifulsoup4": "bs4",
}
VECTOR_PACKAGES = {
    "numpy": "numpy", "torch": "torch", "sentence-transformers": "sentence_transformers",
    "transformers": "transformers",
}
VERSION_PACKAGES = (*WEB_PACKAGES, *VECTOR_PACKAGES, "pip")
WEB_FILES = (
    "app/main.py", "app/request_guard.py", "app/web/index.html", "app/web/style.css", "app/web/app.js",
    "app/web/evidence.js", "app/web/document.svg",
)
INDEX_FILES = ("data/chunks/chunks.json", "data/embeddings/vectors.npy", "data/embeddings/index.json")
MODEL_BASE = "data/models/bge-small-zh-v1.5"
# 仅文件存在性清单；深度校验复用app.embeddings的权威模型/摘要契约。
MODEL_FILES = (
    "download_manifest.json", "README.md", "1_Pooling/config.json", "config.json",
    "config_sentence_transformers.json", "model.safetensors", "modules.json",
    "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt",
)


class SafeParser(argparse.ArgumentParser):
    """参数错误不回显任意输入，避免把误填的密钥打印到终端。"""

    def error(self, message: str) -> None:
        self.exit(2, "参数错误：请用--help查看选项；不要在命令参数中填写密钥。\n")


def versions() -> dict:
    """只记录固定分发版本和平台，不收集用户名、绝对路径、环境变量或安装来源。"""
    installed = {}
    for name in VERSION_PACKAGES:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None
    return {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "system": platform.system(), "machine": platform.machine(), "packages": installed,
    }


def missing_packages(packages: dict[str, str]) -> list[str]:
    """find_spec不导入大型库；缺元数据或模块都算缺失，DLL故障留给实际运行检查。"""
    missing = []
    for distribution, module in packages.items():
        try:
            present = importlib.util.find_spec(module) is not None
            importlib.metadata.version(distribution)
        except (ImportError, ValueError, importlib.metadata.PackageNotFoundError):
            present = False
        if not present:
            missing.append(distribution)
    return missing


def inspect(root: Path, interpreter: Path) -> dict:
    """返回固定修复提示，不读取资料正文或真实配置。

    正式启动缺RAG依赖/索引/模型时停止，防止把只能打开外壳误当可用问答网站。
    原有app.main仍可独立供开发使用；没有改变HTTP接口的惰性加载行为。
    """
    errors = []
    expected = root / ".venv/Scripts/python.exe"
    if sys.version_info < (3, 11):
        errors.append("Python过旧：需要Python 3.11或更新版本；本项目推荐3.12。")
    if not expected.is_file():
        errors.append("缺少.venv：先用Python 3.12执行 python -m venv .venv，再安装依赖。")
    elif interpreter.resolve() != expected.resolve():
        errors.append("解释器不匹配：请使用 .\\.venv\\Scripts\\python.exe 或双击启动网站.bat。")
    for packages, label, requirement in (
        (WEB_PACKAGES, "Web依赖", "requirements.txt"),
        (VECTOR_PACKAGES, "向量依赖", "requirements-embedding.txt"),
    ):
        missing = missing_packages(packages)
        if missing:
            errors.append(f"缺少{label}：" + "、".join(missing) + f"。按使用说明安装{requirement}，不会自动安装。")
    if any(not (root / p).is_file() for p in WEB_FILES):
        errors.append("缺少网页或业务源码：恢复app目录中的完整项目文件，不要只复制启动网站.bat。")
    processed = root / "data/processed"
    if not processed.is_dir() or not any(p.is_file() for p in processed.glob("*.json")):
        errors.append("缺少结构化资料：data/processed中需要有效JSON；先按第三天说明处理获准使用的资料。")
    if any(not (root / p).is_file() for p in INDEX_FILES):
        errors.append("缺少本地索引：需要chunks.json、vectors.npy及index.json；按第八/九天说明生成，不自动重建。")
    if any(not (root / MODEL_BASE / p).is_file() for p in MODEL_FILES):
        errors.append("缺少本地Embedding模型：按第九天说明确认下载公开模型；启动器不会联网补文件。")
    return {"ok": not errors, "errors": errors, "versions": versions()}


def deep_check(root: Path) -> dict:
    """复用已有校验，无写文件/查询编码/生成请求，不用文件存在冒充内容有效。"""
    from app.document_store import load_documents
    from app.embeddings import load_batch, load_vectors
    from scripts.verify_day8 import validate_batch

    batch = load_batch(root / "data/chunks/chunks.json")
    validate_batch(batch, load_documents(root / "data/processed"))
    vectors, _ = load_vectors(root / "data/embeddings", batch, root / MODEL_BASE)
    return {"documents": len(batch.documents), "chunks": len(batch.chunks), "dimension": vectors.shape[1]}


def save_report(result: dict) -> Path:
    """仅成功后创建新目录，历史报告不覆盖；保存的是环境，不含正文或凭证。"""
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="microseconds")
    directory = PROJECT_ROOT / "data/evaluation/day20" / ("environment_" + stamp.replace(":", "-"))
    directory.mkdir(parents=True, exist_ok=False)
    result = result | {"created_at": stamp}
    with (directory / "environment.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return directory


def main(argv: list[str] | None = None) -> int:
    """失败不输出底层异常内容，防止原文、配置和命令参数被意外回显。"""
    parser = SafeParser(description="只读本地环境预检，不读取密钥、不调用模型")
    parser.add_argument("--deep", action="store_true", help="额外核对本地数据/模型摘要，不做推理")
    parser.add_argument("--report", action="store_true", help="成功后新建本轮环境JSON记录")
    args = parser.parse_args(argv)
    try:
        result = inspect(PROJECT_ROOT, Path(sys.executable))
        if not result["ok"]:
            for error in result["errors"]:
                print("FAIL: " + error, file=sys.stderr)
            return 1
        result["data_check"] = deep_check(PROJECT_ROOT) if args.deep else None
        if args.report:
            directory = save_report(result)
            print("环境记录：" + str(directory.relative_to(PROJECT_ROOT)))
        print("PASS: Python " + result["versions"]["python"] + "；环境与必要文件存在。")
        print("深度摘要校验：" + ("通过（未做推理）。" if args.deep else "未执行，请用--deep检查。"))
        print("未读取真实配置、未启动网站、未联网；不代表动态库、密钥或模型回答效果有效。")
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError):
        print("FAIL: 环境或数据校验失败；请按使用说明检查依赖、数据、模型及目录权限，未生成新的通过记录。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
