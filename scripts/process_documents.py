"""第三天：批量读取本地 TXT/PDF，输出带来源与页码的 JSON。

使用说明：
    在项目根目录执行：
    .\\.venv\\Scripts\\python.exe scripts/process_documents.py

    默认读取 data/raw，并校验第二天 data/metadata/manifest.json，
    生成 data/processed/*.json 和 processing_report.json。
    目标目录已有内容时拒绝覆盖；复查已有输出用 scripts/verify_day3.py。

    处理自己的普通TXT/PDF可指定独立目录：
    .\\.venv\\Scripts\\python.exe scripts/process_documents.py --input-dir data/extra --output-dir data/extra_processed
    自定义输入默认不关联第二天清单，需要时显式指定 --manifest。
    全部正文可读时退出0；空文档、需OCR、部分页缺文字或读取失败时退出1，
    仍保留逐篇结果及报告供人工处理。不联网、不做OCR、不调用模型。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.documents import DocumentReadError, read_document  # noqa: E402


def process_batch(input_dir: Path, output_dir: Path, manifest_path: Path | None = None) -> dict:
    """串行处理目录第一层文件；单篇错误记入报告，不冒充处理成功。

    输出名为“原文件名.json”，因此同名TXT和PDF不会相互覆盖。
    所有输入只读；输出目录非空或放在输入目录内时直接拒绝执行。
    """
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if not input_dir.is_dir():
        raise ValueError("输入目录不存在。")
    if output_dir == input_dir or output_dir.is_relative_to(input_dir):
        raise ValueError("输出目录不能是输入目录或其子目录。")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError("目标已有内容，请使用新输出目录，避免覆盖。")
    files = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}
    )
    if not files:
        raise ValueError("输入目录中没有 TXT 或 PDF 文件。")
    metadata_by_file: dict[str, dict] = {}
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError("来源清单不是采集完成状态。")
        for item in manifest["documents"]:
            relative = Path(item["relative_path"])
            source_path = (manifest_path.resolve().parent.parent / relative).resolve()
            if source_path.parent != input_dir:
                raise ValueError("来源清单包含不属于当前输入目录的文件。")
            if source_path.name in metadata_by_file:
                raise ValueError("来源清单包含重复文件。")
            if not source_path.is_file():
                raise ValueError("来源清单中的原始文件缺失。")
            metadata_by_file[source_path.name] = item

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "processed_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "input_count": len(files),
        "ok_count": 0,
        "review_count": 0,
        "error_count": 0,
        "documents": [],
    }
    for path in files:
        result = {"source_file": path.name, "output_file": None}
        try:
            parsed = read_document(path, metadata_by_file.get(path.name))
            output_name = path.name + ".json"
            # 排他创建，不因为重跑而覆盖用户先前的解析结果。
            with (output_dir / output_name).open("x", encoding="utf-8", newline="\n") as file:
                json.dump(parsed, file, ensure_ascii=False, indent=2)
                file.write("\n")
            result.update({
                "document_id": parsed["document_id"],
                "status": parsed["status"],
                "output_file": output_name,
                "warnings": parsed["warnings"],
            })
            counter = "ok_count" if parsed["status"] == "ok" else "review_count"
            report[counter] += 1
        except DocumentReadError as error:
            result.update({"status": "error", "error_code": error.code, "message": str(error)})
            report["error_count"] += 1
        report["documents"].append(result)
        print(f"{result['status']}: {path.name}")
    report["status"] = "complete" if report["ok_count"] == len(files) else "needs_review"
    with (output_dir / "processing_report.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return report


def main() -> int:
    """处理CLI参数并返回明确退出码，避免有失败文件时仍提示全部成功。"""
    parser = argparse.ArgumentParser(description="本地 TXT/PDF 读取与轻量清理。")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()
    manifest_path = args.manifest
    if manifest_path is None and args.input_dir.resolve() == PROJECT_ROOT / "data/raw":
        manifest_path = PROJECT_ROOT / "data/metadata/manifest.json"
    try:
        report = process_batch(args.input_dir, args.output_dir, manifest_path)
    except (OSError, ValueError, KeyError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"Summary: ok={report['ok_count']}, review={report['review_count']}, error={report['error_count']}")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
