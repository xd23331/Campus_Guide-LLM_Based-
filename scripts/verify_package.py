"""只读核对交付ZIP或已解压目录的清单，不解压、不联网、不读真实配置。

使用说明（只需要Python标准库）：
    python scripts/verify_package.py --directory .
        按源码目录PACKAGE_MANIFEST.json核对发行文件，忽略后来安装的本地文件。
    python scripts/verify_package.py --archive 路径/campus-guide-client-data-PRIVATE.zip
        精确核对ZIP成员、重复条目、CRC、大小和SHA256，不提取学校正文。
    通过退出0；不通过退出1。摘要清单不是数字签名，攻击者可同时修改内容与清单。
    只使用可信来源的交付包；公开源码清单不应包含真实配置或data。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath


def check_records(manifest: dict) -> dict:
    """在读取成员前校验相对路径及记录类型；拒绝驱动器和反斜线绕过。"""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("未知清单格式")
    records = manifest.get("files")
    if not isinstance(records, dict) or not records:
        raise ValueError("空清单")
    for name, record in records.items():
        if not isinstance(name, str):
            raise ValueError("非法路径")
        path = PurePosixPath(name)
        if (path.is_absolute() or name != path.as_posix() or "\\" in name or ":" in name or not path.parts
                or ".." in path.parts or name == "PACKAGE_MANIFEST.json"):
            raise ValueError("非法路径")
        if (not isinstance(record, dict) or type(record.get("bytes")) is not int
                or record["bytes"] < 0 or not isinstance(record.get("sha256"), str)
                or len(record["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in record["sha256"])):
            raise ValueError("非法摘要")
    return records


def check_bytes(payload: bytes, record: dict) -> None:
    """只返回校验结果，错误不包含原文、文件名或配置值。"""
    if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("成员不一致")


def verify_archive(path: Path) -> int:
    """不执行extractall；先检测重复条目，再逐个核对原始字节。"""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError("ZIP损坏或重复")
        records = check_records(json.loads(archive.read("PACKAGE_MANIFEST.json")))
        if set(names) != set(records) | {"PACKAGE_MANIFEST.json"}:
            raise ValueError("ZIP多出或缺少成员")
        for name, record in records.items():
            check_bytes(archive.read(name), record)
    return len(records)


def verify_directory(root: Path) -> int:
    """只按清单读取，不遍历后来新建的配置；拒绝链接和目录联接。"""
    root = root.resolve()
    manifest_path = root / "PACKAGE_MANIFEST.json"
    if manifest_path.is_symlink() or getattr(manifest_path.lstat(), "st_file_attributes", 0) & 0x400:
        raise ValueError("不允许链接")
    records = check_records(json.loads(manifest_path.read_text(encoding="utf-8")))
    for name, record in records.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError("路径越界")
        for parent in (path, *path.parents):
            if parent == root:
                break
            if parent.is_symlink() or getattr(parent.lstat(), "st_file_attributes", 0) & 0x400:
                raise ValueError("不允许链接")
        check_bytes(path.read_bytes(), record)
    return len(records)


def main(argv: list[str] | None = None) -> int:
    """参数错误不回显可能被误填的秘密。"""
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            self.exit(2, "参数错误：请用--help查看说明，不要在参数中填写密钥。\n")

    parser = Parser(description="只读校验可信来源的交付包")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path)
    group.add_argument("--directory", type=Path)
    args = parser.parse_args(argv)
    try:
        count = verify_archive(args.archive) if args.archive else verify_directory(args.directory)
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, RuntimeError):
        print("FAIL: 包成员、路径或摘要校验失败；请停止使用并向交付者核对。", file=sys.stderr)
        return 1
    print(f"PASS: {count}个成员的大小和SHA256匹配；这不是数字签名或安全保证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
