"""读取独立的模型配置，供第五天脚本及第六天接口导入；不要直接执行本文件。

使用说明：
    修改项目根目录的“模型配置.py”，然后重新运行 scripts/test_llm.py。
    同名配置优先使用文件中的非空值，其次使用进程环境变量。
    使用标准库ast解析普通赋值，不执行配置中的代码，也不生成密钥文件的pyc。
    不再读取旧的.env文件；本模块不联网、不验证密钥有效性。
    可通过 load_settings(config_path=..., environ=...) 为离线测试注入配置。
    第六天每次已确认的POST /ask请求也会重新读取，无需重启服务。
"""

from __future__ import annotations

import ast
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "模型配置.py"
CONFIG_NAMES = {
    "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY",
    "LLM_TIMEOUT_SECONDS", "LLM_MAX_TOKENS",
}


class ConfigError(ValueError):
    """只保存安全的提示，不把用户填写的配置内容放进异常。"""


def read_python_config(config_path: Path) -> dict[str, str | int | float]:
    """只读取六个配置的字面量赋值，不使用import、exec或eval执行用户文件。"""
    try:
        # 不导入模块，确保每次读取最新内容；UTF-8-sig同时兼容Windows的BOM。
        content = config_path.read_text(encoding="utf-8-sig") if config_path.exists() else ""
        tree = ast.parse(content)
    except (OSError, UnicodeError, SyntaxError, ValueError):
        # SyntaxError可能携带写着密钥的源代码行，禁止原样输出异常或回溯。
        raise ConfigError("无法读取模型配置.py，请检查UTF-8编码、英文引号和赋值语法。") from None
    values: dict[str, str | int | float] = {}
    for index, node in enumerate(tree.body):
        # 允许文件顶部的使用说明文档字符串，注释本身不会进入AST。
        if index == 0 and isinstance(node, ast.Expr) and isinstance(
            node.value, ast.Constant
        ) and isinstance(node.value.value, str):
            continue
        if not (
            isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in CONFIG_NAMES
        ):
            raise ConfigError("模型配置.py只支持六个指定配置的普通赋值，请参考配置示例。")
        name = node.targets[0].id
        if name in values:
            raise ConfigError("模型配置.py存在重复配置，每一项只能赋值一次。")
        try:
            # literal_eval只接受字面量，不执行函数调用、导入或拼接表达式。
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError):
            raise ConfigError("模型配置.py的值只能填写字符串或数字，不要使用表达式。") from None
        if type(value) not in {str, int, float}:
            raise ConfigError("模型配置.py的值只能填写字符串或数字。")
        if name not in {"LLM_TIMEOUT_SECONDS", "LLM_MAX_TOKENS"} and not isinstance(value, str):
            raise ConfigError("服务、地址、模型和密钥必须写在英文引号内。")
        values[name] = value
    return values


@dataclass(frozen=True)
class LLMSettings:
    """一次运行的配置快照；repr也不显示密钥，避免调试时误泄露。"""

    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 60
    max_tokens: int = 512


def load_settings(
    config_path: Path = CONFIG_PATH,
    environ: Mapping[str, str] | None = None,
    *,
    require_key: bool = True,
) -> LLMSettings:
    """读取、合并并校验配置。检查模式允许密钥为空，调用模式则拒绝。"""
    environment = os.environ if environ is None else environ
    values = read_python_config(config_path)

    def read(name: str, default: str = "") -> str:
        """文件中非空值优先，确保改本机文件即可覆盖旧的同名环境变量。"""
        value = values.get(name)
        # 数字0必须进入范围校验，不能因其布尔值为False而悄悄改用默认值。
        if value is not None and str(value).strip():
            return str(value).strip()
        return (environment.get(name) or default).strip()

    provider = read("LLM_PROVIDER", "deepseek")
    base_url = read("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = read("LLM_MODEL", "deepseek-flash")
    api_key = read("LLM_API_KEY")
    if provider not in {"deepseek", "openai-compatible"}:
        raise ConfigError("LLM_PROVIDER只能填写deepseek或openai-compatible。")
    try:
        address = urlsplit(base_url)
        # HTTPS保护传输；禁止凭据、查询串和片段进入地址，避免密钥混进URL。
        valid_address = (
            address.scheme == "https" and bool(address.hostname)
            and address.username is None and address.password is None
            and not address.query and not address.fragment
            and not any(char.isspace() or ord(char) < 32 for char in base_url)
            and address.port != 0
        )
    except ValueError:
        valid_address = False
    if not valid_address:
        raise ConfigError("LLM_BASE_URL需为不含账号、密码、查询串的HTTPS服务根地址。")
    if base_url.endswith("/chat/completions"):
        raise ConfigError("LLM_BASE_URL只填服务根地址，不要添加/chat/completions。")
    if provider == "deepseek" and base_url not in {
        "https://api.deepseek.com", "https://api.deepseek.com/v1"
    }:
        raise ConfigError("deepseek仅允许官方地址；使用其他服务请改为openai-compatible。")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,199}", model):
        raise ConfigError("LLM_MODEL应填写服务商文档中的API模型标识，不要填写显示名称。")
    if provider == "deepseek" and model.lower() == "deepseek-v4.1-flash":
        raise ConfigError("DeepSeek-V4.1-Flash的官方API标识为deepseek-flash。")
    if api_key and (not api_key.isascii() or any(char.isspace() for char in api_key)):
        raise ConfigError("LLM_API_KEY格式异常，请在本机核对，不要把密钥发送到聊天。")
    if require_key and not api_key:
        raise ConfigError("尚未配置LLM_API_KEY，请在本机模型配置文件或环境变量中填写。")
    try:
        timeout = float(read("LLM_TIMEOUT_SECONDS", "60"))
        max_tokens = int(read("LLM_MAX_TOKENS", "512"))
    except ValueError:
        raise ConfigError("超时应为数字，输出token上限应为整数。") from None
    if not math.isfinite(timeout) or not 1 <= timeout <= 300:
        raise ConfigError("LLM_TIMEOUT_SECONDS应在1至300秒之间。")
    if not 1 <= max_tokens <= 4096:
        raise ConfigError("LLM_MAX_TOKENS应在1至4096之间。")
    return LLMSettings(provider, base_url, model, api_key, timeout, max_tokens)
