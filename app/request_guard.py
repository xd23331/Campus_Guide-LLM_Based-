"""第二十一天本机HTTP入口防护，由create_app注册，不单独运行。

使用说明：
    双击启动网站.bat，仍使用窗口显示的127.0.0.1首页地址。
    仅允许Host为127.0.0.1或localhost，浏览器Origin须与请求同源；
    命令行可不发送Origin，但这不是账号认证，仍不可对公网部署。
    POST/PUT/PATCH请求体最多128KiB，包含JSON转义与空白，超限在解析前返回413。
    第二十八天：问答JSON出现重复字段时返回422，不能由最后一个值决定外发确认。
    测试：项目根目录运行Python -m unittest discover -s tests -p test_day21.py -v。

纯ASGI实现先检查来源，再有界读取请求体，避免BaseHTTPMiddleware或JSON解析器先
缓存无界内容。不信任X-Forwarded-Host，不打印请求头、正文、路径参数或异常详情。
只减轻部分跨站/大请求风险，不提供登录、限流、慢连接防护或全面资源隔离。
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

from starlette.responses import JSONResponse


MAX_REQUEST_BYTES = 128 * 1024
LOCAL_HOST = re.compile(r"^(127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?$", re.I)
PUBLIC_NAVIGATION = {"/", "/docs", "/redoc"}
JSON_BUSINESS_PATHS = {"/ask", "/rag/ask", "/rag/preview"}


class DuplicateJSONField(ValueError):
    """只作内部分类，不携带字段名、字段值或原始请求。"""


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    """拒绝任意层级重复键，也识别JSON转义后相同的键，避免确认字段歧义。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONField("JSON字段重复。")
        result[key] = value
    return result


def authority(value: str, scheme: str) -> tuple[str, int] | None:
    """严格解析本机Host，拒绝账号、控制符、域名后缀、重复端口与非十进制端口。"""
    matched = LOCAL_HOST.fullmatch(value)
    if matched is None or scheme not in {"http", "https"}:
        return None
    port = int(matched[2]) if matched[2] else (443 if scheme == "https" else 80)
    return (matched[1].lower(), port) if 1 <= port <= 65535 else None


class LocalRequestGuard:
    """所有HTTP流量共用边界；WebSocket不支持，也不能绕过为本机认证手段。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secure_send(message):
            """错误及正常响应都加展示/缓存保护，避免全文或凭证落入浏览器缓存。"""
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                replacements = {
                    b"cache-control": b"no-store",
                    b"x-content-type-options": b"nosniff",
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                    # 不限制Swagger的现有CDN脚本；这里只禁止被第三方页面嵌入。
                    b"content-security-policy": b"frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
                }
                headers = [(k, v) for k, v in headers if k.lower() not in replacements]
                message = message | {"headers": headers + list(replacements.items())}
            await send(message)

        async def reject(code: int, text: str):
            await JSONResponse({"detail": text}, status_code=code)(scope, receive, secure_send)

        raw = scope.get("headers", [])
        def values(name: bytes) -> list[str]:
            return [value.decode("latin-1") for key, value in raw if key.lower() == name]

        scheme = scope.get("scheme", "http")
        hosts = values(b"host")
        local = authority(hosts[0], scheme) if len(hosts) == 1 else None
        if local is None:
            await reject(400, "仅允许使用启动窗口显示的127.0.0.1或localhost地址访问。")
            return
        origins = values(b"origin")
        if origins:
            try:
                origin = urlsplit(origins[0])
                origin_matches = (
                    len(origins) == 1 and origin.scheme == scheme
                    and authority(origin.netloc, origin.scheme) == local
                    and not origin.path and not origin.query and not origin.fragment
                )
            except ValueError:
                origin_matches = False
            if not origin_matches:
                await reject(403, "已阻止非同源请求，请直接打开启动窗口中的本机网站；未外发。")
                return
        # 普通外部链接可以导航到首页/文档页，但不能跨站读取资料或调用业务接口。
        if "cross-site" in values(b"sec-fetch-site") and scope.get("path") not in PUBLIC_NAVIGATION:
            await reject(403, "已阻止跨站访问业务接口，请在本机网页中操作；未外发。")
            return

        if scope.get("method") in {"POST", "PUT", "PATCH"}:
            lengths = values(b"content-length")
            if lengths and (len(lengths) != 1 or re.fullmatch(r"[0-9]{1,12}", lengths[0]) is None):
                await reject(400, "请求长度格式错误；未处理业务请求。")
                return
            if lengths and int(lengths[0]) > MAX_REQUEST_BYTES:
                await reject(413, "请求体超过128KiB，请精简JSON或材料；未检索、未读取配置、未外发。")
                return
            buffered = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                block = message.get("body", b"")
                if len(buffered) + len(block) > MAX_REQUEST_BYTES:
                    await reject(413, "请求体超过128KiB，请精简JSON或材料；未检索、未读取配置、未外发。")
                    return
                # 使用有界字节缓冲区，避免大量空分片也不断增加列表项。
                buffered.extend(block)
                if not message.get("more_body", False):
                    break
            if scope.get("path") in JSON_BUSINESS_PATHS and buffered:
                content_types = values(b"content-type")
                media_type = content_types[0].split(";", 1)[0].strip().lower() if content_types else ""
                # 与FastAPI一致：缺Content-Type时也尝试JSON；非JSON类型仍交原字段校验。
                if not media_type or (media_type.startswith("application/") and (
                    media_type == "application/json" or media_type.endswith("+json")
                )):
                    try:
                        json.loads(buffered, object_pairs_hook=unique_fields)
                    except DuplicateJSONField:
                        await reject(422, "JSON字段不能重复，请每个字段只填写一次；未检索、未读取配置、未外发。")
                        return
                    except (ValueError, UnicodeError, RecursionError):
                        # 无效编码、语法、过深嵌套仍由FastAPI原有安全参数错误处理负责。
                        # 不回显解析器异常，尤其不能打印可能包含秘密的请求片段。
                        pass
            delivered = False

            async def bounded_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(buffered), "more_body": False}
                return await receive()

            await self.app(scope, bounded_receive, secure_send)
        else:
            await self.app(scope, receive, secure_send)
