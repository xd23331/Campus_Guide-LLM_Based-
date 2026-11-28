"""网站启动器：第二十天补齐环境预检，选择本机空闲端口并启动FastAPI服务。

使用说明（项目根目录PowerShell）：
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/start_server.py
    双击项目根目录“启动网站.bat”也会调用本文件，并自动打开正式首页。
    默认从8002开始查找8002至8010之间的本机空闲端口；可用--port指定端口。
    --check只检查解释器、Web/向量依赖及必要文件存在，不启动服务或做推理。
    内容摘要另运行scripts/check_environment.py --deep；不会自动安装、下载或重建。
    服务在当前窗口前台运行，按Ctrl+C停止；本启动器不读取密钥、不调用模型。
"""

from __future__ import annotations

import argparse
import importlib.util
import socket
import sys
import threading
import webbrowser
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from urllib.error import URLError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.check_environment import SafeParser, inspect as inspect_environment  # noqa: E402

VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_PORT = 8002
MAX_PORT = 8010


class StartupError(RuntimeError):
    """仅本启动器构造的安全说明可原样输出，第三方异常一律不回显。"""


def port_is_available(port: int) -> bool:
    """只检测127.0.0.1监听端口，不触碰其他主机或终止既有进程。"""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("端口必须是1至65535的整数。")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def choose_port(requested: int | None = None) -> int:
    """指定端口只检查自己；未指定时从默认端口向上找第一个空闲端口。"""
    if requested is not None:
        if not port_is_available(requested):
            raise StartupError(f"端口{requested}已被占用，请用--port指定其他端口，或不传--port自动选择；不会关闭已有服务。")
        return requested
    for port in range(DEFAULT_PORT, MAX_PORT + 1):
        if port_is_available(port):
            return port
    raise StartupError(f"{DEFAULT_PORT}至{MAX_PORT}均被占用，请用--port指定其他空闲端口；不会关闭已有服务。")


def check_project() -> None:
    """共用只读环境预检；缺依赖/索引/模型给出分组提示，不读取密钥。

    不加载大型Embedding，不替代--deep的摘要校验及真实预览验收。
    本入口不自动安装、下载或修复用户数据。
    """
    result = inspect_environment(PROJECT_ROOT, Path(sys.executable))
    if not result["ok"]:
        raise StartupError("\n".join(result["errors"]))


def open_when_ready(url: str, stopped: threading.Event) -> None:
    """服务响应后才打开浏览器；仅访问本机健康接口，禁用代理且不读取配置。

    最多等待20秒，启动失败时不让浏览器停在连接失败页面。后台线程为daemon，
    不会阻止进程退出；--no-browser时完全不创建此线程。
    """
    opener = build_opener(ProxyHandler({}))
    for _ in range(40):
        if stopped.wait(0.5):
            return
        try:
            # 兼容旧/docs和新首页地址，防止结尾斜杠生成错误健康检查路径。
            base = url.removesuffix("/docs").rstrip("/")
            with opener.open(base + "/health", timeout=0.5) as response:
                ready = response.status == 200 and response.read() == b'{"status":"ok"}'
        except (OSError, URLError):
            continue
        if ready:
            if not stopped.is_set():
                try:
                    if not webbrowser.open(url):
                        print("提示：浏览器未能自动打开，请手动访问上面的地址。")
                except OSError:
                    print("提示：浏览器未能自动打开，请手动访问上面的地址。")
            return
    print("提示：未在20秒内检测到服务就绪，请检查启动窗口，或手动打开显示的地址。")


def start(port: int, open_browser: bool = True) -> int:
    """在当前进程前台启动Uvicorn，Ctrl+C直接停止服务，不遗留子服务器。

    预先占住端口再交给Uvicorn，避免检测后被其他进程抢占却打开错误网站。
    不自动重载、不关闭已有服务；再次启动会选择其他空闲端口。
    """
    check_project()
    sys.path.insert(0, str(PROJECT_ROOT))
    import uvicorn

    from app.main import app

    stopped = threading.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise StartupError("端口绑定失败：可能被其他程序刚刚占用或受系统限制，请换端口重试；未关闭任何已有服务。") from None
        sock.listen(128)
        url = f"http://127.0.0.1:{port}/"
        print(f"项目目录：{PROJECT_ROOT}", flush=True)
        print(f"网站地址：{url}", flush=True)
        print(f"接口文档：http://127.0.0.1:{port}/docs", flush=True)
        print("停止方式：在本窗口按 Ctrl+C。修改代码后须先停止再重新双击启动。", flush=True)
        if open_browser:
            threading.Thread(target=open_when_ready, args=(url, stopped), daemon=True).start()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False))
        try:
            server.run(sockets=[sock])
        except KeyboardInterrupt:
            print("\n已收到停止信号，网站已退出。")
        finally:
            stopped.set()
        return 0 if server.started else 1


def main(argv: list[str] | None = None) -> int:
    """命令行入口；错误只显示固定提示，不泄露配置内容。"""
    parser = SafeParser(description="校园办事指南智能问答网站启动器")
    parser.add_argument("--port", type=int, help="指定127.0.0.1端口；不指定时自动选择8002至8010")
    parser.add_argument("--no-browser", action="store_true", help="启动服务但不自动打开浏览器")
    parser.add_argument("--check", action="store_true", help="只检查启动条件，不启动服务")
    args = parser.parse_args(argv)
    try:
        if args.port is not None and not 1 <= args.port <= 65535:
            raise StartupError("端口须为1至65535的整数；请使用--port指定其他空闲端口。")
        check_project()
        if args.check:
            print("PASS: Python解释器、Web/向量依赖、网页、资料、索引与模型文件存在；未加载推理模型、不读取密钥。")
            print("内容校验请运行 scripts/check_environment.py --deep；预检不代表动态库、摘要或真实模型可用。")
            return 0
        port = choose_port(args.port)
        return start(port, open_browser=not args.no_browser)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        # 仅打印本启动器产生的明确错误，底层异常不回显本机环境或配置。
        if isinstance(error, StartupError):
            print(str(error), file=sys.stderr)
        print("FAIL: 无法启动网站，请查看网站使用说明.md中的安装、端口和数据检查步骤；依赖导入/动态库失败可运行pip check。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
