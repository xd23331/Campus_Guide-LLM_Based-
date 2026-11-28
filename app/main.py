"""校园问答FastAPI服务：文档浏览、指定材料问答与可追溯摘录式RAG问答。

使用说明：
    推荐双击根目录“启动网站.bat”，会选择空闲本机端口，服务就绪后打开首页/。
    备用：项目根目录PowerShell运行
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/start_server.py

    地址以启动窗口显示的端口为准；以下路径加在本机地址后：
    /health  健康检查，预期返回 {"status": "ok"}。
    /docs    可交互的接口文档，各选项说明见根目录“网站使用说明.md”。
    /documents  文档元信息列表。
    /documents/hitwh_222645  指定文档正文和来源。
    POST /rag/preview  仅本机预览，返回一次性快照凭证，不读取问答配置或调用外部模型。

    在启动服务的终端按 Ctrl+C 停止。
    POST /ask接收material、question、confirm_external_call，详见/docs及README。
    默认不外发，只有明确确认的有效请求才调用模型，可能产生费用。
    POST /rag/ask确认后外发；网页提供preview_token时使用已预览快照，否则兼容重新检索。
    仅展示核验原文摘录，否则保守拒答；有凭证请求最多消费一次，失效409需重新预览。
    首次浏览文档前需完成第三天解析，RAG需完成第八至十一天；没有上传功能。
    本服务尚无身份认证，仅限本机学习，不应直接对公网开放学校资料。
    第二十一天仅允许本机Host/同源浏览器请求，请求体最多128KiB；
    错误返回400/403/413，不读取模型配置或进入生成流程。
"""

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as PathParameter, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.document_store import (
    DocumentDetail,
    DocumentStoreError,
    DocumentSummary,
    StoredDocument,
    load_documents,
)
from app.llm import LLMError, LLMTimeoutError, ask
from app.llm_config import ConfigError, load_settings
from app.qa import AskRequest, AskResponse, TokenUsage
from app.rag import PreviewStore, router as rag_router
from app.request_guard import LocalRequestGuard


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(processed_dir: Path = PROCESSED_DIR) -> FastAPI:
    """创建应用；测试可传入临时资料目录，不影响20篇真实通知。

    正式启动时使用本文件末尾的app，无需传参。目录只由本地代码指定，
    接口调用者不能通过URL修改数据目录。
    """
    application = FastAPI(
        title="校园办事指南智能问答",
        description=(
            "文档浏览、指定材料问答与带原文引用校验的知识库问答。POST /ask与/rag/ask"
            "均需明确确认外发，可能产生费用；"
            "RAG仅验证引文存在，不保证相关性或完整性；尚无登录与权限管理，仅限本机学习。"
        ),
        version="0.5.1",
        responses={
            400: {"description": "非法Host或请求长度格式；问答也可能因未确认外发而返回400"},
            403: {"description": "浏览器来源非同源或跨站业务访问，未执行业务"},
            413: {"description": "写入请求体超过128KiB，未检索、未读取配置、未外发"},
        },
    )
    application.add_middleware(LocalRequestGuard)
    # 资料目录只在本机创建应用时指定，HTTP客户端不能传入目录覆盖它。
    application.state.rag_processed_dir = processed_dir
    application.state.rag_previews = PreviewStore()
    # 仅挂载专用网页目录，不暴露项目根目录、data或模型配置。
    application.mount("/assets", StaticFiles(directory=WEB_DIR), name="web-assets")

    @application.get("/", response_class=FileResponse, summary="校园问答首页", tags=["网页"])
    def home() -> FileResponse:
        """首页本身不读资料或密钥；预览和外发仅由对应接口显式处理。"""
        return FileResponse(
            WEB_DIR / "index.html", media_type="text/html",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @application.exception_handler(RequestValidationError)
    async def safe_validation_error(request: Request, error: RequestValidationError):
        """问答参数错误不回显用户输入，避免误填密钥、材料或错误JSON被回显。"""
        if request.url.path in {"/ask", "/rag/ask", "/rag/preview"}:
            return JSONResponse(
                status_code=422,
                content={"detail": "请求参数不符合要求，请检查材料、问题长度、确认字段及JSON格式。"},
            )
        # 保持第四天其他接口已有的参数错误格式不变。
        return await request_validation_exception_handler(request, error)

    def available_documents() -> list[StoredDocument]:
        """统一处理数据错误，避免向客户端暴露文件路径或异常堆栈。"""
        try:
            return load_documents(processed_dir)
        except DocumentStoreError as error:
            raise HTTPException(
                status_code=503,
                detail="文档数据暂不可用，请完成第三天处理并检查数据文件。",
            ) from error

    @application.get("/health", summary="检查服务是否正常运行", response_model=dict[str, str], tags=["服务"])
    def health_check() -> dict[str, str]:
        """只检查Web服务可响应，不代表文档、数据库或外部模型可用。"""
        return {"status": "ok"}

    @application.get(
        "/documents",
        summary="查看已导入文档列表",
        response_model=list[DocumentSummary],
        responses={503: {"description": "结构化文档缺失或损坏"}},
        tags=["文档"],
    )
    def list_documents() -> list[StoredDocument]:
        """返回编号、标题、来源和日期，不返回正文或本机路径。"""
        # response_model会过滤StoredDocument中的正文和内部字段。
        return available_documents()

    @application.get(
        "/documents/{document_id}",
        summary="按编号查看文档正文与来源",
        response_model=DocumentDetail,
        responses={
            404: {"description": "编号格式正确，但未找到该文档"},
            503: {"description": "结构化文档缺失或损坏"},
        },
        tags=["文档"],
    )
    def get_document(
        document_id: Annotated[
            str,
            PathParameter(
                min_length=1,
                max_length=128,
                pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
                description="从文档列表取得的编号，例如hitwh_222645；只允许字母、数字、下划线和连字符",
            ),
        ],
    ) -> StoredDocument:
        """Pydantic先校验编号格式，再按元信息编号查找，不按文件名查找。"""
        for document in available_documents():
            if document.document_id == document_id:
                return document
        raise HTTPException(status_code=404, detail="未找到该文档。")

    @application.post(
        "/ask",
        summary="仅根据本次提供的材料回答问题（确认后可能计费）",
        response_model=AskResponse,
        responses={
            400: {"description": "尚未明确确认外发，未调用模型"},
            422: {"description": "参数缺失、类型错误、内容为空或超长，未调用模型"},
            502: {"description": "外部模型鉴权、限流、网络或响应格式错误"},
            503: {"description": "本机模型配置不可用，未调用模型"},
            504: {"description": "模型调用超时，未重试但仍可能计费"},
        },
        tags=["问答"],
    )
    def answer_question(body: AskRequest) -> AskResponse:
        """复用第五天模型函数，不读取文档或保存聊天记录，每次请求最多调用一次。"""
        if not body.confirm_external_call:
            raise HTTPException(
                status_code=400,
                detail="尚未确认外发和可能费用。请检查材料与问题后，将confirm_external_call设为true。",
            )
        try:
            # 每次有效且已确认的请求才读配置，修改配置后无需重启服务。
            # 绝不接受客户端传来的API Key或服务地址。
            settings = load_settings()
        except ConfigError:
            raise HTTPException(
                status_code=503, detail="模型配置不可用，请在本机检查模型配置.py与API Key。"
            ) from None
        try:
            result = ask(settings, body.material, body.question)
        except LLMTimeoutError:
            raise HTTPException(
                status_code=504, detail="模型请求超时，未自动重试；本次仍可能计费，请核对服务商记录。"
            ) from None
        except LLMError:
            # 接口只输出固定提示，不返回服务商原始错误、密钥或内部堆栈。
            raise HTTPException(
                status_code=502,
                detail="模型服务调用失败，请核对账号权限、余额、限流、网络及服务配置；未自动重试。",
            ) from None
        return AskResponse(
            answer=result.answer,
            elapsed_seconds=result.elapsed_seconds,
            usage=TokenUsage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
            ),
        )

    application.include_router(rag_router)
    return application


# Uvicorn通过app.main:app加载该对象；导入时不会访问网络或改写任何资料。
app = create_app()
