"""第六天问答接口的数据结构，由app/main.py导入，不要直接运行。

使用说明：
    在项目根目录启动uvicorn app.main:app，然后打开 /docs 的POST /ask。
    提供自己检查过的短材料和问题；confirm_external_call默认false，不会调用模型。
    确认允许外发并接受可能的费用后，才可改为true。
    本模块只做参数/响应校验，不联网、不读取密钥、不检索学校通知。
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    """只允许明确的三个字段，密钥、服务地址等不能通过HTTP请求修改。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "material": "以下为2026年历史通知节选：\n时间：11月15日周日晚7点\n地点：语言文学学院博学楼B309现场签到",
                "question": "材料中的活动是什么时间、在哪里举行？",
                "confirm_external_call": False,
            }
        },
    )
    material: str = Field(
        strict=True, min_length=1, max_length=6000,
        description="人工检查、脱敏后的材料，最多6000个字符；不会自动读取20篇通知",
    )
    question: str = Field(
        strict=True, min_length=1, max_length=500,
        description="本次问题，最多500个字符",
    )
    confirm_external_call: bool = Field(
        default=False, strict=True,
        description="明确允许将材料和问题发给配置的外部服务，并接受可能费用；必须是布尔true",
    )

    @field_validator("material", "question")
    @classmethod
    def reject_whitespace(cls, value: str) -> str:
        """拒绝纯空白，但保留原材料换行和引文，不擅自清理或截断内容。"""
        if not value.strip():
            raise ValueError("内容不能只有空白。")
        return value


class TokenUsage(BaseModel):
    """用量缺失时返回null，不把未知用量当作零费用。"""

    prompt_tokens: int | None = Field(ge=0)
    completion_tokens: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)


class AskResponse(BaseModel):
    """不返回密钥、配置、原始响应或本机路径，不自动声称答案正确。"""

    answer: str = Field(min_length=1, description="模型原回答；依据和拒答效果需要人工核对")
    elapsed_seconds: float = Field(ge=0, description="本次外部模型调用耗时（秒），不是整个HTTP请求耗时")
    usage: TokenUsage
