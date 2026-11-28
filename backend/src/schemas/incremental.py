from pydantic import BaseModel, ConfigDict, Field

from src.schemas.runs import RunCreate


class IncrementalRunCreate(RunCreate):
    """分段评分运行入参与普通运行一致，尾部参数仍走统一 settings 校验。"""


class AdvanceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    max_segments: int = Field(default=1, ge=1, le=8)


class SignBatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    change_id: str = Field(min_length=1, max_length=48)
    note: str = Field(min_length=4, max_length=1000)
