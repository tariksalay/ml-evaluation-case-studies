from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    prompt: str
    cluster: int
    traffic: int = Field(ge=1)
    thumbs_down: int = Field(ge=0)
    expected: str
    must_include: list[str] = Field(min_length=1)
    must_not_include: list[str] = []
    approved: bool = False
