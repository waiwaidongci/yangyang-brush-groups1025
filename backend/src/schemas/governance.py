from pydantic import BaseModel, ConfigDict, Field


class ModelFitCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=2, max_length=140)
    dataset_id: int = Field(gt=0)
    settings: dict[str, float] = Field(default_factory=dict, max_length=20)
    note: str | None = Field(default=None, max_length=500)


class GroupingModelInfo(BaseModel):
    id: int
    version: int
    name: str
    training_dataset_id: int
    training_checksum: str
    created_at: str
    is_active: bool
    settings: dict
    note: str | None
    groups: int
    weight: float
    selected_start: int
    converged: bool


class EvaluationCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    idempotency_key: str = Field(min_length=8, max_length=80)
    holdout_dataset_id: int = Field(gt=0)
    candidate_model_id: int = Field(gt=0)


class MaterialCostInfo(BaseModel):
    material: str
    bundle_count: int
    incumbent_mean: float
    candidate_mean: float
    delta: float
    outcome: str


class EvaluationInfo(BaseModel):
    id: int
    idempotency_key: str
    holdout_dataset_id: int
    holdout_checksum: str
    incumbent_version: int
    candidate_version: int
    created_at: str
    status: str
    should_switch: bool
    reason: str
    promoted_model_id: int | None
    result: dict | None
    error: str | None
