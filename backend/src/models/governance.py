from sqlalchemy import JSON, Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class GroupingModel(Base):
    """冻结的分组模型版本。artifact 内含标准化参数、权重和组中心。"""
    __tablename__ = 'grouping_models'

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    name: Mapped[str] = mapped_column(String(140))
    training_dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'))
    training_checksum: Mapped[str] = mapped_column(String(64))
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    settings: Mapped[dict] = mapped_column(JSON)
    artifact: Mapped[dict] = mapped_column(JSON)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)


class ModelEvaluation(Base):
    """同批留样上的双模型评估。快照双方工件与留样校验和，分数可按当时条件重算。"""
    __tablename__ = 'model_evaluations'

    id: Mapped[int] = mapped_column(primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    holdout_dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'))
    holdout_checksum: Mapped[str] = mapped_column(String(64))
    incumbent_version: Mapped[int] = mapped_column(Integer, index=True)
    candidate_version: Mapped[int] = mapped_column(Integer, index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    # pending / promoted / retained / superseded_baseline / failed
    status: Mapped[str] = mapped_column(String(24), index=True)
    should_switch: Mapped[bool] = mapped_column(Boolean)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    incumbent_artifact: Mapped[dict] = mapped_column(JSON)
    candidate_artifact: Mapped[dict] = mapped_column(JSON)
    promoted_model_id: Mapped[int | None] = mapped_column(ForeignKey('grouping_models.id'), nullable=True)
    reason: Mapped[str] = mapped_column(Text)
