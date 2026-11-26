from sqlalchemy import inspect, text

from src.config import database as db_config
from src.models import account, dataset, governance, review, run  # noqa: F401


# 已存在的演示库可能缺少后续版本新增的列，启动时做一次幂等补齐。
_ADDED_COLUMNS = {
    'datasets': [('is_holdout', 'BOOLEAN NOT NULL DEFAULT 0')],
}

# 部分唯一索引：同一时刻至多一个现用（active）分组模型，是并发换版的数据库层防线。
_EXTRA_INDEXES = (
    'CREATE UNIQUE INDEX IF NOT EXISTS ux_grouping_models_active '
    'ON grouping_models (is_active) WHERE is_active = 1',
)


def _add_missing_columns():
    engine = db_config.engine
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table, columns in _ADDED_COLUMNS.items():
            if table not in existing_tables:
                continue
            present = {column['name'] for column in inspector.get_columns(table)}
            for name, ddl in columns:
                if name not in present:
                    connection.execute(text(f'ALTER TABLE {table} ADD COLUMN {name} {ddl}'))
        for ddl in _EXTRA_INDEXES:
            connection.execute(text(ddl))


def bootstrap():
    db_config.Base.metadata.create_all(db_config.engine)
    _add_missing_columns()
