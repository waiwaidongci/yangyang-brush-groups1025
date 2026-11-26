from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .settings import DATABASE_URL


class Base(DeclarativeBase):
    pass


def _apply_sqlite_pragmas(connection, _):
    # 外键约束；写锁冲突时先等待而不是立刻报 locked，配合应用层重试。
    connection.execute('PRAGMA foreign_keys = ON')
    connection.execute('PRAGMA busy_timeout = 5000')


def make_engine(url: str | None = None):
    new_engine = create_engine(url or DATABASE_URL, pool_pre_ping=True)
    if new_engine.dialect.name == 'sqlite':
        event.listens_for(new_engine, 'connect')(_apply_sqlite_pragmas)
    return new_engine


engine = make_engine()
Session = sessionmaker(bind=engine)


def session_scope():
    with Session() as session:
        yield session
