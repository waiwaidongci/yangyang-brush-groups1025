"""测试用的临时数据库装配。

unittest discover 会在同一进程导入多个测试模块，而 src.config.database 在首次
导入时就按当时的 DATABASE_URL 建好引擎。这里在每个测试类启动时显式释放旧引擎、
通过工厂重建并重新绑定 Session，保证不同测试类使用彼此隔离的 SQLite 文件，
且新引擎同样挂接 SQLite pragma 监听。
"""
import os
import tempfile

_TMP = tempfile.TemporaryDirectory()


def rebind_database(label: str):
    """把应用引擎与 Session 重绑定到独立临时库，返回 Session 工厂。"""
    path = os.path.join(_TMP.name, f'{label}.db')
    if os.path.exists(path):
        os.remove(path)
    os.environ['DATABASE_URL'] = f'sqlite:///{path}'
    os.environ.setdefault('JWT_SECRET', 'test-secret')

    from src.config import database as db_config
    db_config.engine.dispose()
    new_engine = db_config.make_engine(os.environ['DATABASE_URL'])
    db_config.engine = new_engine
    # Session 是模块级单例会话工厂，原地重配后所有已导入的 Session 引用都生效。
    db_config.Session.configure(bind=new_engine)

    from migrations.bootstrap import bootstrap
    bootstrap()
    return db_config.Session
