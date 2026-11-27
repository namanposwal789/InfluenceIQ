"""
InfluenceIQ - Database Engine & Session Management
"""
import shutil
from contextlib import contextmanager
from pathlib import Path
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, scoped_session
from config import SQLALCHEMY_DATABASE_URI
from database.models import Base

# Engine with SQLite optimizations
engine = create_engine(
    SQLALCHEMY_DATABASE_URI,
    connect_args={"check_same_thread": False},
    echo=False
)

# Scoped session factory for thread-safety across Streamlit and Flask
# expire_on_commit=False: pages read ORM objects after get_db_session() commits and closes
SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
ScopedSession = scoped_session(SessionFactory)


# Bumped when stored money changes meaning. 2 = all amounts in INR (older files hold USD and are rebuilt).
DATA_VERSION = 2


def init_db():
    """Rebuild a pre-INR database, create missing tables, then add any model columns an older file lacks."""
    _rebuild_if_outdated()
    Base.metadata.create_all(bind=engine)
    _add_missing_columns()
    with engine.begin() as conn:
        conn.execute(text(f"PRAGMA user_version = {DATA_VERSION}"))


def _rebuild_if_outdated():
    """USD-era files (user_version < 2 with tables present) are copied to *.usd-backup.db, then dropped and reseeded in INR."""
    with engine.connect() as conn:
        version = conn.execute(text("PRAGMA user_version")).scalar()
    if version >= DATA_VERSION or not inspect(engine).get_table_names():
        return
    db_path = Path(engine.url.database)
    if db_path.exists():
        shutil.copy2(db_path, db_path.with_name(db_path.stem + ".usd-backup.db"))
    ScopedSession.remove()
    Base.metadata.drop_all(bind=engine)


def _add_missing_columns():
    """Lightweight forward-only migration: ALTER TABLE ADD COLUMN for new nullable/defaulted columns.
    shortcut: handles added columns only (no renames/drops); switch to Alembic if the schema grows further."""
    insp = inspect(engine)
    added = set()
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            existing = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in existing:
                    continue
                ddl = f"ALTER TABLE {table.name} ADD COLUMN {col.name} {col.type.compile(engine.dialect)}"
                default = col.default.arg if col.default is not None and not callable(col.default.arg) else None
                if default is not None:
                    ddl += f" DEFAULT {default!r}"
                conn.execute(text(ddl))
                added.add((table.name, col.name))
        if ("predictions", "total_investment") in added:
            # Legacy rows were priced on the influencer fee alone; record exactly that.
            conn.execute(text(
                "UPDATE predictions SET total_investment = est_cost, production_cost = 0, "
                "net_profit = expected_revenue - est_cost, "
                "avg_order_value = CASE WHEN expected_conversions > 0 "
                "THEN expected_revenue / expected_conversions ELSE 0 END"
            ))


@contextmanager
def get_db_session():
    """Context manager for clean session management."""
    session = ScopedSession()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

