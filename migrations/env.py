"""
Alembic migration environment.

KEY CONCEPT - Why Alembic instead of create_all()?

create_all() is fine for development but dangerous in production:
  - It never drops or modifies existing columns
  - It never knows what state the DB is in
  - It can't roll back a bad migration

Alembic solves this with:
  - Versioned migration scripts (like git commits for DB schema)
  - `alembic upgrade head`  → apply all pending migrations
  - `alembic downgrade -1`  → roll back the last migration
  - `alembic history`       → see all applied migrations

We use the SYNC psycopg2 driver here (not asyncpg) because Alembic
runs migrations synchronously as a CLI tool, not inside an async server.
"""

import os
from logging.config import fileConfig
from sqlalchemy import engine_from_config, pool
from alembic import context

# Load our app's settings and models
# Models must be imported so Alembic can detect schema changes
from app.core.config import settings
from app.models.database import Base
from app.models.document import Document, Chunk, QueryLog  # noqa: F401 — registers models

alembic_config = context.config

# Wire up Python logging from alembic.ini
if alembic_config.config_file_name is not None:
    fileConfig(alembic_config.config_file_name)

# Point Alembic at our models' metadata — enables autogenerate
target_metadata = Base.metadata

# Override the DB URL from our settings (uses sync psycopg2 for CLI migrations)
# asyncpg → postgresql+psycopg2 (sync driver)
SYNC_DATABASE_URL = settings.database_url.replace(
    "postgresql+asyncpg://", "postgresql+psycopg2://"
)
alembic_config.set_main_option("sqlalchemy.url", SYNC_DATABASE_URL)


def run_migrations_offline() -> None:
    """
    Offline mode: generate SQL scripts without connecting to DB.
    Useful for reviewing migrations before applying them.
    Run with: alembic upgrade head --sql
    """
    url = alembic_config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    Online mode: connect to DB and apply migrations directly.
    This is the normal mode when running: alembic upgrade head
    """
    connectable = engine_from_config(
        alembic_config.get_section(alembic_config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            # compare_type=True tells Alembic to detect column type changes too
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
