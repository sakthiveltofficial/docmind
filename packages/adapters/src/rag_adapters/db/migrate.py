"""Run Alembic migrations: `python -m rag_adapters.db.migrate`."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config


def alembic_config() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    return cfg


def main() -> None:
    command.upgrade(alembic_config(), "head")


if __name__ == "__main__":
    main()
