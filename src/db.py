# src/db.py
"""
Модуль взаимодействия с базой данных SQLite и внешними СУБД.
"""

from typing import Optional
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


def get_engine(db_url: Optional[str] = None) -> Engine:
    # Инициализация подключения SQLAlchemy к базе данных
    if db_url and db_url.strip():
        return create_engine(db_url.strip(), future=True)
    return create_engine("sqlite:///data.db", future=True)
