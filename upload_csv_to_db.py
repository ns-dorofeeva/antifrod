# upload_csv_to_db.py
"""
Автоматическая загрузка: считывает CSV и создает или заполняет таблицу в базе данных.
Использование:
  python upload_csv_to_db.py --csv "path/to/file.csv" --table fraud_stream
"""

import os
import sys
import argparse
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

DEFAULT_CSV = os.getenv("CSV_PATH", "creditcard.csv")
DATABASE_URL = os.getenv("DATABASE_URL")


def get_engine(db_url: Optional[str]) -> Engine:
    # Подключение к внешней СУБД либо локальной базе данных SQLite
    if db_url:
        return create_engine(db_url, future=True)
    else:
        return create_engine("sqlite:///data.db", future=True)


def main(csv_path: str, table_name: str = "fraud_data", db_url: Optional[str] = None, replace: bool = True):
    engine = get_engine(db_url)

    print("Чтение CSV:", csv_path)
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print("Ошибка чтения CSV:", e)
        sys.exit(1)

    # Проверка наличия временной метки в формате UTC
    if "created_at" not in df.columns:
        df["created_at"] = pd.Timestamp.utcnow()

    print(f"Запись в БД (table={table_name}) - engine.dialect: {engine.dialect.name}")

    try:
        df.to_sql(
            table_name,
            engine,
            if_exists="replace" if replace else "append",
            index=False,
            method="multi",
            chunksize=1000
        )
    except Exception as e:
        print("Ошибка записи в БД:", e)
        sys.exit(1)

    print("Готово. Загружено строк:", len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Путь к CSV", default=DEFAULT_CSV)
    parser.add_argument("--table", help="Имя таблицы", default="fraud_data")
    parser.add_argument("--db", help="DATABASE_URL", default=DATABASE_URL)
    parser.add_argument("--replace", help="Заменить таблицу (True/False)", default="True")
    args = parser.parse_args()

    replace_flag = str(args.replace).lower() in ("1", "true", "yes")
    main(args.csv, args.table, args.db, replace_flag)