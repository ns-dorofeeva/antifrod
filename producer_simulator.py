# producer_simulator.py
"""
Имитация поставщика данных (producer): берет исходный CSV и порциями вставляет пакеты строк в таблицу fraud_stream.
"""

import os
import time
import math
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
CSV_PATH = os.getenv("CSV_PATH", "creditcard.csv")  # путь к исходному файлу CSV с транзакциями
TABLE_NAME = os.getenv("STREAM_TABLE", "fraud_stream")
CHUNK_SIZE = int(os.getenv("PRODUCER_CHUNK_SIZE", "1000"))
SLEEP = int(os.getenv("PRODUCER_SLEEP", "10"))

if DATABASE_URL:
    engine = create_engine(DATABASE_URL)
else:
    engine = create_engine("sqlite:///data.db")

def main():
    df = pd.read_csv(CSV_PATH)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # случайное перемешивание строк
    n = len(df)
    parts = math.ceil(n / CHUNK_SIZE)
    print(f"Поставщик данных: всего={n}, размер порции={CHUNK_SIZE}, частей={parts}, пауза={SLEEP}с")
    for i in range(parts):
        start = i * CHUNK_SIZE
        end = min(n, start + CHUNK_SIZE)
        chunk = df.iloc[start:end].copy()
        if "created_at" not in chunk.columns:
            chunk["created_at"] = pd.Timestamp.utcnow()
        chunk.to_sql(TABLE_NAME, engine, if_exists="append", index=False, method="multi", chunksize=500)
        print(f"Вставлена порция {i+1}/{parts} -> {start}:{end}")
        time.sleep(SLEEP)
    print("Генерация потока завершена.")

if __name__ == "__main__":
    main()