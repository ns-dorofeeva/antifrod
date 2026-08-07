# producer_simulator.py
"""
Имитация producer: берет исходный CSV и дозированно вставляет чанки в таблицу fraud_stream.
"""

import os, time, math
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
CSV_PATH = os.getenv("CSV_PATH", "/mnt/data/План курсовой.pdf")  # замените на ваш CSV
TABLE_NAME = os.getenv("STREAM_TABLE", "fraud_stream")
CHUNK_SIZE = int(os.getenv("PRODUCER_CHUNK_SIZE", "1000"))
SLEEP = int(os.getenv("PRODUCER_SLEEP", "10"))

if DATABASE_URL:
    engine = create_engine(DATABASE_URL)
else:
    engine = create_engine("sqlite:///data.db")

def main():
    df = pd.read_csv(CSV_PATH)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # перемешать
    n = len(df)
    parts = math.ceil(n/CHUNK_SIZE)
    print(f"Producer: total={n}, chunk={CHUNK_SIZE}, parts={parts}, sleep={SLEEP}s")
    for i in range(parts):
        start = i*CHUNK_SIZE
        end = min(n, start+CHUNK_SIZE)
        chunk = df.iloc[start:end].copy()
        if "created_at" not in chunk.columns:
            chunk["created_at"] = pd.Timestamp.utcnow()
        chunk.to_sql(TABLE_NAME, engine, if_exists="append", index=False, method="multi", chunksize=500)
        print(f"Inserted chunk {i+1}/{parts} -> {start}:{end}")
        time.sleep(SLEEP)
    print("Producer finished.")

if __name__ == "__main__":
    main()