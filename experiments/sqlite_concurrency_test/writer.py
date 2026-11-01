import sqlite3
import time
import sys
import os

DB = os.path.join(os.path.dirname(__file__), "test.db")

conn = sqlite3.connect(DB, timeout=5.0)
conn.execute("PRAGMA journal_mode=WAL;")
conn.execute("PRAGMA synchronous=NORMAL;")
conn.execute("""CREATE TABLE IF NOT EXISTS candidates
                (id INTEGER PRIMARY KEY, ra REAL, dec REAL, status TEXT DEFAULT 'pending')""")
conn.commit()

for i in range(200):
    conn.execute("INSERT INTO candidates (ra, dec) VALUES (?, ?)", (150.0 + i * 0.001, 10.0))
    conn.commit()
    time.sleep(0.02)

print("writer done, inserted 200 rows", file=sys.stderr)
