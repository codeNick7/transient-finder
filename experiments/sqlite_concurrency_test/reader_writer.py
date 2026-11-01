import sqlite3
import time
import sys
import os
import random

DB = os.path.join(os.path.dirname(__file__), "test.db")

errors = 0
reads = 0
approves = 0

for i in range(150):
    try:
        conn = sqlite3.connect(DB, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        cur = conn.execute("SELECT id, ra, dec, status FROM candidates WHERE status='pending' LIMIT 5")
        rows = cur.fetchall()
        reads += 1
        if rows and random.random() < 0.3:
            row_id = rows[0][0]
            conn.execute("UPDATE candidates SET status='approved' WHERE id=?", (row_id,))
            conn.commit()
            approves += 1
        conn.close()
    except sqlite3.OperationalError as e:
        errors += 1
        print(f"ERROR on iteration {i}: {e}", file=sys.stderr)
    time.sleep(0.03)

print(f"reader_writer done: reads={reads} approves={approves} errors={errors}", file=sys.stderr)
