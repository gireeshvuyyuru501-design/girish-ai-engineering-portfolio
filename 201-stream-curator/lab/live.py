"""Export a read-only snapshot of an online SQLite database for local training."""
import argparse
import json
from pathlib import Path
import sqlite3

def snapshot(path):
    connection = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        rows = connection.execute("SELECT prompt,answer,quality FROM samples ORDER BY rowid DESC LIMIT 240")
        return [dict(instruction=p,output=a,quality=q) for p,a,q in rows]
    finally:
        connection.close()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("database",type=Path)
    args = p.parse_args()
    for row in snapshot(args.database):
        print(json.dumps(row))
