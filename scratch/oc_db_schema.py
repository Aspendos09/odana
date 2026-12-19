"""List tables, columns and sessions of OpenCode's SQLite store (read-only).

Usage: oc_db_schema.py. Copies the db + WAL first so the live store is not
locked or checkpointed. Extending: pass another directory as argv[1].
"""

import os
import shutil
import sqlite3
import sys
import tempfile

src = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.local/share/opencode")
tmp = tempfile.mkdtemp(prefix="ocdb_")
for name in ("opencode.db", "opencode.db-wal"):
    path = os.path.join(src, name)
    if os.path.exists(path):
        shutil.copy(path, tmp)
db = sqlite3.connect(os.path.join(tmp, "opencode.db"))
for (table,) in db.execute("select name from sqlite_master where type='table' order by 1").fetchall():
    cols = [c[1] for c in db.execute(f'pragma table_info("{table}")')]
    count = db.execute(f'select count(*) from "{table}"').fetchone()[0]
    if count:
        print(f"{table} ({count}): {', '.join(cols)}")
shutil.rmtree(tmp)
