"""Copy an existing MySQL database to a new LocalLife database, without overwriting tables."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymysql
from pymysql.cursors import SSCursor

from app.config import settings


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9_]+", value):
        raise ValueError("Invalid database or table name")
    return "`" + value + "`"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Existing database on the configured MySQL server")
    args = parser.parse_args()
    source, target = args.source, settings.db_name
    if source == target:
        parser.error("Source and destination must differ")
    source_sql, target_sql = identifier(source), identifier(target)
    config = dict(host=settings.db_host, port=settings.db_port, user=settings.db_username,
                  password=settings.db_password, charset="utf8mb4", connect_timeout=5)
    admin = pymysql.connect(**config, autocommit=True)
    reader = writer = None
    try:
        with admin.cursor() as cursor:
            cursor.execute("SELECT TABLE_NAME FROM information_schema.tables WHERE table_schema=%s AND TABLE_TYPE='BASE TABLE' ORDER BY TABLE_NAME", (source,))
            tables = [row[0] for row in cursor.fetchall()]
            if not tables:
                raise SystemExit("Source database has no tables")
            cursor.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema=%s", (target,))
            if cursor.fetchone()[0]:
                raise SystemExit("Destination already contains tables; refusing to overwrite")
            cursor.execute("SET SESSION sql_mode=REPLACE(REPLACE(@@sql_mode, 'NO_ZERO_IN_DATE', ''), 'NO_ZERO_DATE', '')")
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {target_sql} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            for table in tables:
                cursor.execute(f"CREATE TABLE {target_sql}.{identifier(table)} LIKE {source_sql}.{identifier(table)}")
        reader = pymysql.connect(**config, database=source, cursorclass=SSCursor)
        writer = pymysql.connect(**config, database=target)
        with reader.cursor() as read_cursor, writer.cursor() as write_cursor:
            read_cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            read_cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT")
            write_cursor.execute("SET SESSION sql_mode=REPLACE(REPLACE(@@sql_mode, 'NO_ZERO_IN_DATE', ''), 'NO_ZERO_DATE', '')")
            counts = {}
            for table in tables:
                read_cursor.execute(f"SELECT * FROM {identifier(table)}")
                columns = [column[0] for column in read_cursor.description]
                slots = ",".join(["%s"] * len(columns))
                names = ",".join(identifier(column) for column in columns)
                statement = f"INSERT INTO {identifier(table)} ({names}) VALUES ({slots})"
                counts[table] = 0
                while batch := read_cursor.fetchmany(500):
                    write_cursor.executemany(statement, batch)
                    counts[table] += len(batch)
            writer.commit()
            for table, count in counts.items():
                print(f"{table}: {count} rows copied")
        print("LocalLife database copy complete. Source database unchanged.")
    except Exception:
        if writer:
            writer.rollback()
        raise
    finally:
        for connection in (reader, writer, admin):
            if connection:
                connection.close()
    from scripts.upgrade_database import main as upgrade_database
    upgrade_database()


if __name__ == "__main__":
    main()
