"""Create the LocalLife database; seed only when explicitly requested."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pymysql.constants import CLIENT
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from app.config import settings
from app.migrations import AGENT_STORAGE_DDL, AGENT_STORAGE_ROW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true", help="Import bundled schema and sample data into an empty database")
    parser.add_argument("--reset", action="store_true", help="Explicitly allow the seed SQL to replace existing tables")
    args = parser.parse_args()
    url = make_url(settings.database_url)
    database = url.database
    if not database or not re.fullmatch(r"[A-Za-z0-9_]+", database):
        parser.error("Invalid database name")
    engine = create_engine(url._replace(database=None), connect_args={"client_flag": CLIENT.MULTI_STATEMENTS})
    seed_lock = sha256(f"locallife-seed:{database.lower()}".encode()).hexdigest()
    try:
        with engine.connect() as connection:
            if args.seed:
                acquired = connection.exec_driver_sql("SELECT GET_LOCK(%s, 10)", (seed_lock,)).scalar()
                if acquired != 1:
                    raise SystemExit("Another seed operation is in progress.")
            connection.exec_driver_sql(f"CREATE DATABASE IF NOT EXISTS `{database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            connection.exec_driver_sql(f"USE `{database}`")
            tables = connection.exec_driver_sql("SHOW TABLES").fetchall()
            if args.seed:
                if tables and not args.reset:
                    raise SystemExit("Database already contains tables. Refusing to overwrite; --reset is required.")
                existing = {name for (name,) in tables}
                reset_storage = args.reset and bool({"tb_user", "tb_agent_storage"} & existing)
                if args.reset:
                    # Fence pre-reset rounds before the seed can reuse user IDs.
                    if reset_storage:
                        connection.exec_driver_sql(AGENT_STORAGE_DDL)
                        connection.exec_driver_sql(AGENT_STORAGE_ROW)
                        connection.exec_driver_sql(
                            "UPDATE tb_agent_storage SET epoch=epoch+1, resetting=1 WHERE id=1"
                        )
                    for table in (
                        "tb_agent_trace_step",
                        "tb_agent_trace",
                        "tb_agent_memory",
                        "tb_agent_turn",
                        "tb_agent_session",
                    ):
                        if table in existing:
                            connection.exec_driver_sql(f"DELETE FROM `{table}`")
                    connection.commit()
                raw = connection.connection.driver_connection
                with raw.cursor() as cursor:
                    cursor.execute((ROOT / "database" / "locallife.sql").read_text(encoding="utf-8"))
                    while cursor.nextset():
                        pass
                raw.commit()
                connection.commit()
                from scripts.upgrade_database import main as upgrade_database
                upgrade_database()
                if reset_storage:
                    connection.exec_driver_sql("UPDATE tb_agent_storage SET resetting=0 WHERE id=1")
                    connection.commit()
        print(f"LocalLife database ready: {database}; seed={'yes' if args.seed else 'no'}")
    finally:
        # The engine owns one physical seed connection. Disposing releases its named lock.
        engine.dispose()


if __name__ == "__main__":
    main()
