"""Create the LocalLife database; seed only when explicitly requested."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pymysql.constants import CLIENT
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from app.config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true", help="Import bundled schema and sample data into an empty database")
    parser.add_argument("--reset", action="store_true", help="Explicitly allow the seed SQL to replace existing tables")
    args = parser.parse_args()
    url = make_url(settings.database_url)
    database = url.database
    if not database or not re.fullmatch(r"[A-Za-z0-9_]+", database):
        parser.error("Invalid database name")
    engine = create_engine(url.set(database=None), connect_args={"client_flag": CLIENT.MULTI_STATEMENTS})
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql(f"CREATE DATABASE IF NOT EXISTS `{database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            connection.exec_driver_sql(f"USE `{database}`")
            tables = connection.exec_driver_sql("SHOW TABLES").fetchall()
            if args.seed:
                if tables and not args.reset:
                    raise SystemExit("Database already contains tables. Refusing to overwrite; --reset is required.")
                raw = connection.connection.driver_connection
                with raw.cursor() as cursor:
                    cursor.execute((ROOT / "database" / "locallife.sql").read_text(encoding="utf-8"))
                    while cursor.nextset():
                        pass
                raw.commit()
        print(f"LocalLife database ready: {database}; seed={'yes' if args.seed else 'no'}")
    finally:
        engine.dispose()
    if args.seed:
        from scripts.upgrade_database import main as upgrade_database
        upgrade_database()


if __name__ == "__main__":
    main()
