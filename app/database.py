"""Bound SQL queries over the existing MySQL schema; no automatic DDL."""
from contextlib import contextmanager

from sqlalchemy import create_engine, text

from app.config import settings


COLUMNS = {
    "tb_user": "phone password nick_name icon",
    "tb_user_info": "user_id city introduce fans followee gender birthday credits level",
    "tb_shop": "name type_id images area address x y avg_price sold comments score open_hours",
    "tb_blog": "shop_id user_id title images content liked comments",
    "tb_blog_comments": "user_id blog_id parent_id answer_id content liked status",
    "tb_follow": "user_id follow_user_id",
    "tb_voucher": "shop_id title sub_title rules pay_value actual_value type status begin_time end_time",
}


class Database:
    def __init__(self, *, pool_timeout=30, hide_parameters=False):
        self.engine = create_engine(settings.database_url, pool_pre_ping=True,
                                    pool_recycle=1800, pool_timeout=pool_timeout,
                                    hide_parameters=hide_parameters,
                                    connect_args={"connect_timeout": 5, "read_timeout": 10,
                                        "write_timeout": 10, "init_command": "SET SESSION innodb_lock_wait_timeout=5"})

    @contextmanager
    def transaction(self):
        with self.engine.begin() as connection:
            yield connection

    def rows(self, sql, params=None, connection=None):
        if connection is not None:
            return [dict(row) for row in connection.execute(text(sql), params or {}).mappings()]
        with self.engine.connect() as conn:
            return self.rows(sql, params, conn)

    def one(self, sql, params=None, connection=None):
        rows = self.rows(sql, params, connection)
        return rows[0] if rows else None

    def execute(self, sql, params=None, connection=None):
        if connection is not None:
            return connection.execute(text(sql), params or {}).rowcount
        with self.transaction() as conn:
            return self.execute(sql, params, conn)

    def insert(self, table, values, connection=None):
        allowed = COLUMNS[table].split()
        values = {key: value for key, value in values.items() if key in allowed and value is not None}
        if not values:
            raise ValueError("没有可写入的数据")
        columns = ", ".join(f"`{key}`" for key in values)
        placeholders = ", ".join(f":{key}" for key in values)
        statement = text(f"INSERT INTO `{table}` ({columns}) VALUES ({placeholders})")
        if connection is None:
            with self.transaction() as conn:
                return self.insert(table, values, conn)
        result = connection.execute(statement, values)
        return values.get("id", result.lastrowid)

    def update(self, table, identifier, values, key="id", connection=None):
        allowed = COLUMNS[table].split()
        if key not in ("id", "user_id", "voucher_id"):
            raise ValueError("无效主键")
        values = {k: v for k, v in values.items() if k in allowed and k != key}
        if not values:
            return 0
        assignments = ", ".join(f"`{name}` = :{name}" for name in values)
        return self.execute(f"UPDATE `{table}` SET {assignments} WHERE `{key}` = :_id",
                            {**values, "_id": identifier}, connection)

    def by_ids(self, table, identifiers):
        if table not in COLUMNS:
            raise ValueError("无效表")
        identifiers = [int(value) for value in identifiers]
        if not identifiers:
            return []
        params = {f"id{i}": value for i, value in enumerate(identifiers)}
        slots = ",".join(f":{name}" for name in params)
        rows = self.rows(f"SELECT * FROM `{table}` WHERE id IN ({slots})", params)
        indexed = {row["id"]: row for row in rows}
        return [indexed[value] for value in identifiers if value in indexed]
