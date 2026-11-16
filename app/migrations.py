"""Small, explicit and repeatable migrations for the agreed business boundary."""

DDL = [
    """CREATE TABLE IF NOT EXISTS tb_blog_like (
        blog_id BIGINT UNSIGNED NOT NULL, user_id BIGINT UNSIGNED NOT NULL,
        liked_at BIGINT NOT NULL, PRIMARY KEY (blog_id, user_id),
        KEY ix_blog_like_time (blog_id, liked_at, user_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_upload (
        path VARCHAR(255) NOT NULL PRIMARY KEY, user_id BIGINT UNSIGNED NOT NULL,
        status VARCHAR(16) NOT NULL DEFAULT 'uploaded',
        create_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        KEY ix_upload_user (user_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_projection_event (
        id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY, kind VARCHAR(32) NOT NULL,
        entity_id BIGINT NOT NULL, payload LONGTEXT NOT NULL,
        attempts INT NOT NULL DEFAULT 0,
        available_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
        KEY ix_projection_available (available_at, id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_schema_version (
        version VARCHAR(64) NOT NULL PRIMARY KEY,
        applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
]

UNIQUE_INDEXES = [
    ("tb_user", "uq_user_phone", "phone"),
    ("tb_follow", "uq_follow_pair", "user_id, follow_user_id"),
]


def upgrade(db, redis):
    with db.engine.connect() as conn:
        from sqlalchemy import text
        acquired = conn.execute(text("SELECT GET_LOCK('locallife-schema', 10)")).scalar()
        if acquired != 1:
            raise RuntimeError("无法取得数据库迁移锁")
        try:
            for table, index, columns in UNIQUE_INDEXES:
                duplicate = db.one(f"SELECT COUNT(*) AS n FROM {table} GROUP BY {columns} HAVING COUNT(*)>1 LIMIT 1", connection=conn)
                if duplicate:
                    raise RuntimeError(f"{table} 存在重复数据，迁移停止；未删除任何业务记录")
            for statement in DDL:
                db.execute(statement, connection=conn)
            for table, index, columns in UNIQUE_INDEXES:
                present = db.one("SELECT INDEX_NAME FROM information_schema.statistics "
                                 "WHERE table_schema=DATABASE() AND table_name=:table AND index_name=:name",
                                 {"table": table, "name": index}, conn)
                if not present:
                    db.execute(f"ALTER TABLE {table} ADD UNIQUE KEY {index} ({columns})", connection=conn)
            conn.commit()
            version = "20261115-business-boundary"
            done = db.one("SELECT version FROM tb_schema_version WHERE version=:version", {"version": version}, conn)
            if not done:
                users = {row["id"] for row in db.rows("SELECT id FROM tb_user", connection=conn)}
                # Import only known Redis relationships. Never fabricate historical voters.
                for blog in db.rows("SELECT id FROM tb_blog", connection=conn):
                    for user_id, score in redis.zrange(f"blog:liked:{blog['id']}", 0, -1, withscores=True):
                        if user_id.isdigit() and int(user_id) in users:
                            db.execute("INSERT IGNORE INTO tb_blog_like(blog_id,user_id,liked_at) VALUES (:blog,:user,:at)",
                                       {"blog": blog["id"], "user": int(user_id), "at": int(score)}, conn)
                db.execute("UPDATE tb_blog b SET liked=(SELECT COUNT(*) FROM tb_blog_like l WHERE l.blog_id=b.id)", connection=conn)
                db.execute("INSERT INTO tb_schema_version(version) VALUES (:version)", {"version": version}, conn)
            decision_version = "20261115-decision-support"
            for column in ("begin_time", "end_time"):
                found = db.one("SELECT COLUMN_NAME FROM information_schema.columns WHERE table_schema=DATABASE() "
                               "AND table_name='tb_voucher' AND column_name=:column", {"column": column}, conn)
                if not found:
                    db.execute(f"ALTER TABLE tb_voucher ADD COLUMN {column} DATETIME NULL", connection=conn)
            applied = db.one("SELECT version FROM tb_schema_version WHERE version=:version", {"version": decision_version}, conn)
            if not applied:
                legacy = db.one("SELECT TABLE_NAME FROM information_schema.tables WHERE table_schema=DATABASE() "
                                "AND table_name='tb_seckill_voucher'", connection=conn)
                if legacy:
                    # Preserve historical records, carrying only the informational window forward.
                    db.execute("UPDATE tb_voucher v JOIN tb_seckill_voucher old ON old.voucher_id=v.id "
                               "SET v.begin_time=old.begin_time,v.end_time=old.end_time "
                               "WHERE v.begin_time IS NULL AND v.end_time IS NULL", connection=conn)
                db.execute("INSERT INTO tb_schema_version(version) VALUES (:version)", {"version": decision_version}, conn)
            conn.commit()
        finally:
            conn.execute(text("SELECT RELEASE_LOCK('locallife-schema')"))


def require_schema(db):
    try:
        row = db.one("SELECT version FROM tb_schema_version WHERE version='20261115-decision-support'")
    except Exception as error:
        raise RuntimeError("请先运行 .venv\\Scripts\\python.exe scripts\\upgrade_database.py") from error
    if not row:
        raise RuntimeError("业务数据库迁移尚未完成，请运行 scripts/upgrade_database.py")
