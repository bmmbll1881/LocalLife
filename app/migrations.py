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

AGENT_VERSION = "20261121-agent-turn-storage"
MEMORY_VERSION = "20261123-agent-memory"
TRACE_VERSION = "20261203-agent-trace"
AGENT_STORAGE_DDL = """CREATE TABLE IF NOT EXISTS tb_agent_storage (
    id TINYINT UNSIGNED NOT NULL PRIMARY KEY,
    epoch BIGINT UNSIGNED NOT NULL,
    resetting BOOLEAN NOT NULL
) ENGINE=InnoDB"""
AGENT_STORAGE_ROW = "INSERT IGNORE INTO tb_agent_storage (id, epoch, resetting) VALUES (1, 0, 0)"
AGENT_DDL = [
    AGENT_STORAGE_DDL,
    """CREATE TABLE IF NOT EXISTS tb_agent_session (
        user_id BIGINT UNSIGNED NOT NULL,
        session_id VARBINARY(256) NOT NULL,
        revision BIGINT UNSIGNED NOT NULL,
        state_json LONGTEXT NOT NULL,
        expires_at DATETIME(6) NOT NULL,
        PRIMARY KEY (user_id, session_id),
        KEY ix_agent_session_expiry (expires_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_agent_turn (
        user_id BIGINT UNSIGNED NOT NULL,
        session_id VARBINARY(256) NOT NULL,
        revision BIGINT UNSIGNED NOT NULL,
        key_digest CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NULL,
        input_fingerprint CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NULL,
        result_json LONGTEXT NOT NULL,
        PRIMARY KEY (user_id, session_id, revision),
        UNIQUE KEY uq_agent_turn_key (user_id, session_id, key_digest)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_agent_memory (
        id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
        user_id BIGINT UNSIGNED NOT NULL,
        source_key CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
        kind ENUM('user_profile', 'decision_turn') NOT NULL,
        payload LONGTEXT NOT NULL,
        source_json LONGTEXT NOT NULL,
        vector_json LONGTEXT NULL,
        updated_at DATETIME(6) NOT NULL,
        expires_at DATETIME(6) NOT NULL,
        UNIQUE KEY uq_agent_memory_source (user_id, source_key),
        KEY ix_agent_memory_recent (user_id, kind, updated_at, id),
        KEY ix_agent_memory_expiry (expires_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_agent_trace (
        trace_id VARCHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL PRIMARY KEY,
        user_id BIGINT UNSIGNED NOT NULL,
        session_id VARBINARY(256) NULL,
        auth_epoch BIGINT UNSIGNED NOT NULL DEFAULT 0,
        orchestration VARCHAR(32) NOT NULL,
        status VARCHAR(32) NOT NULL,
        model VARCHAR(128) NULL,
        error_code VARCHAR(64) NULL,
        error_message TEXT NULL,
        summary_json LONGTEXT NULL,
        started_at DATETIME(6) NOT NULL,
        finished_at DATETIME(6) NULL,
        duration_ms INT UNSIGNED NULL,
        expires_at DATETIME(6) NOT NULL,
        KEY ix_agent_trace_user_session (user_id, session_id, started_at),
        KEY ix_agent_trace_expiry (expires_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS tb_agent_trace_step (
        id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
        trace_id VARCHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
        step_id VARCHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
        parent_step_id VARCHAR(64) CHARACTER SET ascii COLLATE ascii_bin NULL,
        seq INT UNSIGNED NOT NULL,
        kind VARCHAR(32) NOT NULL,
        agent_id VARCHAR(64) NOT NULL,
        name VARCHAR(128) NOT NULL,
        status VARCHAR(32) NOT NULL,
        attempt SMALLINT UNSIGNED NOT NULL DEFAULT 1,
        retries SMALLINT UNSIGNED NOT NULL DEFAULT 0,
        error_code VARCHAR(64) NULL,
        error_message TEXT NULL,
        input_json LONGTEXT NULL,
        output_json LONGTEXT NULL,
        metrics_json LONGTEXT NULL,
        started_at DATETIME(6) NOT NULL,
        finished_at DATETIME(6) NULL,
        duration_ms INT UNSIGNED NULL,
        UNIQUE KEY uq_agent_trace_step_id (trace_id, step_id),
        KEY ix_agent_trace_step_seq (trace_id, seq),
        KEY ix_agent_trace_step_parent (trace_id, parent_step_id)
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
            for statement in AGENT_DDL:
                db.execute(statement, connection=conn)
            db.execute(AGENT_STORAGE_ROW, connection=conn)
            # CREATE TABLE LIKE (used by the database copy script) omits foreign keys.
            foreign_key = db.one(
                "SELECT CONSTRAINT_NAME FROM information_schema.referential_constraints "
                "WHERE constraint_schema=DATABASE() AND table_name='tb_agent_turn' "
                "AND constraint_name='fk_agent_turn_session'", connection=conn,
            )
            if not foreign_key:
                db.execute(
                    "ALTER TABLE tb_agent_turn ADD CONSTRAINT fk_agent_turn_session "
                    "FOREIGN KEY (user_id, session_id) REFERENCES tb_agent_session (user_id, session_id) "
                    "ON DELETE CASCADE", connection=conn,
                )
            trace_fk = db.one(
                "SELECT CONSTRAINT_NAME FROM information_schema.referential_constraints "
                "WHERE constraint_schema=DATABASE() AND table_name='tb_agent_trace_step' "
                "AND constraint_name='fk_agent_trace_step_trace'", connection=conn,
            )
            if not trace_fk:
                db.execute(
                    "ALTER TABLE tb_agent_trace_step ADD CONSTRAINT fk_agent_trace_step_trace "
                    "FOREIGN KEY (trace_id) REFERENCES tb_agent_trace (trace_id) "
                    "ON DELETE CASCADE", connection=conn,
                )
            db.execute("INSERT IGNORE INTO tb_schema_version(version) VALUES (:version)",
                       {"version": AGENT_VERSION}, conn)
            db.execute("INSERT IGNORE INTO tb_schema_version(version) VALUES (:version)",
                       {"version": MEMORY_VERSION}, conn)
            db.execute("INSERT IGNORE INTO tb_schema_version(version) VALUES (:version)",
                       {"version": TRACE_VERSION}, conn)
            conn.commit()
        finally:
            conn.execute(text("SELECT RELEASE_LOCK('locallife-schema')"))


def require_schema(db):
    try:
        row = db.one("SELECT COUNT(*) AS n FROM tb_schema_version "
                     "WHERE version IN ('20261115-decision-support', :agent, :memory, :trace)",
                     {"agent": AGENT_VERSION, "memory": MEMORY_VERSION, "trace": TRACE_VERSION})
    except Exception as error:
        raise RuntimeError("请先运行 .venv\\Scripts\\python.exe scripts\\upgrade_database.py") from error
    if row["n"] != 4:
        raise RuntimeError("业务数据库迁移尚未完成，请运行 scripts/upgrade_database.py")
