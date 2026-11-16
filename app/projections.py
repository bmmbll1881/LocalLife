"""Persist Redis synchronization work alongside the corresponding MySQL transaction."""
import json
import logging
from pathlib import Path
from redis.exceptions import RedisError

log = logging.getLogger(__name__)


class ProjectionQueue:
    def __init__(self, db, redis, stopped=None):
        self.db, self.redis = db, redis
        self.stopped = stopped
        self.feed_script = redis.register_script((Path(__file__).parent / "lua" / "feed.lua").read_text(encoding="utf-8"))

    def add(self, kind, entity_id, payload=None, connection=None):
        from sqlalchemy import text
        if connection is None:
            with self.db.transaction() as conn:
                return self.add(kind, entity_id, payload, conn)
        result = connection.execute(text("INSERT INTO tb_projection_event(kind,entity_id,payload) VALUES (:kind,:entity,:payload)"),
                                    {"kind": kind, "entity": entity_id, "payload": json.dumps(payload or {})})
        if kind == "feed":
            payload = {**(payload or {}), "event_id": result.lastrowid}
            connection.execute(text("UPDATE tb_projection_event SET payload=:payload WHERE id=:id"),
                               {"id": result.lastrowid, "payload": json.dumps(payload)})
        return result.lastrowid

    def flush(self, limit=50):
        rows = self.db.rows("SELECT * FROM tb_projection_event WHERE kind IN ('likes','follows','shop','feed') "
                            "AND available_at<=CURRENT_TIMESTAMP(6) ORDER BY id LIMIT :limit", {"limit": limit})
        for event in rows:
            if self.stopped is not None and self.stopped.is_set():
                return
            self.deliver(event)

    def deliver(self, event):
        lock = self.redis.lock(f"locallife:projection:{event['kind']}:{event['entity_id']}", timeout=30, blocking_timeout=2)
        try:
            if not lock.acquire():
                return
            if not self.db.one("SELECT id FROM tb_projection_event WHERE id=:id", {"id": event["id"]}):
                return
            self._apply(event["kind"], event["entity_id"], json.loads(event["payload"]))
            self.db.execute("DELETE FROM tb_projection_event WHERE id=:id", {"id": event["id"]})
        except Exception:
            log.exception("Redis 同步待重试，event_id=%s", event["id"])
            self.db.execute("UPDATE tb_projection_event SET attempts=attempts+1, available_at=DATE_ADD(NOW(6), INTERVAL 5 SECOND) WHERE id=:id", {"id": event["id"]})
        finally:
            try:
                if lock.owned():
                    lock.release()
            except RedisError:
                log.warning("同步锁释放失败，等待锁自动过期", exc_info=True)

    def sync(self, event_id):
        event = self.db.one("SELECT * FROM tb_projection_event WHERE id=:id", {"id": event_id})
        if event:
            self.deliver(event)

    def _apply(self, kind, entity_id, payload):
        if kind == "likes":
            rows = self.db.rows("SELECT user_id,liked_at FROM tb_blog_like WHERE blog_id=:id", {"id": entity_id})
            with self.redis.pipeline(transaction=True) as pipe:
                pipe.delete(f"blog:liked:{entity_id}")
                if rows:
                    pipe.zadd(f"blog:liked:{entity_id}", {str(row["user_id"]): row["liked_at"] for row in rows})
                pipe.execute()
        elif kind == "follows":
            rows = self.db.rows("SELECT follow_user_id FROM tb_follow WHERE user_id=:id", {"id": entity_id})
            with self.redis.pipeline(transaction=True) as pipe:
                pipe.delete(f"follows:{entity_id}")
                if rows:
                    pipe.sadd(f"follows:{entity_id}", *(str(row["follow_user_id"]) for row in rows))
                pipe.execute()
        elif kind == "shop":
            row = self.db.one("SELECT * FROM tb_shop WHERE id=:id", {"id": entity_id})
            # Share the cache rebuild lock to prevent an old reader repopulating stale data.
            with self.redis.lock(f"lock:shop:{entity_id}", timeout=15, blocking_timeout=5):
                with self.redis.pipeline(transaction=True) as pipe:
                    pipe.delete(f"cache:shop:{entity_id}")
                    if payload.get("old_type") is not None:
                        pipe.zrem(f"shop:geo:{payload['old_type']}", str(entity_id))
                    if row:
                        pipe.geoadd(f"shop:geo:{row['type_id']}", [row["x"], row["y"], str(entity_id)])
                    pipe.execute()
        elif kind == "feed":
            self.feed_script(keys=["locallife:feed:clock", f"locallife:feed:event:{payload['event_id']}"]
                                  + [f"feed:{user_id}" for user_id in payload["recipients"]], args=[str(entity_id)])
        else:
            raise ValueError("未知 Redis 同步事件")
