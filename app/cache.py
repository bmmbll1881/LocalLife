"""Redis cache with cold reads, negative caching and locked stale refresh."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import logging
import time

log = logging.getLogger(__name__)


class ShopCache:
    def __init__(self, db, redis):
        self.db = db
        self.redis = redis
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="locallife-cache")

    def _load(self, shop_id):
        row = self.db.one("SELECT * FROM tb_shop WHERE id=:id", {"id": shop_id})
        key = f"cache:shop:{shop_id}"
        if row is None:
            self.redis.set(key, "", ex=120)
        else:
            # Snake case inside the cache, camel case only at the HTTP boundary.
            encoded = json.dumps(row, default=lambda value: value.isoformat() if isinstance(value, datetime) else float(value))
            self.redis.set(key, json.dumps({"data": json.loads(encoded), "expires": time.time() + 30}))
        return row

    def get(self, shop_id):
        raw = self.redis.get(f"cache:shop:{shop_id}")
        if raw is None:
            lock = self.redis.lock(f"lock:shop:{shop_id}", timeout=15, blocking_timeout=2)
            if lock.acquire():
                try:
                    raw = self.redis.get(f"cache:shop:{shop_id}")
                    if raw is None:
                        return self._load(shop_id)
                finally:
                    if lock.owned():
                        lock.release()
            else:
                return self.db.one("SELECT * FROM tb_shop WHERE id=:id", {"id": shop_id})
        if not raw:
            return None
        try:
            cached = json.loads(raw)
        except (TypeError, ValueError):
            return self._load(shop_id)
        if not isinstance(cached, dict) or "data" not in cached:
            return self._load(shop_id)
        if cached.get("expires", 0) <= time.time():
            lock = self.redis.lock(f"lock:shop:{shop_id}", timeout=15, thread_local=False)
            if lock.acquire(blocking=False):
                self.executor.submit(self._refresh, shop_id, lock)
        return cached.get("data")

    def _refresh(self, shop_id, lock):
        try:
            self._load(shop_id)
        except Exception:
            log.exception("商铺缓存重建失败，shop_id=%s", shop_id)
        finally:
            if lock.owned():
                lock.release()

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
