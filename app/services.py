"""Application services for the agreed LocalLife business boundary."""
import logging
import threading
import time
from pathlib import Path

import redis

from app.agent.mysql_session import MySQLSessionStore
from app.agent.trace_store import MySQLTraceStore
from app.cache import ShopCache
from app.config import settings
from app.database import Database
from app.migrations import require_schema
from app.errors import BusinessError
from app.projections import ProjectionQueue
from app.images import Images

log = logging.getLogger(__name__)


class Service:
    def __init__(self):
        self.db = Database()
        self.agent_sessions = MySQLSessionStore(
            Database(pool_timeout=0, hide_parameters=True), lock_probe=self.db,
        )
        self.agent_traces = MySQLTraceStore(Database(hide_parameters=True))
        self.redis = redis.Redis(host=settings.redis_host, port=settings.redis_port,
                                 password=settings.redis_password, db=settings.redis_database,
                                 decode_responses=True, socket_connect_timeout=5, socket_timeout=5)
        self.cache = ShopCache(self.db, self.redis)
        self.stopped = threading.Event()
        self.worker = None
        self.projections = ProjectionQueue(self.db, self.redis, self.stopped)
        self.feed_cursor = self.redis.register_script((Path(__file__).parent / 'lua' / 'feed_cursor.lua').read_text(encoding='utf-8'))

    def start(self):
        self.redis.ping()
        version = tuple(int(part) for part in self.redis.info('server')['redis_version'].split('.')[:2])
        if version < (5, 0):
            raise RuntimeError('LocalLife requires Windows Redis 5.0+ for the existing GEO/cache features')
        require_schema(self.db)
        if settings.initialize_redis:
            self.initialize_redis()
        self.worker = threading.Thread(target=self._maintain, name='locallife-projections', daemon=True)
        self.worker.start()

    def auth_epoch(self) -> int | None:
        row = self.db.one("SELECT epoch, resetting FROM tb_agent_storage WHERE id=1")
        return None if row["resetting"] else row["epoch"]

    def close(self):
        self.stopped.set()
        if self.worker:
            self.worker.join(timeout=20)
        self.cache.close()
        self.redis.close()
        self.agent_sessions.db.engine.dispose()
        self.agent_traces.db.engine.dispose()
        self.db.engine.dispose()

    def _maintain(self):
        next_session_prune = time.monotonic() + 60
        while not self.stopped.is_set():
            try:
                self.projections.flush()
                if self.stopped.is_set():
                    return
                if time.monotonic() >= next_session_prune:
                    next_session_prune = time.monotonic() + 60
                    self.agent_sessions.prune_expired()
                    self.agent_traces.prune_expired()
                self.stopped.wait(1)
            except Exception:
                log.exception('LocalLife background work will retry')
                self.stopped.wait(1)

    def initialize_redis(self):
        """First-run projection initialization while incoming traffic is stopped."""
        self.redis.delete("shopTypeList")
        geo_keys = {f"shop:geo:{row['id']}" for row in self.db.rows("SELECT id FROM tb_shop_type")}
        shops = self.db.rows("SELECT id,type_id,x,y FROM tb_shop")
        geo_keys.update(f"shop:geo:{shop['type_id']}" for shop in shops)
        scan_iter = getattr(self.redis, "scan_iter", None)
        if callable(scan_iter):
            geo_keys.update(scan_iter("shop:geo:*"))
        for key in geo_keys:
            self.redis.delete(key)
        for shop in shops:
            self.redis.delete(f"cache:shop:{shop['id']}")
            self.redis.geoadd(f"shop:geo:{shop['type_id']}", [shop['x'], shop['y'], str(shop['id'])])
        for user in self.db.rows('SELECT DISTINCT user_id FROM tb_follow'):
            self.projections.sync(self.projections.add('follows', user['user_id']))
        for blog in self.db.rows('SELECT id FROM tb_blog'):
            self.projections.sync(self.projections.add('likes', blog['id']))
        log.info('LocalLife Redis initialization complete')

    def enrich_blogs(self, blogs, user=None):
        users = {row['id']: row for row in self.db.by_ids('tb_user', {blog['user_id'] for blog in blogs})}
        for blog in blogs:
            author = users.get(blog['user_id'], {})
            blog['name'] = author.get('nick_name', '')
            blog['icon'] = author.get('icon', '')
            blog['is_liked'] = bool(user and self.db.one(
                'SELECT user_id FROM tb_blog_like WHERE blog_id=:blog AND user_id=:user',
                {'blog': blog['id'], 'user': user['id']}))
        return blogs

    def like_blog(self, blog_id, user_id):
        # Serialize by blog in MySQL: relationship changes and count changes commit together.
        with self.db.transaction() as conn:
            blog = self.db.one('SELECT id FROM tb_blog WHERE id=:id FOR UPDATE', {'id': blog_id}, conn)
            if not blog:
                raise BusinessError('笔记不存在')
            if not self.db.one('SELECT id FROM tb_user WHERE id=:id', {'id': user_id}, conn):
                raise BusinessError('用户不存在')
            params = {'blog': blog_id, 'user': user_id}
            liked = self.db.one('SELECT user_id FROM tb_blog_like WHERE blog_id=:blog AND user_id=:user', params, conn)
            if liked:
                self.db.execute('DELETE FROM tb_blog_like WHERE blog_id=:blog AND user_id=:user', params, conn)
            else:
                self.db.execute('INSERT INTO tb_blog_like(blog_id,user_id,liked_at) VALUES (:blog,:user,:at)',
                                {**params, 'at': int(time.time() * 1000)}, conn)
            self.db.execute('UPDATE tb_blog SET liked=(SELECT COUNT(*) FROM tb_blog_like WHERE blog_id=:id) WHERE id=:id',
                            {'id': blog_id}, conn)
            event = self.projections.add('likes', blog_id, connection=conn)
        self.projections.sync(event)

    def save_shop(self, values, shop_id=None):
        with self.db.transaction() as conn:
            previous = None
            if shop_id is not None:
                previous = self.db.one('SELECT * FROM tb_shop WHERE id=:id FOR UPDATE', {'id': shop_id}, conn)
                if not previous:
                    raise BusinessError('店铺id不存在')
                if any(values.get(key, previous[key]) is None for key in ('name','type_id','images','address','x','y','sold','comments','score')):
                    raise BusinessError('商铺必填字段不能为空')
            if not self.db.one('SELECT id FROM tb_shop_type WHERE id=:id', {'id': values.get('type_id', (previous or {}).get('type_id'))}, conn):
                raise BusinessError('商铺分类不存在')
            if shop_id is None:
                shop_id = self.db.insert('tb_shop', values, conn)
            else:
                self.db.update('tb_shop', shop_id, values, connection=conn)
            event = self.projections.add('shop', shop_id, {'old_type': previous['type_id'] if previous else None}, conn)
        self.projections.sync(event)
        return shop_id

    def follow(self, user_id, target_id, following):
        if user_id == target_id:
            raise BusinessError('不能关注自己')
        with self.db.transaction() as conn:
            if not self.db.one('SELECT id FROM tb_user WHERE id=:id FOR UPDATE', {'id': user_id}, conn):
                raise BusinessError('用户不存在')
            if not self.db.one('SELECT id FROM tb_user WHERE id=:id', {'id': target_id}, conn):
                raise BusinessError('用户不存在')
            params = {'user': user_id, 'follow': target_id}
            if following:
                self.db.execute('INSERT IGNORE INTO tb_follow(user_id,follow_user_id) VALUES (:user,:follow)', params, conn)
            else:
                self.db.execute('DELETE FROM tb_follow WHERE user_id=:user AND follow_user_id=:follow', params, conn)
            event = self.projections.add('follows', user_id, connection=conn)
        self.projections.sync(event)

    def publish_blog(self, values, user_id):
        with self.db.transaction() as conn:
            if not self.db.one('SELECT id FROM tb_user WHERE id=:id', {'id': user_id}, conn):
                raise BusinessError('用户不存在')
            if not self.db.one('SELECT id FROM tb_shop WHERE id=:id', {'id': values['shop_id']}, conn):
                raise BusinessError('商铺不存在')
            Images(self.db).validate_for_blog(values['images'], user_id, conn)
            identifier = self.db.insert('tb_blog', {**values, 'user_id': user_id, 'liked': 0, 'comments': 0}, conn)
            followers = self.db.rows('SELECT DISTINCT user_id FROM tb_follow WHERE follow_user_id=:id', {'id': user_id}, conn)
            event = self.projections.add('feed', identifier,
                {'recipients': [row['user_id'] for row in followers]}, conn)
        self.projections.sync(event)
        return identifier

    def feed(self, user, maximum, offset):
        if offset == 0:
            # New pushes are strictly beyond this snapshot, including pushes in the same ms.
            maximum = min(maximum, int(self.feed_cursor(keys=['locallife:feed:clock'])))
        entries = self.redis.zrevrangebyscore(f"feed:{user['id']}", maximum, 0, start=offset, num=2, withscores=True)
        if not entries:
            return {'list': [], 'min_time': maximum, 'offset': offset}
        last = int(entries[-1][1])
        same = sum(1 for _, score in entries if int(score) == last)
        if last == maximum:
            same += offset
        blogs = self.enrich_blogs(self.db.by_ids('tb_blog', [item[0] for item in entries]), user)
        return {'list': blogs, 'min_time': last, 'offset': same}
