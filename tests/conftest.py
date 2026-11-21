"""Real MySQL/Redis acceptance, with a fresh schema and key namespace per case."""
from dataclasses import replace
from datetime import datetime
import importlib
import json
import struct
from types import SimpleNamespace
import uuid
import zlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from app.config import ROOT, settings as original_settings
from tests.redis_namespace import NamespacedRedis, RawRedis

RESULTS = []
CLEANUP = []
ENVIRONMENT = {}
ACCEPTANCE_FILES = {
    'tests/test_business_acceptance.py',
    'tests/test_decision_scope.py',
    'tests/test_recovery_acceptance.py',
    'tests/test_account_acceptance.py',
}


def pytest_runtest_logreport(report):
    if report.nodeid.split('::', 1)[0].replace('\\', '/') not in ACCEPTANCE_FILES:
        return
    if report.when == 'call' or (report.when in ('setup', 'teardown') and report.failed):
        RESULTS.append({'case': report.nodeid, 'phase': report.when, 'outcome': report.outcome,
                        'seconds': round(report.duration, 4),
                        'failure': str(report.longrepr) if report.failed else None})


def pytest_sessionfinish(session, exitstatus):
    # Agent 单元测试不能覆盖真实业务验收基线。
    if not any(item.nodeid.split('::', 1)[0].replace('\\', '/') in ACCEPTANCE_FILES
               for item in session.items):
        return
    folder = ROOT / 'reports'
    folder.mkdir(exist_ok=True)
    (folder / 'acceptance-results.json').write_text(json.dumps({
        'finished_at': datetime.now().isoformat(), 'exit_status': exitstatus,
        'environment': ENVIRONMENT, 'cases': RESULTS, 'cleanup': CLEANUP,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def failed(response, status=200):
    assert response.status_code == status, response.text
    body = response.json()
    assert body['success'] is False, body
    assert body.get('errorMsg')
    return body


def png():
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00')) + chunk(b'IEND', b'')


class Context:
    def __init__(self, client, app, settings, monkeypatch):
        self.client, self.app, self.settings, self.monkeypatch = client, app, settings, monkeypatch
        self.svc = app.state.service
        self.db, self.r = self.svc.db, self.svc.redis
        self.counter = 0

    def request(self, method, path, actor=None, **kwargs):
        headers = dict(kwargs.pop('headers', {}))
        if actor:
            headers['authorization'] = actor.token
        return self.client.request(method, '/api' + path, headers=headers, **kwargs)

    def data(self, method, path, actor=None, **kwargs):
        response = self.request(method, path, actor, **kwargs)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['success'] is True, body
        return body.get('data')

    def register(self, phone=None):
        self.counter += 1
        phone = phone or f'139{self.counter:08d}'
        code = self.data('POST', '/user/code', params={'phone': phone})['code']
        token = self.data('POST', '/user/login', json={'phone': phone, 'code': code})
        actor = SimpleNamespace(phone=phone, token=token)
        actor.id = self.data('GET', '/user/me', actor)['id']
        return actor

    def shop(self, actor, **overrides):
        self.counter += 1
        body = {'name': f'验收商铺{self.counter}', 'typeId': 1, 'images': '/imgs/types/ms.png',
                'address': '验收地址', 'x': 120.0, 'y': 30.0, 'avgPrice': 50, **overrides}
        return self.data('POST', '/shop', actor, json=body)

    def upload(self, actor):
        return self.data('POST', '/upload/blog', actor, files={'file': ('photo.png', png(), 'image/png')})

    def blog(self, actor, shop, **overrides):
        self.counter += 1
        image = '/imgs' + self.upload(actor)
        return self.data('POST', '/blog', actor, json={'shopId': shop, 'title': f'验收笔记{self.counter}',
                         'images': image, 'content': '图文笔记验收内容', **overrides})

    def voucher(self, actor, shop, **overrides):
        body = {'shopId': shop, 'title': '验收优惠资料', 'payValue': 1000, 'actualValue': 2000,
                'rules': '验收规则', 'subTitle': '验收副标题', 'status': 1, **overrides}
        return self.data('POST', '/voucher', actor, json=body)

    def flush(self):
        self.db.execute('UPDATE tb_projection_event SET available_at=NOW(6)')
        self.svc.projections.flush(limit=1000)

    def pause_projections(self):
        self.svc.stopped.set()
        if self.svc.worker:
            self.svc.worker.join(timeout=20)
            assert not self.svc.worker.is_alive(), 'Acceptance worker did not stop'
        self.svc.stopped.clear()

@pytest.fixture
def ctx(monkeypatch, tmp_path):
    suffix = uuid.uuid4().hex[:16]
    name = 'locallife_accept_' + suffix
    prefix = 'locallife:acceptance:' + suffix + ':'
    source_url = make_url(original_settings.database_url)
    target_url = source_url.set(database=name)
    admin = create_engine(source_url.set(database=None), pool_pre_ping=True)
    raw = RawRedis(host=original_settings.redis_host, port=original_settings.redis_port,
                   password=original_settings.redis_password, db=original_settings.redis_database,
                   decode_responses=True, socket_timeout=5)
    raw.ping()
    ENVIRONMENT.update(scope='decision_support_without_transactions', redis_version=raw.info('server')['redis_version'],
                       redis_endpoint=f'{original_settings.redis_host}:{original_settings.redis_port}',
                       storage='Real MySQL, real namespaced Windows Redis, FastAPI ASGI TestClient')
    with admin.begin() as conn:
        ENVIRONMENT['mysql_version'] = conn.exec_driver_sql('SELECT VERSION()').scalar()
        tables = conn.exec_driver_sql('SELECT TABLE_NAME FROM information_schema.tables WHERE table_schema=%s', (source_url.database,)).scalars().all()
        assert 'tb_shop' in tables and 'tb_voucher' in tables
        tables = [table for table in tables if table not in {'tb_order_request','tb_voucher_order','tb_seckill_voucher'}]
        conn.exec_driver_sql(f'CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci')
        for table in tables:
            assert table.replace('_', '').isalnum()
            conn.exec_driver_sql(f'CREATE TABLE `{name}`.`{table}` LIKE `{source_url.database}`.`{table}`')
    isolated = replace(original_settings, app_env='development', db_name=name,
                       image_upload_dir=tmp_path / 'images', initialize_redis=False)
    isolated.image_upload_dir.mkdir(parents=True)
    monkeypatch.setenv('DATABASE_URL', target_url.render_as_string(hide_password=False))
    import app.config as config
    import app.database as database
    import app.api as api
    import app.images as images
    import app.services as services
    for module in (config, database, api, images, services):
        monkeypatch.setattr(module, 'settings', isolated)
    monkeypatch.setattr(services.redis, 'Redis', lambda **kwargs: NamespacedRedis(prefix, **kwargs))
    from app.migrations import upgrade
    bootstrap = services.Service()
    try:
        assert bootstrap.db.engine.url.database == name
        upgrade(bootstrap.db, bootstrap.redis)
        bootstrap.db.execute("INSERT INTO tb_shop_type(id,name,icon,sort) VALUES (1,'美食','types/ms.png',1),(2,'休闲','types/spa.png',2)")
        import app.main as main
        main = importlib.reload(main)
        with TestClient(main.app, raise_server_exceptions=False) as client:
            context = Context(client, main.app, isolated, monkeypatch)
            context.pause_projections()
            yield context
    finally:
        bootstrap.close()
        keys = list(raw.scan_iter(match=prefix + '*', count=1000))
        assert all(key.startswith(prefix) for key in keys)
        for start in range(0, len(keys), 500):
            raw.delete(*keys[start:start + 500])
        remaining = list(raw.scan_iter(match=prefix + '*'))
        assert name.startswith('locallife_accept_') and name != source_url.database
        with admin.begin() as conn:
            conn.exec_driver_sql(f'DROP DATABASE `{name}`')
        CLEANUP.append({'database': name, 'redis_prefix': prefix, 'redis_remaining': len(remaining),
                        'database_dropped': True})
        assert not remaining
        raw.close()
        admin.dispose()
