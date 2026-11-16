"""Failure/retry and concurrency boundaries that matter before Agent tool integration."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
from PIL import Image
from redis.exceptions import ConnectionError as RedisConnectionError

from tests.test_business_acceptance import failed
from tests.conftest import png


def test_01_concurrent_first_login_creates_one_user(ctx):
    phone = '13912345678'
    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(lambda _: ctx.request('POST', '/user/login', json={'phone': phone, 'code': code}), range(8)))
    assert all(response.json()['success'] for response in responses)
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_user')['n'] == 1
    assert len({response.json()['data'] for response in responses}) == 8


def test_04_search_does_not_interpret_sql_as_code(ctx):
    actor = ctx.register()
    ctx.shop(actor)
    assert ctx.data('GET', '/shop/of/name', params={'name': "' OR 1=1 -- "}) == []
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_shop')['n'] == 1


def test_08_like_redis_projection_failure_preserves_truth_and_recovers(ctx, monkeypatch):
    actor = ctx.register()
    blog = ctx.blog(actor, ctx.shop(actor))
    original = ctx.svc.projections._apply
    def unavailable(kind, *args):
        if kind == 'likes':
            raise RedisConnectionError('injected Redis outage')
        return original(kind, *args)
    with monkeypatch.context() as patch:
        patch.setattr(ctx.svc.projections, '_apply', unavailable)
        ctx.data('PUT', f'/blog/like/{blog}', actor)
    row = ctx.data('GET', f'/blog/{blog}', actor)
    assert row['isLiked'] and row['liked'] == 1
    assert ctx.r.zscore(f'blog:liked:{blog}', actor.id) is None
    ctx.flush()
    assert ctx.r.zscore(f'blog:liked:{blog}', actor.id) is not None


def test_10_feed_delivery_retry_retains_score_and_does_not_reinsert(ctx, monkeypatch):
    fan, author = ctx.register(), ctx.register()
    shop = ctx.shop(author)
    ctx.data('PUT', f'/follow/{author.id}/true', fan)
    original = ctx.db.execute
    failed_once = []
    def disconnect_after_delivery(sql, *args, **kwargs):
        if sql.startswith('DELETE FROM tb_projection_event') and not failed_once:
            failed_once.append(True)
            raise RuntimeError('injected lost projection completion')
        return original(sql, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(ctx.db, 'execute', disconnect_after_delivery)
        blog = ctx.blog(author, shop)
    score = ctx.r.zscore(f'feed:{fan.id}', blog)
    assert score is not None
    ctx.flush()
    assert ctx.r.zscore(f'feed:{fan.id}', blog) == score
    assert ctx.r.zcard(f'feed:{fan.id}') == 1


@pytest.mark.parametrize('extension,format', [('png', 'PNG'), ('jpg', 'JPEG'), ('gif', 'GIF'), ('webp', 'WEBP')])
def test_15_supported_image_formats_are_accessible(ctx, extension, format):
    actor = ctx.register()
    output = BytesIO()
    Image.new('RGB', (2, 2), (20, 30, 40)).save(output, format=format)
    content = output.getvalue()
    path = ctx.data('POST', '/upload/blog', actor, files={'file': ('image.' + extension, content, 'image/' + extension)})
    assert ctx.client.get('/imgs' + path).content == content


def test_15_failed_upload_metadata_write_removes_partial_file(ctx, monkeypatch):
    actor = ctx.register()
    original = ctx.db.execute
    def fail_metadata(sql, *args, **kwargs):
        if sql.startswith('INSERT INTO tb_upload'):
            raise RuntimeError('injected metadata write failure')
        return original(sql, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(ctx.db, 'execute', fail_metadata)
        failed(ctx.request('POST', '/upload/blog', actor, files={'file': ('photo.png', png(), 'image/png')}), 500)
    assert list(ctx.settings.image_upload_dir.rglob('*.png')) == []
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_upload')['n'] == 0
