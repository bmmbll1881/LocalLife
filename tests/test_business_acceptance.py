"""Acceptance of the retained decision-support business APIs using real backing services."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
import json
import time

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from tests.conftest import png


def failed(response, status=200):
    assert response.status_code == status, response.text
    body = response.json()
    assert body['success'] is False, body
    assert body.get('errorMsg')
    return body


@pytest.mark.parametrize('phone', ['123', 'abcdefghijk', '23912345678', '139１２３４５６７８', ' 13912345678'])
def test_01_login_rejects_invalid_phone(ctx, phone):
    failed(ctx.request('POST', '/user/code', params={'phone': phone}))
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_user')['n'] == 0


def test_01_login_auto_registration_and_token_renewal(ctx):
    actor = ctx.register()
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_user')['n'] == 1
    assert ctx.r.ttl('login:token:' + actor.token) >= 1700
    ctx.r.expire('login:token:' + actor.token, 5)
    assert ctx.data('GET', '/user/me', actor)['id'] == actor.id
    assert ctx.r.ttl('login:token:' + actor.token) >= 1700
    same = ctx.register(actor.phone)
    assert same.id == actor.id and same.token != actor.token
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_user')['n'] == 1


@pytest.mark.parametrize('code', ['wrong', '汉字', '0000000', ''])
def test_01_login_rejects_bad_code(ctx, code):
    ctx.data('POST', '/user/code', params={'phone': '13912345678'})
    failed(ctx.request('POST', '/user/login', json={'phone': '13912345678', 'code': code}))


def test_01_expired_code_and_production_code_privacy(ctx, monkeypatch):
    import app.api as api
    phone = '13912345678'
    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    ctx.r.delete('login:code:' + phone)
    failed(ctx.request('POST', '/user/login', json={'phone': phone, 'code': code}))
    monkeypatch.setattr(api, 'settings', replace(ctx.settings, app_env='production'))
    response = ctx.request('POST', '/user/code', params={'phone': phone})
    failed(response)
    assert 'data' not in response.json()


@pytest.mark.parametrize('method,path,body', [
    ('GET', '/user/me', None), ('POST', '/user/logout', None), ('POST', '/user/sign', None),
    ('GET', '/user/signCount', None), ('GET', '/blog/of/me', None), ('GET', '/follow/common/1', None),
    ('PUT', '/shop', {}), ('POST', '/shop', {}), ('POST', '/blog', {}),
    ('GET', '/upload/blog/delete?name=/blogs/missing.png', None),
])
def test_01_identity_required_for_protected_operations(ctx, method, path, body):
    kwargs = {'json': body} if body is not None else {}
    failed(ctx.request(method, path, **kwargs), 401)


def test_02_logout_revokes_only_current_token(ctx):
    actor = ctx.register()
    another = ctx.register(actor.phone)
    ctx.data('POST', '/user/logout', actor)
    assert not ctx.r.exists('login:token:' + actor.token)
    failed(ctx.request('GET', '/user/me', actor), 401)
    assert ctx.data('GET', '/user/me', another)['id'] == actor.id


def test_02_user_information_does_not_expose_secrets(ctx):
    actor = ctx.register()
    ctx.db.execute('UPDATE tb_user SET password=:password WHERE id=:id', {'password': 'private-password', 'id': actor.id})
    ctx.r.hset('login:token:' + actor.token, 'password', 'private-password')
    ctx.db.insert('tb_user_info', {'user_id': actor.id, 'city': '杭州', 'introduce': '验收介绍', 'credits': 3})
    for path in ('/user/me', f'/user/{actor.id}', f'/user/info/{actor.id}'):
        body = ctx.data('GET', path, actor)
        assert 'password' not in json.dumps(body)
        assert 'phone' not in body
    assert ctx.data('GET', f'/user/info/{actor.id}', actor)['city'] == '杭州'
    assert ctx.data('GET', '/user/info/99999999', actor) == {}


@pytest.mark.parametrize('today,previous,expected', [
    (datetime(2026, 11, 15), [11, 12, 13, 14], 5),
    (datetime(2026, 11, 15), [11, 12, 14], 2),
    (datetime(2026, 12, 1), [], 1),
    (datetime(2028, 2, 29), [26, 27, 28], 4),
])
def test_03_bitmap_sign_is_idempotent_and_month_scoped(ctx, monkeypatch, today, previous, expected):
    import app.api as api
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return today
    monkeypatch.setattr(api, 'datetime', Clock)
    actor = ctx.register()
    key = f'sign:{actor.id}:{today:%Y%m}'
    ctx.r.setbit(f'sign:{actor.id}:202610', 30, 1)
    for day in previous:
        ctx.r.setbit(key, day - 1, 1)
    assert ctx.data('GET', '/user/signCount', actor) == 0
    ctx.data('POST', '/user/sign', actor)
    ctx.data('POST', '/user/sign', actor)
    assert ctx.data('GET', '/user/signCount', actor) == expected
    assert ctx.r.bitcount(key) == len(previous) + 1


def test_04_category_name_detail_stable_pagination_and_empty_results(ctx):
    actor = ctx.register()
    assert [row['id'] for row in ctx.data('GET', '/shop-type/list')] == [1, 2]
    shops = [ctx.shop(actor, name=f'分页商铺{i}') for i in range(12)]
    pages = [ctx.data('GET', '/shop/of/type', params={'typeId': 1, 'current': page}) for page in (1, 2, 3, 4)]
    ids = [row['id'] for page in pages for row in page]
    assert ids == shops and [len(page) for page in pages] == [5, 5, 2, 0]
    assert [row['id'] for row in ctx.data('GET', '/shop/of/type', params={'typeId': 1})] == shops[:5]
    assert ctx.data('GET', '/shop/of/name', params={'name': '分页商铺11'})[0]['id'] == shops[-1]
    assert ctx.data('GET', '/shop/of/name', params={'name': '无结果关键字'}) == []
    assert ctx.data('GET', f'/shop/{shops[0]}')['id'] == shops[0]
    failed(ctx.request('GET', '/shop/99999999'))
    failed(ctx.request('GET', '/shop/of/type', params={'typeId': 1, 'current': 0}), 422)


def test_05_nearby_shops_are_within_5km_sorted_paginated_and_filtered(ctx):
    actor = ctx.register()
    near = [ctx.shop(actor, x=120 + i * 0.003) for i in range(7)]
    far = ctx.shop(actor, x=121)
    other = ctx.shop(actor, typeId=2)
    first = ctx.data('GET', '/shop/of/type', params={'typeId': 1, 'x': 120, 'y': 30, 'current': 1})
    second = ctx.data('GET', '/shop/of/type', params={'typeId': 1, 'x': 120, 'y': 30, 'current': 2})
    rows = first + second
    assert [row['id'] for row in rows] == near
    assert all(0 <= row['distance'] <= 5000 for row in rows)
    assert [row['distance'] for row in rows] == sorted(row['distance'] for row in rows)
    assert far not in [row['id'] for row in rows] and other not in [row['id'] for row in rows]
    failed(ctx.request('GET', '/shop/of/type', params={'typeId': 1, 'x': 120}))


def test_06_shop_update_invalidates_cache_and_moves_geo_index(ctx):
    actor = ctx.register()
    shop = ctx.shop(actor)
    ctx.data('GET', f'/shop/{shop}')
    assert ctx.r.exists(f'cache:shop:{shop}')
    ctx.data('PUT', '/shop', actor, json={'id': shop, 'name': '更新后名称', 'typeId': 2, 'x': 121})
    assert not ctx.r.exists(f'cache:shop:{shop}')
    assert ctx.r.zscore('shop:geo:1', shop) is None
    assert ctx.r.zscore('shop:geo:2', shop) is not None
    assert ctx.data('GET', f'/shop/{shop}')['name'] == '更新后名称'
    assert ctx.db.one('SELECT type_id,x FROM tb_shop WHERE id=:id', {'id': shop}) == {'type_id': 2, 'x': 121}


def test_06_shop_redis_failure_has_durable_retry(ctx, monkeypatch):
    actor = ctx.register()
    original = ctx.svc.projections._apply
    def unavailable(kind, *args):
        if kind == 'shop':
            raise RedisConnectionError('injected unavailable Redis')
        return original(kind, *args)
    with monkeypatch.context() as patch:
        patch.setattr(ctx.svc.projections, '_apply', unavailable)
        shop = ctx.shop(actor)
    assert ctx.db.one('SELECT id FROM tb_shop WHERE id=:id', {'id': shop})
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_projection_event')['n'] == 1
    ctx.flush()
    assert ctx.r.zscore('shop:geo:1', shop) is not None
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_projection_event')['n'] == 0


def test_07_blogs_have_real_author_shop_and_author_information(ctx):
    actor, other = ctx.register(), ctx.register()
    shop = ctx.shop(actor)
    blog = ctx.blog(actor, shop, userId=other.id)
    detail = ctx.data('GET', f'/blog/{blog}', actor)
    assert detail['userId'] == actor.id and detail['shopId'] == shop
    for path in ('/blog/hot', '/blog/of/me', f'/blog/of/user?id={actor.id}'):
        rows = ctx.data('GET', path, actor)
        assert rows[0]['id'] == blog and rows[0]['name'] and 'icon' in rows[0]
    failed(ctx.request('POST', '/blog', actor, json={'shopId': 99999999, 'title': '不存在商铺', 'images': detail['images'], 'content': '内容'}))
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_blog')['n'] == 1


def test_07_blog_lists_are_paginated_and_empty_safe(ctx):
    actor = ctx.register()
    shop = ctx.shop(actor)
    image = '/imgs' + ctx.upload(actor)
    ids = [ctx.blog(actor, shop, images=image) for _ in range(12)]
    first = ctx.data('GET', '/blog/of/me', actor)
    second = ctx.data('GET', '/blog/of/me?current=2', actor)
    assert [row['id'] for row in first + second] == list(reversed(ids))
    assert ctx.data('GET', '/blog/of/me?current=3', actor) == []
    assert ctx.data('GET', '/blog/of/user?id=99999999', actor) == []


def test_08_like_toggle_count_state_and_earliest_five(ctx):
    actor = ctx.register()
    blog = ctx.blog(actor, ctx.shop(actor))
    likers = [ctx.register() for _ in range(7)]
    for liker in likers:
        ctx.data('PUT', f'/blog/like/{blog}', liker)
    assert ctx.data('GET', f'/blog/{blog}', likers[0])['isLiked'] is True
    assert ctx.data('GET', f'/blog/{blog}', actor)['liked'] == 7
    assert [row['id'] for row in ctx.data('GET', f'/blog/likes/{blog}', actor)] == [user.id for user in likers[:5]]
    ctx.data('PUT', f'/blog/like/{blog}', likers[0])
    assert ctx.data('GET', f'/blog/{blog}', likers[0])['isLiked'] is False
    assert ctx.r.zcard(f'blog:liked:{blog}') == 6


def test_08_concurrent_like_toggles_preserve_count_and_unique_relation(ctx):
    actor = ctx.register()
    blog = ctx.blog(actor, ctx.shop(actor))
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: ctx.request('PUT', f'/blog/like/{blog}', actor), range(24)))
    assert all(response.status_code == 200 and response.json()['success'] for response in responses)
    ctx.flush()
    assert ctx.db.one('SELECT liked FROM tb_blog WHERE id=:id', {'id': blog})['liked'] == 0
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_blog_like')['n'] == 0
    assert ctx.r.zcard(f'blog:liked:{blog}') == 0


def test_08_like_counter_failure_rolls_back_relationship(ctx, monkeypatch):
    actor = ctx.register()
    blog = ctx.blog(actor, ctx.shop(actor))
    original = ctx.db.execute
    def fail_count(sql, *args, **kwargs):
        if sql.startswith('UPDATE tb_blog SET liked='):
            raise RuntimeError('injected counter update failure')
        return original(sql, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(ctx.db, 'execute', fail_count)
        failed(ctx.request('PUT', f'/blog/like/{blog}', actor), 500)
    assert ctx.db.one('SELECT liked FROM tb_blog WHERE id=:id', {'id': blog})['liked'] == 0
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_blog_like')['n'] == 0


def test_09_follow_is_idempotent_and_common_follows_are_real(ctx):
    a, b, common = ctx.register(), ctx.register(), ctx.register()
    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(lambda _: ctx.request('PUT', f'/follow/{common.id}/true', a), range(12)))
    assert all(response.json()['success'] for response in responses)
    ctx.data('PUT', f'/follow/{common.id}/true', b)
    assert ctx.data('GET', f'/follow/or/not/{common.id}', a) is True
    assert [user['id'] for user in ctx.data('GET', f'/follow/common/{b.id}', a)] == [common.id]
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_follow WHERE user_id=:id', {'id': a.id})['n'] == 1
    assert ctx.r.sismember(f'follows:{a.id}', common.id)
    ctx.data('PUT', f'/follow/{common.id}/false', a)
    ctx.data('PUT', f'/follow/{common.id}/false', a)
    assert ctx.data('GET', f'/follow/or/not/{common.id}', a) is False
    assert not ctx.r.sismember(f'follows:{a.id}', common.id)
    failed(ctx.request('PUT', f'/follow/{a.id}/true', a))


def test_09_follow_redis_sync_recovers_after_failure(ctx, monkeypatch):
    a, b = ctx.register(), ctx.register()
    original = ctx.svc.projections._apply
    def fail_follow(kind, *args):
        if kind == 'follows':
            raise RedisConnectionError('injected projection failure')
        return original(kind, *args)
    with monkeypatch.context() as patch:
        patch.setattr(ctx.svc.projections, '_apply', fail_follow)
        ctx.data('PUT', f'/follow/{b.id}/true', a)
    assert ctx.data('GET', f'/follow/or/not/{b.id}', a) is True
    ctx.flush()
    assert ctx.r.sismember(f'follows:{a.id}', b.id)


def test_10_feed_push_and_pagination_exclude_newer_posts(ctx):
    fan, author, outsider = ctx.register(), ctx.register(), ctx.register()
    shop = ctx.shop(author)
    ctx.data('PUT', f'/follow/{author.id}/true', fan)
    blogs = [ctx.blog(author, shop) for _ in range(5)]
    unrelated = ctx.blog(outsider, shop)
    page = ctx.data('GET', '/blog/of/follow', fan, params={'lastId': int(time.time() * 1000) + 1000})
    ids = [row['id'] for row in page['list']]
    newer = ctx.blog(author, shop)
    for _ in range(5):
        page = ctx.data('GET', '/blog/of/follow', fan, params={'lastId': page['minTime'], 'offset': page['offset']})
        ids += [row['id'] for row in page['list']]
        if not page['list']:
            break
    assert ids == list(reversed(blogs)) and len(ids) == len(set(ids))
    assert newer not in ids and unrelated not in ids


def test_10_feed_same_timestamp_offset_accumulates_without_duplicates(ctx):
    fan, author = ctx.register(), ctx.register()
    shop = ctx.shop(author)
    ids = [ctx.blog(author, shop) for _ in range(6)]
    score = int(time.time() * 1000) - 1000
    ctx.r.zadd(f'feed:{fan.id}', {str(identifier): score for identifier in ids})
    seen, offsets = [], []
    maximum, offset = score, 0
    for _ in range(4):
        page = ctx.data('GET', '/blog/of/follow', fan, params={'lastId': maximum, 'offset': offset})
        seen.extend(row['id'] for row in page['list'])
        maximum, offset = page['minTime'], page['offset']
        offsets.append(offset)
    assert set(seen) == set(ids) and len(seen) == len(ids)
    assert offsets[:3] == [2, 4, 6]


def test_11_normal_voucher_fields_listing_and_no_purchase_endpoint(ctx):
    actor = ctx.register()
    shop = ctx.shop(actor)
    visible = ctx.voucher(actor, shop)
    hidden = ctx.voucher(actor, shop, status=2)
    rows = ctx.data('GET', f'/voucher/list/{shop}')
    assert [row['id'] for row in rows] == [visible]
    assert rows[0]['payValue'] == 1000 and rows[0]['actualValue'] == 2000 and rows[0]['rules'] == '验收规则'
    assert ctx.db.one('SELECT status FROM tb_voucher WHERE id=:id', {'id': hidden})['status'] == 2
    failed(ctx.request('POST', f'/voucher-order/buy/{visible}', actor), 404)
    html = ctx.client.get('/shop-detail.html').text
    assert '优惠资料' in html and '支付请求' not in html and '/voucher-order/' not in html


def test_15_upload_access_owner_delete_and_repeat_delete(ctx):
    actor, other = ctx.register(), ctx.register()
    path = ctx.upload(actor)
    assert ctx.client.get('/imgs' + path).content == png()
    failed(ctx.request('GET', '/upload/blog/delete', other, params={'name': '/imgs' + path}), 403)
    assert (ctx.settings.image_upload_dir / path.lstrip('/')).exists()
    ctx.data('GET', '/upload/blog/delete', actor, params={'name': path})
    assert not (ctx.settings.image_upload_dir / path.lstrip('/')).exists()
    ctx.data('GET', '/upload/blog/delete', actor, params={'name': path})


@pytest.mark.parametrize('filename,content', [
    ('script.svg', b'<svg onload="alert(1)"/>'), ('fake.jpg', png()),
    ('empty.png', b''), ('truncated.png', b'\x89PNG\r\n\x1a\ninvalid'),
])
def test_15_upload_rejects_invalid_image_content(ctx, filename, content):
    actor = ctx.register()
    failed(ctx.request('POST', '/upload/blog', actor, files={'file': (filename, content, 'image/png')}))
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_upload')['n'] == 0


def test_15_upload_size_limit_and_unowned_legacy_file(ctx):
    actor = ctx.register()
    failed(ctx.request('POST', '/upload/blog', actor, files={'file': ('large.png', png() + b'0' * (10 * 1024 * 1024), 'image/png')}))
    legacy = ctx.settings.image_upload_dir / 'blogs' / 'legacy.png'
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(png())
    failed(ctx.request('GET', '/upload/blog/delete', actor, params={'name': '/imgs/blogs/legacy.png'}), 404)
    assert legacy.exists()


@pytest.mark.parametrize('name', ['/blogs/../../outside.png', 'C:\\Windows\\file.png', '../outside.png', '/blogs/..\\outside.png'])
def test_15_delete_rejects_traversal_and_absolute_paths(ctx, name):
    actor = ctx.register()
    failed(ctx.request('GET', '/upload/blog/delete', actor, params={'name': name}))


def test_15_used_image_cannot_be_deleted_or_claimed_by_another_user(ctx):
    actor, other = ctx.register(), ctx.register()
    shop = ctx.shop(actor)
    image = '/imgs' + ctx.upload(actor)
    ctx.data('POST', '/blog', actor, json={'shopId': shop, 'title': '使用图片', 'images': image, 'content': '内容'})
    failed(ctx.request('GET', '/upload/blog/delete', actor, params={'name': image}))
    failed(ctx.request('POST', '/blog', other, json={'shopId': shop, 'title': '他人图片', 'images': image, 'content': '内容'}))
    alias = image.replace(f'/{actor.id}/', f'/{actor.id}' + chr(92))
    failed(ctx.request('POST', '/blog', other, json={'shopId': shop, 'title': '路径别名', 'images': alias, 'content': '内容'}))
