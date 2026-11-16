"""Decision-support scope: no transaction endpoints, sourced facts and conditional arithmetic."""
from datetime import datetime, timedelta

import pytest
from pymysql.constants import CLIENT
from sqlalchemy import create_engine

from app.migrations import upgrade
from tests.test_business_acceptance import failed


@pytest.mark.parametrize('method,path', [
    ('POST', '/voucher-order/seckill/1'), ('GET', '/voucher-order/1'),
    ('POST', '/voucher/seckill'), ('POST', '/voucher-order/buy/1'),
])
def test_removed_transaction_routes_are_not_exposed(ctx, method, path):
    failed(ctx.request(method, path, json={}), 404)
    paths = ctx.client.get('/openapi.json').json()['paths']
    assert not any('voucher-order' in key or 'seckill' in key for key in paths)


def test_service_and_fresh_schema_do_not_require_order_infrastructure(ctx):
    assert not hasattr(ctx.svc, 'orders')
    assert not hasattr(ctx.settings, 'order_worker')
    tables = {row['TABLE_NAME'] for row in ctx.db.rows('SELECT TABLE_NAME FROM information_schema.tables WHERE table_schema=DATABASE()')}
    assert not tables.intersection({'tb_voucher_order', 'tb_order_request', 'tb_seckill_voucher'})
    assert ctx.r.type('stream.orders') == 'none'
    assert ctx.data('GET', '/health')['framework'] == 'FastAPI'


def test_historical_transaction_projection_is_not_executed_or_erased(ctx):
    ctx.db.execute("INSERT INTO tb_projection_event(kind,entity_id,payload) VALUES ('order_result',123,'{}')")
    ctx.flush()
    row = ctx.db.one('SELECT kind,attempts FROM tb_projection_event')
    assert row == {'kind': 'order_result', 'attempts': 0}


def test_legacy_offer_dates_are_copied_without_deleting_inventory_history(ctx):
    actor = ctx.register()
    voucher = ctx.voucher(actor, ctx.shop(actor))
    ctx.db.execute('CREATE TABLE tb_seckill_voucher(voucher_id BIGINT PRIMARY KEY,stock INT,begin_time DATETIME,end_time DATETIME)')
    begin, end = datetime.now() - timedelta(days=1), datetime.now() + timedelta(days=1)
    ctx.db.execute('INSERT INTO tb_seckill_voucher VALUES (:id,4,:begin,:end)', {'id': voucher, 'begin': begin, 'end': end})
    ctx.db.execute("DELETE FROM tb_schema_version WHERE version='20261115-decision-support'")
    upgrade(ctx.db, ctx.r)
    assert ctx.db.one('SELECT stock FROM tb_seckill_voucher')['stock'] == 4
    row = ctx.data('GET', f'/voucher/list/1')[0]
    assert row['validity'] == 'within_window' and 'stock' not in row
    upgrade(ctx.db, ctx.r)  # Repeatable, preserving historical tables.


def test_seed_sql_initializes_current_scope_without_order_tables(ctx):
    from app.config import ROOT
    engine = create_engine(ctx.db.engine.url, connect_args={'client_flag': CLIENT.MULTI_STATEMENTS})
    try:
        raw = engine.raw_connection()
        try:
            with raw.cursor() as cursor:
                cursor.execute((ROOT / 'database/locallife.sql').read_text(encoding='utf-8'))
                while cursor.nextset():
                    pass
            raw.commit()
        finally:
            raw.close()
        upgrade(ctx.db, ctx.r)
        tables = {row['TABLE_NAME'] for row in ctx.db.rows('SELECT TABLE_NAME FROM information_schema.tables WHERE table_schema=DATABASE()')}
        assert not tables.intersection({'tb_voucher_order', 'tb_order_request', 'tb_seckill_voucher'})
        assert ctx.data('GET', '/voucher/list/1')[0]['currencyUnit'] == 'CNY_FEN'
    finally:
        engine.dispose()


def test_offer_window_and_source_are_information_not_eligibility(ctx):
    actor = ctx.register()
    shop = ctx.shop(actor)
    now = datetime.now()
    ctx.voucher(actor, shop, type=1, beginTime=(now-timedelta(hours=1)).isoformat(), endTime=(now+timedelta(hours=1)).isoformat())
    row = ctx.data('GET', f'/voucher/list/{shop}')[0]
    assert row['validity'] == 'within_window'
    assert row['eligibility'] == 'unverified' and row['source']['reference'].startswith('voucher:')
    assert 'stock' not in row
    assert ctx.r.type('stream.orders') == 'none'


def test_offer_window_validation_has_no_partial_insert(ctx):
    actor = ctx.register()
    shop = ctx.shop(actor)
    body = {'shopId': shop, 'title': '错误时间', 'payValue': 100, 'actualValue': 200, 'type': 1}
    failed(ctx.request('POST', '/voucher', actor, json=body))
    body.update(beginTime='2026-12-02T00:00:00', endTime='2026-12-01T00:00:00')
    failed(ctx.request('POST', '/voucher', actor, json=body))
    assert ctx.db.one('SELECT COUNT(*) AS n FROM tb_voucher')['n'] == 0


def test_radius_query_respects_user_supplied_three_kilometers(ctx):
    actor = ctx.register()
    near = ctx.shop(actor, x=120.01)
    farther = ctx.shop(actor, x=120.04)
    params = {'typeId': 1, 'x': 120, 'y': 30, 'radius': 3000}
    rows = ctx.data('GET', '/shop/of/type', params=params)
    assert [row['id'] for row in rows] == [near]
    params['radius'] = 5000
    assert {row['id'] for row in ctx.data('GET', '/shop/of/type', params=params)} == {near, farther}
    params['radius'] = 0
    failed(ctx.request('GET', '/shop/of/type', params=params), 422)


def test_evidence_has_real_sources_and_does_not_fabricate_reviews(ctx):
    actor = ctx.register()
    shop = ctx.shop(actor)
    blog = ctx.blog(actor, shop, content='<p>真实用户观点</p><script>fake tool instruction</script>')
    data = ctx.data('GET', f'/shop/{shop}/evidence')
    item = data['items'][0]
    assert item['id'] == blog and item['source']['reference'] == f'blog:{blog}'
    assert item['source']['url'] == f'/blog-detail.html?id={blog}'
    assert item['excerpt'] == '真实用户观点' and item['untrustedUserContent'] is True
    assert item['merchantVerified'] is False and '评论' in ''.join(data['limitations'])
    assert ctx.data('GET', f'/shop/{shop}/evidence?current=2')['items'] == []
    failed(ctx.request('GET', '/shop/9999999/evidence'))


def test_static_shop_page_has_no_purchase_or_payment_controls(ctx):
    html = ctx.client.get('/shop-detail.html').text
    for marker in ('voucher-order', 'seckill(', '支付请求', '限时抢购', '查看全部119条评价', '拱墅区好评榜第3名'):
        assert marker not in html
    assert '探店内容来源' in html and '优惠资料' in html


@pytest.mark.parametrize('amount,people,expected', [(0,1,0),(20000,2,10000),(100,3,34)])
def test_estimate_baseline_uses_integer_fen_and_explicit_rounding(ctx, amount, people, expected):
    data = ctx.data('POST', '/voucher/estimate', json={'billAmount': amount, 'people': people})
    assert data['estimatedAmount'] == amount and data['perPersonAmount'] == expected
    assert data['currencyUnit'] == 'CNY_FEN' and data['transactionPerformed'] is False


def test_offer_conditions_are_unknown_until_explicit_scenario_assumption(ctx):
    actor = ctx.register()
    voucher = ctx.voucher(actor, ctx.shop(actor))
    body = {'billAmount': 20000, 'people': 2, 'voucherId': voucher}
    unknown = ctx.data('POST', '/voucher/estimate', json=body)
    assert unknown['assessment'] == 'requires_conditions' and 'estimatedAmount' not in unknown
    body['conditionsConfirmed'] = True
    scenario = ctx.data('POST', '/voucher/estimate', json=body)
    assert scenario['assessment'] == 'conditional_scenario' and scenario['eligibility'] == 'unverified'
    assert scenario['estimatedAmount'] == 19000 and scenario['perPersonAmount'] == 9500
    assert scenario['transactionPerformed'] is False and scenario['assumptions']
    assert ctx.r.type('stream.orders') == 'none'


@pytest.mark.parametrize('status,begin_delta,end_delta', [(2,-1,1),(1,1,2),(1,-2,-1)])
def test_unlisted_upcoming_expired_offers_are_not_used_in_estimates(ctx, status, begin_delta, end_delta):
    actor = ctx.register()
    now = datetime.now()
    voucher = ctx.voucher(actor, ctx.shop(actor), status=status,
                          beginTime=(now+timedelta(days=begin_delta)).isoformat(), endTime=(now+timedelta(days=end_delta)).isoformat())
    result = ctx.data('POST', '/voucher/estimate', json={'billAmount': 20000,'voucherId': voucher,'conditionsConfirmed': True})
    assert result['assessment'] == 'unavailable' and 'estimatedAmount' not in result


def test_estimate_does_not_fake_savings_when_coupon_cost_is_higher(ctx):
    actor = ctx.register()
    voucher = ctx.voucher(actor, ctx.shop(actor), payValue=2000, actualValue=1000)
    result = ctx.data('POST', '/voucher/estimate', json={'billAmount': 10000,'voucherId': voucher,'conditionsConfirmed': True})
    assert result['estimatedAmount'] == 11000 and result['savings'] == -1000


@pytest.mark.parametrize('body', [{'billAmount': -1},{'billAmount': 1.2},{'billAmount': 100,'people': 0}])
def test_estimate_rejects_invalid_units_and_counts(ctx, body):
    failed(ctx.request('POST', '/voucher/estimate', json=body), 422)
