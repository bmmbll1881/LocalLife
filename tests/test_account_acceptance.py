"""Acceptance for password accounts, profile editing and notifications.

Runs against the real MySQL and Redis instances with a fresh schema and a
namespaced key prefix per case, like the other acceptance modules.
"""

from dataclasses import replace

import pytest


def failed(response, status=200):
    assert response.status_code == status, response.text
    body = response.json()
    assert body['success'] is False, body
    assert body.get('errorMsg')
    return body


def test_11_password_registration_stores_a_hash_and_signs_in(ctx):
    phone = '13911110001'
    token = ctx.data('POST', '/user/register', json={
        'phone': phone,
        'password': 'Local2026',
        'nickName': '密码用户',
    })

    row = ctx.db.one('SELECT * FROM tb_user WHERE phone=:phone', {'phone': phone})
    assert row is not None
    # The plaintext password must never reach the database.
    assert row['password'] != 'Local2026'
    assert row['password'].startswith('pbkdf2_sha256$')
    assert row['nick_name'] == '密码用户'

    # The issued token works immediately.
    assert ctx.data('GET', '/user/me', type('A', (), {'token': token})())['id'] == row['id']


def test_11_password_login_accepts_the_registered_secret(ctx):
    phone = '13911110002'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})

    token = ctx.data('POST', '/user/login', json={'phone': phone, 'password': 'Local2026'})
    assert token
    assert ctx.data('GET', '/user/me', type('A', (), {'token': token})())['id']


@pytest.mark.parametrize('password', ['short1', 'nodigitshere', '12345678', ''])
def test_11_weak_passwords_are_rejected(ctx, password):
    body = failed(ctx.request('POST', '/user/register', json={
        'phone': '13911110003',
        'password': password,
    }))
    assert '密码' in body['errorMsg']


def test_11_duplicate_registration_is_refused(ctx):
    phone = '13911110004'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})
    body = failed(ctx.request('POST', '/user/register', json={
        'phone': phone,
        'password': 'Other2026',
    }))
    assert '已注册' in body['errorMsg']


def test_11_wrong_password_is_refused_without_leaking_the_reason(ctx):
    phone = '13911110005'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})
    body = failed(ctx.request('POST', '/user/login', json={
        'phone': phone,
        'password': 'Wrong2026',
    }))
    # The message must not reveal whether the account exists.
    assert '密码' in body['errorMsg'] or '手机号' in body['errorMsg']
    assert 'Local2026' not in str(body)


def test_11_unknown_account_cannot_log_in_with_a_password(ctx):
    body = failed(ctx.request('POST', '/user/login', json={
        'phone': '13911110006',
        'password': 'Local2026',
    }))
    assert '账号不存在' in body['errorMsg']


def password_account(ctx, phone='13911110100'):
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})
    return phone, 'login:password:failures:' + phone


def wrong_password(ctx, phone):
    return failed(ctx.request('POST', '/user/login', json={
        'phone': phone, 'password': 'Wrong2026',
    }))


def test_password_four_failures_still_allow_correct_login(ctx):
    phone, key = password_account(ctx)
    for _ in range(4):
        assert wrong_password(ctx, phone)['errorMsg'] == '手机号或密码不正确'
    assert ctx.r.get(key) == '4'
    assert ctx.data('POST', '/user/login', json={'phone': phone, 'password': 'Local2026'})
    assert ctx.r.get(key) is None


def test_password_fifth_failure_locks_even_the_correct_password_with_ttl(ctx):
    phone, key = password_account(ctx)
    for _ in range(4):
        wrong_password(ctx, phone)
    assert wrong_password(ctx, phone)['errorMsg'] == '尝试次数过多，请稍后再试'
    assert ctx.r.get(key) == '5'
    assert 890 <= ctx.r.ttl(key) <= 900
    # A blocked attempt must neither clear nor extend the lock.
    ctx.r.expire(key, 600)
    body = failed(ctx.request('POST', '/user/login', json={
        'phone': phone, 'password': 'Local2026',
    }))
    assert body['errorMsg'] == '尝试次数过多，请稍后再试'
    assert wrong_password(ctx, phone)['errorMsg'] == body['errorMsg']
    assert ctx.r.get(key) == '5'
    assert 590 <= ctx.r.ttl(key) <= 600


def test_password_success_resets_consecutive_failure_count(ctx):
    phone, key = password_account(ctx)
    wrong_password(ctx, phone)
    assert ctx.r.get(key) == '1'
    ctx.data('POST', '/user/login', json={'phone': phone, 'password': 'Local2026'})
    assert ctx.r.exists(key) == 0
    wrong_password(ctx, phone)
    assert ctx.r.get(key) == '1'


def test_password_lock_does_not_block_verification_code_login(ctx):
    phone, key = password_account(ctx)
    for _ in range(5):
        wrong_password(ctx, phone)
    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    assert ctx.data('POST', '/user/login', json={'phone': phone, 'code': code})
    assert ctx.r.get(key) == '5'


def test_unknown_password_account_keeps_its_existing_message(ctx):
    phone = '13911110101'
    for _ in range(6):
        assert wrong_password(ctx, phone)['errorMsg'] == '账号不存在，请先用验证码登录注册'
    assert ctx.r.get('login:password:failures:' + phone) is None


def test_11_code_only_account_explains_how_to_set_a_password(ctx):
    phone = '13911110007'
    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    ctx.data('POST', '/user/login', json={'phone': phone, 'code': code})

    body = failed(ctx.request('POST', '/user/login', json={
        'phone': phone,
        'password': 'Local2026',
    }))
    assert '尚未设置密码' in body['errorMsg']


def test_11_password_can_be_reset_with_a_verification_code(ctx):
    phone = '13911110008'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})

    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    ctx.data('POST', '/user/password/reset', json={
        'phone': phone,
        'code': code,
        'newPassword': 'Reset2026',
    })

    assert ctx.data('POST', '/user/login', json={'phone': phone, 'password': 'Reset2026'})
    failed(ctx.request('POST', '/user/login', json={'phone': phone, 'password': 'Local2026'}))


def test_11_reset_requires_a_valid_code(ctx):
    phone = '13911110009'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})
    body = failed(ctx.request('POST', '/user/password/reset', json={
        'phone': phone,
        'code': '000000',
        'newPassword': 'Reset2026',
    }))
    assert '验证码' in body['errorMsg']


def test_11_signed_in_user_can_change_the_password(ctx):
    phone = '13911110010'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})
    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    token = ctx.data('POST', '/user/login', json={'phone': phone, 'code': code})
    actor = type('A', (), {'token': token})()

    body = failed(ctx.request('PUT', '/user/password', actor, json={
        'oldPassword': 'Wrong2026',
        'newPassword': 'Changed2026',
    }))
    assert '原密码' in body['errorMsg']

    ctx.data('PUT', '/user/password', actor, json={
        'oldPassword': 'Local2026',
        'newPassword': 'Changed2026',
    })
    assert ctx.data('POST', '/user/login', json={'phone': phone, 'password': 'Changed2026'})


def test_11_changing_to_the_same_password_is_refused(ctx):
    phone = '13911110011'
    ctx.data('POST', '/user/register', json={'phone': phone, 'password': 'Local2026'})
    code = ctx.data('POST', '/user/code', params={'phone': phone})['code']
    token = ctx.data('POST', '/user/login', json={'phone': phone, 'code': code})
    actor = type('A', (), {'token': token})()

    body = failed(ctx.request('PUT', '/user/password', actor, json={
        'oldPassword': 'Local2026',
        'newPassword': 'Local2026',
    }))
    assert '相同' in body['errorMsg']


def test_11_password_operations_require_identity(ctx):
    # Changing a password needs a session; registration is open by design.
    failed(ctx.request('PUT', '/user/password', json={
        'oldPassword': 'Local2026',
        'newPassword': 'Changed2026',
    }), 401)


def test_12_profile_can_be_saved_and_read_back(ctx):
    actor = ctx.register()
    ctx.data('PUT', '/user/info', actor, json={
        'city': '杭州',
        'introduce': '常在运河边吃饭',
        'gender': 1,
        'nickName': '新的昵称',
    })

    info = ctx.data('GET', f'/user/info/{actor.id}', actor)
    assert info['city'] == '杭州'
    assert info['introduce'] == '常在运河边吃饭'
    assert info['gender'] == 1

    me = ctx.data('GET', '/user/me', actor)
    assert me['nickName'] == '新的昵称'


def test_12_profile_update_rejects_a_foreign_icon_path(ctx):
    actor = ctx.register()
    body = failed(ctx.request('PUT', '/user/info', actor, json={
        'icon': 'https://example.com/avatar.png',
    }))
    assert '头像' in body['errorMsg']


def test_12_profile_update_requires_identity(ctx):
    failed(ctx.request('PUT', '/user/info', json={'city': '杭州'}), 401)


def test_12_notifications_report_likes_and_followers(ctx):
    author = ctx.register()
    reader = ctx.register()
    shop = ctx.shop(author)
    blog = ctx.blog(author, shop)

    ctx.data('PUT', f'/blog/like/{blog}', reader)
    ctx.data('PUT', f'/follow/{author.id}/true', reader)

    payload = ctx.data('GET', '/user/notifications', author)
    assert any(item['userId'] == reader.id for item in payload['likes'])
    assert any(item['userId'] == reader.id for item in payload['followers'])


def test_12_notifications_require_identity(ctx):
    failed(ctx.request('GET', '/user/notifications'), 401)


def test_12_production_environment_refuses_to_send_codes(ctx, monkeypatch):
    import app.api as api
    monkeypatch.setattr(api, 'settings', replace(ctx.settings, app_env='production'))
    body = failed(ctx.request('POST', '/user/code', params={'phone': '13911110013'}))
    assert '短信' in body['errorMsg']
