"""Account authentication: verification-code login, password login and password management.

Kept apart from app/api.py so the rules stay testable on their own:
codes live in Redis with a short TTL, passwords are stored as PBKDF2 hashes,
and the issued token keeps the same shape the existing front end expects.
"""

import re
import secrets

from app.config import settings
from app.errors import BusinessError
from app.passwords import (
    PasswordPolicyError,
    hash_password,
    needs_rehash,
    validate_password,
    verify_password,
)


PHONE_PATTERN = re.compile(r"1[3-9][0-9]{9}")
CODE_PATTERN = re.compile(r"[0-9]{6}")

CODE_TTL_SECONDS = 120
TOKEN_TTL_SECONDS = 1800
PASSWORD_FAILURE_LIMIT = 5
PASSWORD_LOCK_SECONDS = 15 * 60


def require_phone(phone: str | None) -> str:
    """Validate a Chinese mobile number."""

    if not phone or not PHONE_PATTERN.fullmatch(phone):
        raise BusinessError("手机号格式错误")
    return phone


def issue_code(svc, phone: str, *, app_env: str | None = None) -> str:
    """Store a development verification code and return it.

    Non-development environments have no SMS provider wired up, so they refuse
    to issue codes instead of silently pretending a message was sent.

    ``app_env`` is passed in by the caller so the deployment environment stays
    a single, patchable decision point at the route layer.
    """

    require_phone(phone)
    environment = settings.app_env if app_env is None else app_env
    if environment != "development":
        raise BusinessError("未配置短信服务，请使用开发环境登录")
    code = f"{secrets.randbelow(1000000):06d}"
    svc.redis.set("login:code:" + phone, code, ex=CODE_TTL_SECONDS)
    return code


def check_code(svc, phone: str, code: str | None) -> None:
    """Consume a verification code, comparing it in constant time."""

    if not code or not CODE_PATTERN.fullmatch(code):
        raise BusinessError("验证码错误")
    cached = svc.redis.get("login:code:" + phone)
    if not cached or not secrets.compare_digest(cached, code):
        raise BusinessError("验证码错误")


def create_user(svc, phone: str, *, password: str | None = None, nick_name: str | None = None) -> dict:
    """Create an account for a phone number that has none yet."""

    with svc.redis.lock("lock:login:" + phone, timeout=15, blocking_timeout=5):
        row = svc.db.one("SELECT * FROM tb_user WHERE phone=:phone LIMIT 1", {"phone": phone})
        if row:
            return row
        values = {
            "phone": phone,
            "nick_name": nick_name or "user_" + secrets.token_hex(5),
            "icon": "",
        }
        if password:
            values["password"] = hash_password(password)
        identifier = svc.db.insert("tb_user", values)
        return svc.db.one("SELECT * FROM tb_user WHERE id=:id", {"id": identifier})


def require_auth_epoch(svc) -> int:
    epoch = svc.auth_epoch()
    if epoch is None:
        raise BusinessError("示例库正在重建，请稍后登录")
    return epoch


def issue_token(svc, row: dict, *, epoch: int | None = None) -> str:
    """Create a session token and mirror it into Redis."""

    if epoch is None:
        epoch = require_auth_epoch(svc)
    token = secrets.token_hex(16)
    with svc.redis.pipeline() as pipe:
        # The stored hash uses nickName for Java compatibility.
        pipe.hset("login:token:" + token, mapping={
            "id": str(row["id"]),
            "nickName": row["nick_name"] or "",
            "icon": row["icon"] or "",
            "auth_epoch": str(epoch),
        })
        pipe.expire("login:token:" + token, TOKEN_TTL_SECONDS)
        pipe.execute()
    return token


def login_with_code(svc, phone: str, code: str) -> str:
    """Log in with a phone verification code, registering the account if needed."""

    require_phone(phone)
    epoch = require_auth_epoch(svc)
    check_code(svc, phone, code)
    row = create_user(svc, phone)
    return issue_token(svc, row, epoch=epoch)


def login_with_password(svc, phone: str, password: str) -> str:
    """Log in with a phone number and password.

    Accounts that were only ever created through the verification-code flow
    have no password yet; those users get a clear instruction instead of a
    generic failure.
    """

    require_phone(phone)
    if not password:
        raise BusinessError("请输入密码")
    epoch = require_auth_epoch(svc)
    row = svc.db.one("SELECT * FROM tb_user WHERE phone=:phone LIMIT 1", {"phone": phone})
    if not row:
        raise BusinessError("账号不存在，请先用验证码登录注册")
    stored = row.get("password") or ""
    if not stored:
        raise BusinessError("该账号尚未设置密码，请用验证码登录后设置密码")
    failure_key = "login:password:failures:" + phone
    with svc.redis.lock("lock:login:password:" + phone, timeout=15, blocking_timeout=5):
        if int(svc.redis.get(failure_key) or 0) >= PASSWORD_FAILURE_LIMIT:
            raise BusinessError("尝试次数过多，请稍后再试")
        if not verify_password(password, stored):
            with svc.redis.pipeline() as pipe:
                pipe.incr(failure_key)
                pipe.expire(failure_key, PASSWORD_LOCK_SECONDS)
                failures, _ = pipe.execute()
            if failures >= PASSWORD_FAILURE_LIMIT:
                raise BusinessError("尝试次数过多，请稍后再试")
            raise BusinessError("手机号或密码不正确")
        if needs_rehash(stored):
            svc.db.update("tb_user", row["id"], {"password": hash_password(password)})
        token = issue_token(svc, row, epoch=epoch)
        svc.redis.delete(failure_key)
        return token


def register_with_password(svc, phone: str, password: str, nick_name: str | None) -> str:
    """Register an account with a password and return a session token."""

    require_phone(phone)
    validate_password(password)
    epoch = require_auth_epoch(svc)
    if svc.db.one("SELECT id FROM tb_user WHERE phone=:phone LIMIT 1", {"phone": phone}):
        raise BusinessError("该手机号已注册，请直接登录")
    row = create_user(svc, phone, password=password, nick_name=nick_name)
    return issue_token(svc, row, epoch=epoch)


def change_password(svc, user_id: int, old_password: str, new_password: str) -> None:
    """Change the password of the signed-in account."""

    validate_password(new_password)
    row = svc.db.one("SELECT * FROM tb_user WHERE id=:id", {"id": user_id})
    if not row:
        raise BusinessError("用户不存在")
    stored = row.get("password") or ""
    if not stored:
        raise BusinessError("该账号尚未设置密码，请先用验证码重置密码")
    if not verify_password(old_password, stored):
        raise BusinessError("原密码不正确")
    if verify_password(new_password, stored):
        raise BusinessError("新密码不能与原密码相同")
    svc.db.update("tb_user", user_id, {"password": hash_password(new_password)})


def reset_password(svc, phone: str, code: str, new_password: str) -> None:
    """Reset a password using a verification code sent to the phone."""

    require_phone(phone)
    validate_password(new_password)
    row = svc.db.one("SELECT id FROM tb_user WHERE phone=:phone LIMIT 1", {"phone": phone})
    if not row:
        raise BusinessError("账号不存在，请先用验证码登录注册")
    check_code(svc, phone, code)
    svc.db.update("tb_user", row["id"], {"password": hash_password(new_password)})


__all__ = [
    "CODE_TTL_SECONDS",
    "TOKEN_TTL_SECONDS",
    "BusinessError",
    "PasswordPolicyError",
    "change_password",
    "check_code",
    "create_user",
    "issue_code",
    "issue_token",
    "login_with_code",
    "login_with_password",
    "register_with_password",
    "require_phone",
    "reset_password",
]
