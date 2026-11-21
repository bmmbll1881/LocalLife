import secrets

from fastapi import Depends, HTTPException, Request


def authorization_token(request: Request) -> str:
    return request.headers.get("authorization", "").removeprefix("Bearer ").strip()


def optional_user(request: Request):
    token = authorization_token(request)
    internal = request.scope.get("locallife.agent.internal")
    if not token and not internal:
        return None
    svc = request.app.state.service
    redis = svc.redis
    user = redis.hgetall("login:token:" + token) if token else None
    epoch = svc.auth_epoch() if user else None
    # Legacy tokens belong to epoch zero and survive the additive upgrade.
    if epoch is None or user.get("auth_epoch", "0") != str(epoch):
        if internal:
            raise HTTPException(status_code=401, detail="请先登录")
        return None
    request.state.auth_epoch = epoch
    redis.expire("login:token:" + token, 1800)
    return {"id": int(user["id"]), "nickName": user.get("nickName", user.get("nick_name", "")),
            "icon": user.get("icon", "")}


def required_user(user=Depends(optional_user)):
    if not user:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def user_dto(row):
    return {key: row[key] for key in ("id", "nick_name", "icon") if key in row}


def new_token():
    return secrets.token_hex(16)
