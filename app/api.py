from datetime import datetime
import json
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile

from app import auth
from app.config import settings
from app.schemas import (
    BlogInput,
    ExpenseEstimateInput,
    Login,
    PasswordChange,
    PasswordRegister,
    PasswordReset,
    ShopInput,
    UserInfoInput,
    VoucherInput,
    ok,
)
from app.security import optional_user, required_user, user_dto
from app.errors import BusinessError
from app.passwords import PasswordPolicyError
from app.vouchers import VoucherQueries
from app.images import Images

router = APIRouter(prefix="/api", dependencies=[Depends(optional_user)])
log = logging.getLogger(__name__)


def service(request: Request):
    return request.app.state.service


@router.get("/user/auth-methods", tags=["用户"])
def auth_methods():
    return ok({"verification_code": settings.app_env == "development"})


@router.post("/user/code", tags=["用户"])
def send_code(phone: str, svc=Depends(service)):
    code = auth.issue_code(svc, phone, app_env=settings.app_env)
    log.info("本地开发验证码 phone=%s code=%s（未接入真实短信）", phone, code)
    return ok({"code": code, "expires_in": auth.CODE_TTL_SECONDS})


@router.post("/user/login", tags=["用户"])
def login(form: Login, svc=Depends(service)):
    if form.password:
        return ok(auth.login_with_password(svc, form.phone, form.password))
    if not form.code:
        raise BusinessError("请输入验证码或密码")
    return ok(auth.login_with_code(svc, form.phone, form.code))


@router.post("/user/register", tags=["用户"])
def register(form: PasswordRegister, svc=Depends(service)):
    try:
        token = auth.register_with_password(svc, form.phone, form.password, form.nick_name)
    except PasswordPolicyError as error:
        raise BusinessError(str(error)) from None
    return ok(token)


@router.put("/user/password", tags=["用户"])
def change_password(form: PasswordChange, user=Depends(required_user), svc=Depends(service)):
    try:
        auth.change_password(svc, user["id"], form.old_password, form.new_password)
    except PasswordPolicyError as error:
        raise BusinessError(str(error)) from None
    return ok()


@router.post("/user/password/reset", tags=["用户"])
def reset_password(form: PasswordReset, svc=Depends(service)):
    try:
        auth.reset_password(svc, form.phone, form.code, form.new_password)
    except PasswordPolicyError as error:
        raise BusinessError(str(error)) from None
    return ok()


@router.post("/user/logout", tags=["用户"])
def logout(request: Request, user=Depends(required_user), svc=Depends(service)):
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    svc.redis.delete("login:token:" + token)
    return ok()


@router.get("/user/me", tags=["用户"])
def me(user=Depends(required_user)):
    return ok(user)


@router.get("/user/info/{user_id}", tags=["用户"])
def user_info(user_id: int, user=Depends(required_user), svc=Depends(service)):
    row = svc.db.one("SELECT * FROM tb_user_info WHERE user_id=:id", {"id": user_id})
    if row:
        row.pop("create_time", None)
        row.pop("update_time", None)
    return ok(row or {})


@router.put("/user/info", tags=["用户"])
def update_user_info(data: UserInfoInput, request: Request,
                     user=Depends(required_user), svc=Depends(service)):
    """Save the signed-in user's own profile."""

    values = data.model_dump(exclude_none=True)
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()

    nick_name = values.pop("nick_name", None)
    if nick_name:
        svc.db.update("tb_user", user["id"], {"nick_name": nick_name})
        # The session hash carries the nickname, so keep it in step.
        if token:
            svc.redis.hset("login:token:" + token, "nickName", nick_name)

    icon = values.pop("icon", None)
    if icon is not None:
        if icon and not icon.startswith("/imgs/"):
            raise BusinessError("头像路径不合法")
        svc.db.update("tb_user", user["id"], {"icon": icon})
        if token:
            svc.redis.hset("login:token:" + token, "icon", icon)

    if values:
        existing = svc.db.one("SELECT user_id FROM tb_user_info WHERE user_id=:id", {"id": user["id"]})
        if existing:
            svc.db.update("tb_user_info", user["id"], values, key="user_id")
        else:
            svc.db.insert("tb_user_info", {"user_id": user["id"], **values})

    return ok()


@router.get("/user/notifications", tags=["用户"])
def notifications(user=Depends(required_user), svc=Depends(service)):
    """Likes on my own notes and accounts that follow me."""

    likes = svc.db.rows(
        "SELECT l.blog_id AS blog_id, b.title AS title, u.id AS user_id, u.nick_name AS nick_name, "
        "u.icon AS icon, FROM_UNIXTIME(l.liked_at/1000) AS liked_at FROM tb_blog_like l "
        "JOIN tb_blog b ON b.id=l.blog_id JOIN tb_user u ON u.id=l.user_id "
        "WHERE b.user_id=:id ORDER BY l.liked_at DESC LIMIT 30",
        {"id": user["id"]},
    )

    followers = svc.db.rows(
        "SELECT u.id AS user_id, u.nick_name AS nick_name, u.icon AS icon, f.create_time AS followed_at "
        "FROM tb_follow f JOIN tb_user u ON u.id=f.user_id "
        "WHERE f.follow_user_id=:id ORDER BY f.id DESC LIMIT 30",
        {"id": user["id"]},
    )

    return ok({"likes": likes, "followers": followers})


@router.post("/user/sign", tags=["签到"])
def sign(user=Depends(required_user), svc=Depends(service)):
    now = datetime.now()
    svc.redis.setbit(f"sign:{user['id']}:{now:%Y%m}", now.day - 1, 1)
    return ok()


@router.get("/user/signCount", tags=["签到"])
def sign_count(user=Depends(required_user), svc=Depends(service)):
    now = datetime.now()
    values = svc.redis.bitfield(f"sign:{user['id']}:{now:%Y%m}").get(f"u{now.day}", 0).execute()
    value = values[0] or 0
    count = 0
    while value & 1:
        count += 1
        value >>= 1
    return ok(count)


@router.get("/user/{user_id}", tags=["用户"])
def get_user(user_id: int, user=Depends(required_user), svc=Depends(service)):
    row = svc.db.one("SELECT * FROM tb_user WHERE id=:id", {"id": user_id})
    return ok(user_dto(row) if row else None)


@router.get("/stats", tags=["系统"])
def stats(svc=Depends(service)):
    """Public counters shown on the home page."""

    shop_count = svc.db.one("SELECT COUNT(*) AS total FROM tb_shop")["total"]
    blog_count = svc.db.one("SELECT COUNT(*) AS total FROM tb_blog")["total"]
    user_count = svc.db.one("SELECT COUNT(*) AS total FROM tb_user")["total"]
    return ok({
        "shops": shop_count,
        "blogs": blog_count,
        "users": user_count,
        "city": "杭州",
    })


@router.get("/shop-type/list", tags=["商铺"])
def shop_types(svc=Depends(service)):
    raw = svc.redis.get("shopTypeList")
    if raw:
        return ok(json.loads(raw))
    rows = svc.db.rows("SELECT id, name, icon, sort FROM tb_shop_type ORDER BY sort, id")
    svc.redis.set("shopTypeList", json.dumps(rows, ensure_ascii=False), ex=1800)
    return ok(rows)


@router.get("/shop/of/type", tags=["商铺"])
def shops_by_type(typeId: int, current: int = Query(1, ge=1),
                  sortBy: str = Query("", pattern="^(score|comments)$"),
                  x: float | None = Query(None, ge=-180, le=180),
                  y: float | None = Query(None, ge=-85.05112878, le=85.05112878),
                  radius: int = Query(5000, ge=1, le=50000), svc=Depends(service),
                  page_size: Annotated[int, Query(alias="pageSize", ge=1, le=50)] = 5):
    start = (current - 1) * page_size
    if (x is None) != (y is None):
        raise BusinessError("经纬度必须同时提供")
    if x is None or y is None:
        order = {"score": "score DESC, id", "comments": "comments DESC, id"}.get(sortBy, "id")
        one_fn = getattr(svc.db, "one", None)
        total = one_fn("SELECT COUNT(*) AS c FROM tb_shop WHERE type_id=:type", {"type": typeId})["c"] if callable(one_fn) else None
        rows = svc.db.rows(
            f"SELECT * FROM tb_shop WHERE type_id=:type ORDER BY {order} LIMIT :limit OFFSET :offset",
            {"type": typeId, "limit": page_size, "offset": start},
        )
        return ok(rows, meta={
            "current": current,
            "page_size": page_size,
            **({"total": total, "has_more": start + len(rows) < total} if total is not None else {"has_more": len(rows) >= page_size}),
        })
    # GEORADIUS keeps nearby search available on Redis 5.x Windows distributions.
    locations = svc.redis.georadius(f"shop:geo:{typeId}", x, y, radius, unit="m",
                                    withdist=True, count=current * page_size + 1, sort="ASC")
    has_more = len(locations) > current * page_size
    selected = locations[start:current * page_size]
    rows = svc.db.by_ids("tb_shop", [item[0] for item in selected])
    distances = {int(item[0]): item[1] for item in selected}
    for row in rows:
        row["distance"] = distances[row["id"]]
    return ok(rows, meta={"current": current, "page_size": page_size, "has_more": has_more})


@router.get("/shop/of/name", tags=["商铺"])
def shops_by_name(name: str = "", current: int = Query(1, ge=1),
                  match_category: bool = Query(False, alias="matchCategory"),
                  budget_per_person_fen: int | None = Query(None, alias="budgetPerPersonFen", ge=0, le=1_000_000_000),
                  svc=Depends(service),
                  page_size: Annotated[int, Query(alias="pageSize", ge=1, le=50)] = 10):
    offset = (current - 1) * page_size
    order = "s.id"
    params: dict[str, object] = {"name": f"%{name}%"}
    if budget_per_person_fen is not None:
        # 商铺登记价记录为整数元，预算仍以整数分传输。
        order = "CASE WHEN s.avg_price <= :budget THEN 0 WHEN s.avg_price IS NULL THEN 1 ELSE 2 END, s.id"
        params["budget"] = budget_per_person_fen // 100
    where = "s.name LIKE :name"
    match_mode = "name"
    matched_type = None
    one_fn = getattr(svc.db, "one", None)
    if match_category and callable(one_fn) and (keyword := name.strip()):
        matched_type = one_fn(
            "SELECT id, name FROM tb_shop_type WHERE TRIM(name)=:exact ORDER BY id LIMIT 1",
            {"exact": keyword},
        )
        if matched_type:
            params["exact"] = keyword
            params["type_id"] = matched_type["id"]
            exact_shop = bool(one_fn("SELECT 1 FROM tb_shop WHERE TRIM(name)=:exact LIMIT 1", {"exact": keyword}))
            if exact_shop:
                match_mode = "category_and_shop"
                order = f"CASE WHEN TRIM(s.name)=:exact THEN 0 ELSE 1 END, {order}"
            else:
                match_mode = "category"
            where = "(s.type_id=:type_id OR TRIM(s.name)=:exact)"
    total = one_fn(f"SELECT COUNT(*) AS c FROM tb_shop s WHERE {where}", params)["c"] if callable(one_fn) else None
    rows = svc.db.rows(
        f"SELECT s.* FROM tb_shop s WHERE {where} ORDER BY {order} LIMIT :limit OFFSET :offset",
        params | {"limit": page_size, "offset": offset},
    )
    meta = {
        "current": current,
        "page_size": page_size,
        **({"total": total, "has_more": offset + len(rows) < total} if total is not None else {"has_more": len(rows) >= page_size}),
        "match": match_mode,
        **({"type_id": matched_type["id"], "type_name": matched_type["name"]} if matched_type else {}),
    }
    return ok(rows, meta=meta)


@router.get("/shop/{shop_id}", tags=["商铺"])
def get_shop(shop_id: int, svc=Depends(service)):
    row = svc.cache.get(shop_id)
    if not row:
        raise BusinessError("店铺id不存在")
    return ok(row)


@router.post("/shop", tags=["商铺"])
def create_shop(data: ShopInput, user=Depends(required_user), svc=Depends(service)):
    values = data.model_dump(exclude_none=True)
    if not all(key in values for key in ("name", "type_id", "images", "address", "x", "y")):
        raise BusinessError("缺少商铺名称、分类、图片、地址或坐标")
    identifier = svc.save_shop(values)
    return ok(identifier)


@router.put("/shop", tags=["商铺"])
def update_shop(data: ShopInput, user=Depends(required_user), svc=Depends(service)):
    if data.id is None:
        raise BusinessError("店铺id不存在")
    svc.save_shop(data.model_dump(exclude_unset=True), data.id)
    return ok()


@router.get("/blog/hot", tags=["笔记"])
def hot_blogs(current: int = Query(1, ge=1), user=Depends(optional_user), svc=Depends(service)):
    rows = svc.db.rows("SELECT * FROM tb_blog ORDER BY liked DESC, id DESC LIMIT 10 OFFSET :offset",
                       {"offset": (current - 1) * 10})
    return ok(svc.enrich_blogs(rows, user))


@router.get("/blog/of/me", tags=["笔记"])
def my_blogs(current: int = Query(1, ge=1), user=Depends(required_user), svc=Depends(service)):
    rows = svc.db.rows("SELECT * FROM tb_blog WHERE user_id=:id ORDER BY id DESC LIMIT 10 OFFSET :offset",
                       {"id": user["id"], "offset": (current - 1) * 10})
    return ok(svc.enrich_blogs(rows, user))


@router.get("/blog/of/user", tags=["笔记"])
def user_blogs(id: int, current: int = Query(1, ge=1), user=Depends(required_user), svc=Depends(service)):
    rows = svc.db.rows("SELECT * FROM tb_blog WHERE user_id=:id ORDER BY id DESC LIMIT 10 OFFSET :offset",
                       {"id": id, "offset": (current - 1) * 10})
    return ok(svc.enrich_blogs(rows, user))


@router.get("/blog/of/follow", tags=["笔记"])
def followed_blogs(lastId: int | None = None, LastId: int | None = None,
                   offset: int = Query(0, ge=0), user=Depends(required_user), svc=Depends(service)):
    maximum = lastId if lastId is not None else LastId
    if maximum is None:
        maximum = int(time.time() * 1000) + 1
    return ok(svc.feed(user, maximum, offset))


@router.get("/blog/likes/{blog_id}", tags=["笔记"])
def blog_likes(blog_id: int, user=Depends(required_user), svc=Depends(service)):
    rows = svc.db.rows("SELECT u.id,u.nick_name,u.icon FROM tb_blog_like l JOIN tb_user u ON u.id=l.user_id "
                       "WHERE l.blog_id=:id ORDER BY l.liked_at,u.id LIMIT 5", {"id": blog_id})
    return ok(rows)


@router.get("/blog/{blog_id}", tags=["笔记"])
def get_blog(blog_id: int, user=Depends(required_user), svc=Depends(service)):
    row = svc.db.one("SELECT * FROM tb_blog WHERE id=:id", {"id": blog_id})
    if not row:
        raise BusinessError("笔记不存在")
    return ok(svc.enrich_blogs([row], user)[0])


@router.put("/blog/like/{blog_id}", tags=["笔记"])
def like_blog(blog_id: int, user=Depends(required_user), svc=Depends(service)):
    svc.like_blog(blog_id, user["id"])
    return ok()


@router.post("/blog", tags=["笔记"])
def create_blog(data: BlogInput, user=Depends(required_user), svc=Depends(service)):
    return ok(svc.publish_blog(data.model_dump(), user["id"]))


@router.get("/follow/or/not/{follow_id}", tags=["关注"])
def is_follow(follow_id: int, user=Depends(required_user), svc=Depends(service)):
    row = svc.db.one("SELECT id FROM tb_follow WHERE user_id=:user AND follow_user_id=:follow LIMIT 1",
                      {"user": user["id"], "follow": follow_id})
    return ok(bool(row))


@router.get("/follow/common/{other_id}", tags=["关注"])
def common_follows(other_id: int, user=Depends(required_user), svc=Depends(service)):
    # SQL is authoritative, including after migration to an empty Redis.
    rows = svc.db.rows("SELECT DISTINCT u.id, u.nick_name, u.icon FROM tb_user u "
                       "JOIN tb_follow a ON a.follow_user_id=u.id AND a.user_id=:mine "
                       "JOIN tb_follow b ON b.follow_user_id=u.id AND b.user_id=:other ORDER BY u.id",
                       {"mine": user["id"], "other": other_id})
    return ok(rows)


@router.put("/follow/{follow_id}/{is_following}", tags=["关注"])
def follow(follow_id: int, is_following: bool, user=Depends(required_user), svc=Depends(service)):
    svc.follow(user["id"], follow_id, is_following)
    return ok()


@router.get("/voucher/list/{shop_id}", tags=["优惠决策"])
def vouchers(shop_id: int, svc=Depends(service)):
    return ok(VoucherQueries(svc.db).list(shop_id))


@router.post("/voucher/estimate", tags=["优惠决策"])
def estimate_expense(data: ExpenseEstimateInput, svc=Depends(service)):
    return ok(VoucherQueries(svc.db).estimate(data))


@router.post("/voucher", tags=["优惠资料"])
def create_voucher(data: VoucherInput, user=Depends(required_user), svc=Depends(service)):
    if not svc.db.one("SELECT id FROM tb_shop WHERE id=:id", {"id": data.shop_id}):
        raise BusinessError("商铺不存在")
    values = data.model_dump()
    for name in ("begin_time", "end_time"):
        value = values[name]
        if value and value.tzinfo:
            values[name] = value.astimezone().replace(tzinfo=None)
    if bool(values['begin_time']) != bool(values['end_time']):
        raise BusinessError("优惠有效期必须同时提供起止时间")
    if data.type == 1 and not values['begin_time']:
        raise BusinessError("限时优惠必须提供有效期")
    if values['begin_time'] and values['begin_time'] >= values['end_time']:
        raise BusinessError("结束时间必须晚于开始时间")
    return ok(svc.db.insert("tb_voucher", values))


@router.get("/shop/{shop_id}/evidence", tags=["口碑证据"])
def shop_evidence(shop_id: int, current: int = Query(1, ge=1), svc=Depends(service)):
    return ok(VoucherQueries(svc.db).evidence(shop_id, current))


@router.post("/upload/blog", tags=["上传"])
def upload_blog(file: UploadFile = File(...), user=Depends(required_user), svc=Depends(service)):
    return ok(Images(svc.db).save(file, user["id"]))


@router.post("/upload/avatar", tags=["上传"])
def upload_avatar(request: Request, file: UploadFile = File(...),
                  user=Depends(required_user), svc=Depends(service)):
    path = "/imgs" + Images(svc.db).save_avatar(file, user["id"])
    svc.db.update("tb_user", user["id"], {"icon": path})
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if token:
        svc.redis.hset("login:token:" + token, "icon", path)
    return ok(path)


@router.get("/upload/blog/delete", tags=["上传"])
def delete_image(name: str, user=Depends(required_user), svc=Depends(service)):
    Images(svc.db).delete(name, user["id"])
    return ok()
