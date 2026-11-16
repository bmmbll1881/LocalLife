from datetime import datetime
import json
import logging
import re
import secrets
import time

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile

from app.config import settings
from app.schemas import BlogInput, Login, ShopInput, VoucherInput, ExpenseEstimateInput, ok
from app.security import new_token, optional_user, required_user, user_dto
from app.errors import BusinessError
from app.vouchers import VoucherQueries
from app.images import Images

router = APIRouter(prefix="/api", dependencies=[Depends(optional_user)])
log = logging.getLogger(__name__)


def service(request: Request):
    return request.app.state.service


@router.post("/user/code", tags=["用户"])
def send_code(phone: str, svc=Depends(service)):
    if not re.fullmatch(r"1[3-9][0-9]{9}", phone):
        raise BusinessError("手机号格式错误")
    if settings.app_env != "development":
        raise BusinessError("未配置短信服务，请使用开发环境登录")
    code = f"{secrets.randbelow(1000000):06d}"
    svc.redis.set("login:code:" + phone, code, ex=120)
    log.info("本地开发验证码 phone=%s code=%s（未接入真实短信）", phone, code)
    return ok({"code": code, "expires_in": 120})


@router.post("/user/login", tags=["用户"])
def login(form: Login, svc=Depends(service)):
    if not re.fullmatch(r"1[3-9][0-9]{9}", form.phone):
        raise BusinessError("手机号格式错误")
    if not form.code:
        raise BusinessError("请使用验证码登录，原项目未实现密码登录")
    cached = svc.redis.get("login:code:" + form.phone)
    if not re.fullmatch(r"[0-9]{6}", form.code) or not cached or not secrets.compare_digest(cached, form.code):
        raise BusinessError("验证码错误")
    with svc.redis.lock("lock:login:" + form.phone, timeout=15, blocking_timeout=5):
        row = svc.db.one("SELECT * FROM tb_user WHERE phone=:phone LIMIT 1", {"phone": form.phone})
        if not row:
            identifier = svc.db.insert("tb_user", {"phone": form.phone, "nick_name": "user_" + secrets.token_hex(5), "icon": ""})
            row = svc.db.one("SELECT * FROM tb_user WHERE id=:id", {"id": identifier})
    token = new_token()
    with svc.redis.pipeline() as pipe:
        # Existing Java-compatible token hash uses nickName.
        pipe.hset("login:token:" + token, mapping={"id": str(row["id"]), "nickName": row["nick_name"] or "", "icon": row["icon"] or ""})
        pipe.expire("login:token:" + token, 1800)
        pipe.execute()
    return ok(token)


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
                  x: float | None = Query(None, ge=-180, le=180),
                  y: float | None = Query(None, ge=-85.05112878, le=85.05112878),
                  radius: int = Query(5000, ge=1, le=50000), svc=Depends(service)):
    start = (current - 1) * 5
    if (x is None) != (y is None):
        raise BusinessError("经纬度必须同时提供")
    if x is None or y is None:
        return ok(svc.db.rows("SELECT * FROM tb_shop WHERE type_id=:type ORDER BY id LIMIT 5 OFFSET :offset",
                              {"type": typeId, "offset": start}))
    # GEORADIUS keeps nearby search available on Redis 5.x Windows distributions.
    locations = svc.redis.georadius(f"shop:geo:{typeId}", x, y, radius, unit="m",
                                    withdist=True, count=current * 5, sort="ASC")
    selected = locations[start:current * 5]
    rows = svc.db.by_ids("tb_shop", [item[0] for item in selected])
    distances = {int(item[0]): item[1] for item in selected}
    for row in rows:
        row["distance"] = distances[row["id"]]
    return ok(rows)


@router.get("/shop/of/name", tags=["商铺"])
def shops_by_name(name: str = "", current: int = Query(1, ge=1), svc=Depends(service)):
    return ok(svc.db.rows("SELECT * FROM tb_shop WHERE name LIKE :name ORDER BY id LIMIT 10 OFFSET :offset",
                          {"name": f"%{name}%", "offset": (current - 1) * 10}))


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


@router.get("/upload/blog/delete", tags=["上传"])
def delete_image(name: str, user=Depends(required_user), svc=Depends(service)):
    Images(svc.db).delete(name, user["id"])
    return ok()
