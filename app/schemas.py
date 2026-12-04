from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def camel(name: str) -> str:
    first, *rest = name.split("_")
    return first + "".join(part.capitalize() for part in rest)


def public(value: Any):
    if isinstance(value, dict):
        return {camel(str(key)): public(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [public(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def ok(data=None, *, meta=None):
    return {
        "success": True,
        **({"data": public(data)} if data is not None else {}),
        **({"meta": public(meta)} if meta is not None else {}),
    }


def fail(message):
    return {"success": False, "errorMsg": message}


class Input(BaseModel):
    model_config = ConfigDict(alias_generator=camel, populate_by_name=True, extra="ignore")


class Login(Input):
    phone: str
    code: str | None = None
    password: str | None = None


class PasswordRegister(Input):
    phone: str
    password: str
    nick_name: str | None = Field(default=None, min_length=1, max_length=32)


class PasswordChange(Input):
    old_password: str
    new_password: str


class PasswordReset(Input):
    phone: str
    code: str
    new_password: str


class UserInfoInput(Input):
    city: str | None = Field(default=None, max_length=64)
    introduce: str | None = Field(default=None, max_length=128)
    gender: int | None = Field(default=None, ge=0, le=1)
    birthday: date | None = None
    nick_name: str | None = Field(default=None, min_length=1, max_length=32)
    icon: str | None = Field(default=None, max_length=255)


class ShopInput(Input):
    id: int | None = Field(default=None, gt=0)
    name: str | None = Field(default=None, min_length=1, max_length=128)
    type_id: int | None = Field(default=None, gt=0)
    images: str | None = None
    area: str | None = None
    address: str | None = None
    x: float | None = Field(default=None, ge=-180, le=180)
    y: float | None = Field(default=None, ge=-85.05112878, le=85.05112878)
    avg_price: int | None = Field(default=None, ge=0)
    sold: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)
    score: int = Field(default=0, ge=0, le=50)
    open_hours: str | None = None


class BlogInput(Input):
    shop_id: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=255)
    images: str = Field(min_length=1, max_length=2048)
    content: str = Field(min_length=1, max_length=2048)


class VoucherInput(Input):
    shop_id: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=255)
    sub_title: str | None = None
    rules: str | None = None
    pay_value: int = Field(ge=0)
    actual_value: int = Field(ge=0)
    type: int = Field(default=0, ge=0, le=1)
    status: int = Field(default=1, ge=1, le=3)
    begin_time: datetime | None = None
    end_time: datetime | None = None


class ExpenseEstimateInput(Input):
    bill_amount: int = Field(ge=0, le=1_000_000_000, description="用户给定情景中的原始消费总额，单位分，不是消费承诺")
    people: int = Field(default=1, ge=1, le=1000)
    voucher_id: int | None = Field(default=None, gt=0)
    conditions_confirmed: bool = Field(default=False, description="仅表示用户接受所述适用假设，不代表商户资格核验")
