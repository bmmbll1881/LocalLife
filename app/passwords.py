"""Password hashing for LocalLife accounts.

Uses PBKDF2-HMAC-SHA256 from the standard library so no third-party
cryptography dependency is required. Stored format:

    pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>

The plaintext password never leaves this module and is never logged.
"""

import hashlib
import hmac
import secrets


ALGORITHM = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 260_000
SALT_BYTES = 16
HASH_BYTES = 32

# Keep in step with the database column: tb_user.password is varchar(128).
# "pbkdf2_sha256" (13) + iterations + salt(32 hex) + hash(64 hex) + separators.
MAX_PASSWORD_LENGTH = 128


class PasswordPolicyError(ValueError):
    """The submitted password does not satisfy the account policy."""


def validate_password(password: str) -> None:
    """Reject passwords that are trivially weak or malformed."""

    if not isinstance(password, str):
        raise PasswordPolicyError("密码格式不正确")
    if len(password) < 8:
        raise PasswordPolicyError("密码至少需要 8 个字符")
    if len(password) > 64:
        raise PasswordPolicyError("密码最多 64 个字符")
    if not any(char.isalpha() for char in password):
        raise PasswordPolicyError("密码需要包含字母")
    if not any(char.isdigit() for char in password):
        raise PasswordPolicyError("密码需要包含数字")


def hash_password(password: str, *, iterations: int = DEFAULT_ITERATIONS) -> str:
    """Return a self-describing hash string safe for the password column."""

    if not isinstance(password, str) or not password:
        raise PasswordPolicyError("密码不能为空")
    salt = secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, HASH_BYTES)
    return f"{ALGORITHM}${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    """Check a plaintext password against a stored hash.

    Returns False for missing or unparsable hashes so that legacy rows with an
    empty password column simply fail to authenticate.
    """

    if not isinstance(password, str) or not password:
        return False
    if not stored or not isinstance(stored, str):
        return False

    parts = stored.split("$")
    if len(parts) != 4 or parts[0] != ALGORITHM:
        return False

    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False

    if iterations <= 0 or not salt or not expected:
        return False

    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, len(expected))
    return hmac.compare_digest(candidate, expected)


def needs_rehash(stored: str | None) -> bool:
    """Report whether a stored hash should be replaced on the next login."""

    if not stored or not isinstance(stored, str):
        return True
    parts = stored.split("$")
    if len(parts) != 4 or parts[0] != ALGORITHM:
        return True
    try:
        return int(parts[1]) < DEFAULT_ITERATIONS
    except ValueError:
        return True
