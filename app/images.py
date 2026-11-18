"""Uploaded image ownership is stored in MySQL, never inferred from the supplied path."""
from pathlib import Path
import secrets
import warnings

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.errors import BusinessError


def valid_image_header(header, suffix):
    if suffix in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if suffix == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix == ".gif":
        return header.startswith((b"GIF87a", b"GIF89a"))
    if suffix == ".webp":
        return header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    return False


def verify_image(path, suffix):
    expected = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.gif': 'GIF', '.webp': 'WEBP'}[suffix]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.format != expected or image.width * image.height > 20_000_000:
                    raise BusinessError('图片类型不匹配或像素超过2000万')
                image.verify()
            # verify() alone does not decode JPEG pixels; reject truncated image bodies too.
            with Image.open(path) as image:
                image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise BusinessError('图片内容无效或已损坏') from error


class Images:
    def __init__(self, db):
        self.db = db
        self.root = settings.image_upload_dir.resolve()

    def validate_for_blog(self, images, user_id, connection):
        paths = images.split(',')
        if not 1 <= len(paths) <= 9 or any(not path.startswith('/imgs/blogs/') for path in paths):
            raise BusinessError('笔记必须包含1至9张本地探店图片')
        for image in sorted(set(paths)):
            relative = image[6:]
            if '..' in relative.split('/') or ':' in relative or '\\' in relative:
                raise BusinessError('错误的图片路径')
            destination = (self.root / relative).resolve()
            if not destination.is_relative_to(self.root) or not destination.is_file():
                raise BusinessError('笔记图片不存在')
            registered = self.db.one('SELECT user_id,status FROM tb_upload WHERE path=:path FOR UPDATE',
                                     {'path': '/' + relative}, connection)
            if registered and (registered['user_id'] != user_id or registered['status'] != 'uploaded'):
                raise BusinessError('笔记图片不属于当前用户或已被删除')

    def save(self, upload, user_id):
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
            raise BusinessError("仅支持 jpg、png、gif、webp 图片")
        if upload.size is not None and upload.size > settings.max_upload_bytes:
            raise BusinessError("图片不得超过10MB")
        if not valid_image_header(upload.file.read(16), suffix):
            raise BusinessError("图片内容与文件类型不匹配")
        upload.file.seek(0)
        if not self.db.one("SELECT id FROM tb_user WHERE id=:id", {"id": user_id}):
            raise BusinessError("用户不存在")
        relative = Path("blogs") / str(user_id) / (secrets.token_hex(16) + suffix)
        path = "/" + relative.as_posix()
        destination = (self.root / relative).resolve()
        if not destination.is_relative_to(self.root):
            raise BusinessError("错误的文件路径")
        destination.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        try:
            with destination.open("xb") as output:
                while chunk := upload.file.read(65536):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise BusinessError("图片不得超过10MB")
                    output.write(chunk)
            verify_image(destination, suffix)
            self.db.execute("INSERT INTO tb_upload(path,user_id,status) VALUES (:path,:user,'uploaded')",
                            {"path": path, "user": user_id})
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finally:
            upload.file.close()
        return path

    def save_avatar(self, upload, user_id):
        """Store a profile avatar and return its public path."""

        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
            raise BusinessError("仅支持 jpg、png、gif、webp 图片")
        if upload.size is not None and upload.size > settings.max_upload_bytes:
            raise BusinessError("图片不得超过10MB")
        if not valid_image_header(upload.file.read(16), suffix):
            raise BusinessError("图片内容与文件类型不匹配")
        upload.file.seek(0)
        if not self.db.one("SELECT id FROM tb_user WHERE id=:id", {"id": user_id}):
            raise BusinessError("用户不存在")
        relative = Path("avatars") / str(user_id) / (secrets.token_hex(16) + suffix)
        path = "/" + relative.as_posix()
        destination = (self.root / relative).resolve()
        if not destination.is_relative_to(self.root):
            raise BusinessError("错误的文件路径")
        destination.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        try:
            with destination.open("xb") as output:
                while chunk := upload.file.read(65536):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise BusinessError("图片不得超过10MB")
                    output.write(chunk)
            verify_image(destination, suffix)
            self.db.execute("INSERT INTO tb_upload(path,user_id,status) VALUES (:path,:user,'uploaded')",
                            {"path": path, "user": user_id})
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finally:
            upload.file.close()
        return path

    def delete(self, supplied, user_id):
        relative = supplied.replace("\\", "/")
        if relative.startswith("/imgs/"):
            relative = relative[6:]
        # Reject traversal even if normalization would happen to end inside the root.
        if ".." in relative.split("/") or ":" in relative:
            raise BusinessError("错误的文件名称")
        path = "/" + relative.lstrip("/")
        destination = (self.root / path.lstrip("/")).resolve()
        if not destination.is_relative_to(self.root / "blogs"):
            raise BusinessError("错误的文件名称")
        with self.db.transaction() as conn:
            record = self.db.one("SELECT * FROM tb_upload WHERE path=:path FOR UPDATE", {"path": path}, conn)
            if not record:
                raise HTTPException(404, "图片不存在或未登记所属用户")
            if record["user_id"] != user_id:
                raise HTTPException(403, "无权删除其他用户的图片")
            if record["status"] == "deleted":
                return
            used = self.db.one("SELECT id FROM tb_blog WHERE FIND_IN_SET(:image,images)>0 LIMIT 1", {"image": "/imgs" + path}, conn)
            if used:
                raise BusinessError("图片已用于已发布笔记，不能删除")
            if destination.is_dir():
                raise BusinessError("错误的文件名称")
            destination.unlink(missing_ok=True)
            self.db.execute("UPDATE tb_upload SET status='deleted' WHERE path=:path", {"path": path}, conn)
