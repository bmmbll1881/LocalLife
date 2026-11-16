from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv
from sqlalchemy import URL

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    db_host: str = os.getenv("DB_HOST", "127.0.0.1")
    db_port: int = int(os.getenv("DB_PORT", "3306"))
    db_name: str = os.getenv("DB_NAME", "locallife")
    db_username: str = os.getenv("DB_USERNAME", "root")
    db_password: str = os.getenv("DB_PASSWORD", "")
    redis_host: str = os.getenv("REDIS_HOST", "127.0.0.1")
    redis_port: int = int(os.getenv("REDIS_PORT", "56379"))
    redis_password: str | None = os.getenv("REDIS_PASSWORD") or None
    redis_database: int = int(os.getenv("REDIS_DATABASE", "0"))
    initialize_redis: bool = os.getenv("INITIALIZE_REDIS", "false").lower() == "true"
    image_upload_dir: Path = Path(os.getenv("IMAGE_UPLOAD_DIR", str(ROOT / "frontend" / "imgs")))
    max_upload_bytes: int = 10 * 1024 * 1024

    def __post_init__(self):
        directory = self.image_upload_dir
        if not directory.is_absolute():
            directory = ROOT / directory
        object.__setattr__(self, "image_upload_dir", directory.resolve())

    @property
    def database_url(self):
        return os.getenv("DATABASE_URL") or URL.create(
            "mysql+pymysql", username=self.db_username, password=self.db_password,
            host=self.db_host, port=self.db_port, database=self.db_name,
            query={"charset": "utf8mb4"},
        )


settings = Settings()
