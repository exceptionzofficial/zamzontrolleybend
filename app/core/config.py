from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env", ".env.local", "../.env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Zmazon tro||e!"
    app_env: str = "production"
    debug: bool = False

    # Neon / PostgreSQL 16 (populated by `neon deploy` into .env.local or .env)
    database_url: str = "sqlite+aiosqlite:///./data/zmazon_trolle_dev.db"
    database_url_unpooled: str = ""

    # Bootstrap control (NEVER seed dummy products/bills/customers in real mode)
    auto_seed_demo: bool = False
    require_weight_sensor: bool = False

    # Security
    jwt_secret: str = "dev-zmazon-trolle-jwt-secret-change-in-production-32bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    customer_jwt_expire_minutes: int = 10080
    pin_max_attempts: int = 5
    pin_lockout_seconds: int = 300
    edge_shared_secret: str = "dev-edge-shared-secret-change-me"

    # Bootstrap Admin & Staff (created once on empty DB if set)
    bootstrap_admin_email: str = "admin@zmazontrolle.in"
    bootstrap_admin_name: str = "Store Admin"
    bootstrap_admin_password: str = ""
    bootstrap_admin_pin: str = ""
    bootstrap_staff_email: str = "staff@zmazontrolle.in"
    bootstrap_staff_name: str = "Floor Staff"
    bootstrap_staff_password: str = ""
    bootstrap_staff_pin: str = ""

    # OTP (auto-generated on server & auto-filled on client while OTP_AUTO_FILL=true)
    otp_provider: str = "server_auto"
    otp_auto_fill: bool = True
    otp_expire_seconds: int = 300

    # Store defaults
    gst_inclusive: bool = True
    store_width_m: float = 12.0
    store_height_m: float = 8.0
    scan_timeout_seconds: int = 10
    default_weight_tolerance_g: int = 15

    # Razorpay (add test/live keys in .env when ready)
    razorpay_mode: str = "test"
    razorpay_key_id: str = ""
    razorpay_key_secret: str = ""
    razorpay_webhook_secret: str = "rzp_test_webhook_secret_change_me"
    razorpay_api_base: str = "https://api.razorpay.com/v1"
    razorpay_local_sandbox_fallback: bool = False

    # RBI Rules
    rbi_afa_threshold_paise: int = 1_500_000  # ₹15,000.00
    rbi_pre_debit_hours: int = 24
    rbi_allow_instant_exemption: bool = False

    # Vision (commercial-safe Apache-2.0 / MIT only)
    vision_backend: str = "dinov2_onnx"  # dinov2_onnx (Meta DINOv2-Small Apache-2.0) | local_features
    dinov2_onnx_path: str = "./models/dinov2_vits14.onnx"
    vision_match_threshold: float = 0.62
    vision_top_k: int = 3

    # Files
    upload_dir: str = "./data/uploads"
    public_base_url: str = "http://localhost:8000"

    # CORS
    cors_origins: str = (
        "http://localhost:5173,http://localhost:5174,http://localhost:5175,"
        "http://127.0.0.1:5173,http://127.0.0.1:5174,http://127.0.0.1:5175,"
        "http://localhost:4173,http://localhost:4174,http://localhost:4175"
    )

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def is_dev(self) -> bool:
        return self.app_env.lower() in {"development", "dev", "test", "testing"}

    @property
    def has_live_razorpay_keys(self) -> bool:
        return bool(self.razorpay_key_id and self.razorpay_key_secret)

    @property
    def effective_database_url(self) -> str:
        return self.database_url

    @property
    def effective_migration_url(self) -> str:
        return self.database_url_unpooled or self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()
