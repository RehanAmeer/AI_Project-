import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    api_base_url: str
    use_sample_data: bool
    sqlite_path: Path
    sample_dir: Path
    static_dir: Path
    limit_month: int = 1000
    hard_stop_month: int = 950
    limit_today: int = 30

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_key=os.getenv("CRICKET_API_KEY"),
            api_base_url=os.getenv(
                "CRICKET_API_BASE_URL",
                os.getenv(
                    "API_BASE_URL",
                    "https://api.api.sh/espncricinfo/v1",
                ),
            ),
            use_sample_data=_as_bool(os.getenv("USE_SAMPLE_DATA"), True),
            sqlite_path=Path(
                os.getenv("CRICKET_SQLITE_PATH", str(ROOT / "data" / "api_backend.sqlite"))
            ),
            sample_dir=Path(
                os.getenv("CRICKET_SAMPLE_DIR", str(ROOT / "docs" / "api_samples"))
            ),
            static_dir=Path(
                os.getenv("CRICKET_STATIC_DIR", str(ROOT / "static"))
            ),
        )
