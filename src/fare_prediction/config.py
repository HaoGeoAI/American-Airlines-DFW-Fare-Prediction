from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FARE_", env_file=".env", extra="ignore")

    model_path: Path = PROJECT_ROOT / "artifacts" / "aa_dfw_fare_model.joblib"
    tracking_uri: str = "http://127.0.0.1:5000"
    experiment_name: str = "aa-dfw-fare-prediction"
    api_url: str = "http://localhost:8000"
    log_level: str = "INFO"


settings = Settings()
