from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    alpaca_api_key: str = Field(default="", alias="ALPACA_API_KEY")
    alpaca_secret: str = Field(default="", alias="ALPACA_SECRET")
    alpaca_base_url: str = Field(
        default="https://paper-api.alpaca.markets", alias="ALPACA_BASE_URL"
    )
    alpaca_data_url: str = Field(
        default="https://data.alpaca.markets", alias="ALPACA_DATA_URL"
    )
    ntfy_topic: str = Field(default="algo-trader-alerts", alias="NTFY_TOPIC")
    ntfy_base_url: str = Field(default="https://ntfy.sh", alias="NTFY_BASE_URL")
    fred_api_key: str = Field(default="", alias="FRED_API_KEY")
    db_path: str = Field(default="data/journal.duckdb", alias="DB_PATH")
    data_dir: str = Field(default="data/historical", alias="DATA_DIR")
    results_dir: str = Field(default="data/results", alias="RESULTS_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    paper_only: bool = Field(default=True, alias="PAPER_ONLY")

    def __init__(self, **data: object) -> None:
        super().__init__(**data)
        if "paper" not in self.alpaca_base_url.lower():
            raise RuntimeError(
                "Live trading prohibited. Set ALPACA_BASE_URL to the paper endpoint "
                "(https://paper-api.alpaca.markets)."
            )


settings = Settings()
