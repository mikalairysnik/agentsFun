import os
from pathlib import Path
from dotenv import load_dotenv

project_root = Path(__file__).parent.parent.parent
load_dotenv(project_root / ".env")


class Config:

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    USE_REASONING = os.getenv("USE_REASONING", "false").lower() == "true"
    REASONING_MODEL = os.getenv("REASONING_MODEL", "o1-mini")

    DATABASE_PATH = os.getenv("DATABASE_PATH", str(project_root / "payment_routing.db"))

    DATA_DIR = project_root / "data"
    TRANSACTIONS_CSV = "/Users/m.rysnik/Downloads/transactions.csv"
    MIDS_CONFIG_JSON = "/Users/m.rysnik/Downloads/mids_config.json"
    MERCHANT_RATES_JSON = "/Users/m.rysnik/Downloads/merchant_rates.json"

    MAX_RETRIES = 3
    TASK_TIMEOUT = 30

    @classmethod
    def validate(cls):
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set in environment")


config = Config()
