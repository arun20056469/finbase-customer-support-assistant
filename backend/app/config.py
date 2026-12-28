"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

CATEGORY_MAP: dict[str, str] = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}

CATEGORY_LABELS: dict[str, str] = {
    "fixed_deposits_wealth": "Fixed Deposits & Wealth Products",
    "payments_upi": "Payments, UPI & Refund Settlement",
    "credit_cards": "Credit Cards",
    "savings_banking": "Savings Accounts & Banking Operations",
    "personal_loans": "Personal Loans",
    "kyc_security": "KYC, Compliance & Security",
}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "fixed_deposits_wealth": (
        "fixed deposit", "fd ", "fd rate", "fd tenure", "deposit amount", "maturity",
        "senior citizen", "premature withdrawal", "compounding", "wealth", "recurring deposit",
    ),
    "payments_upi": (
        "upi", "failed transaction", "reverse", "reversal", "refund", "payment",
        "pin reset", "cooling period", "auto-reversal", "merchant", "rtgs", "neft", "imps",
    ),
    "credit_cards": (
        "credit card", "cashback", "joining fee", "annual fee", "reward point",
        "card variant", "neo card", "credit limit", "card eligibility", "revolving",
    ),
    "savings_banking": (
        "savings account", "zero balance", "interest slab", "atm charge", "passbook",
        "banking", "savings rate", "account transfer", "debit card", "minimum balance",
        "savings", "atm", "cash withdrawal", "ledger balance", "fund transfer",
    ),
    "personal_loans": (
        "personal loan", "foreclosure", "prepayment", "part-prepayment", "cibil",
        "emi", "processing fee", "loan eligibility", "apr", "loan tenure", "loan amount",
    ),
    "kyc_security": (
        "kyc", "video kyc", "aadhaar", "pan card", "fraud", "otp", "security",
        "account takeover", "compliance", "suspicious transaction", "report fraud", "risk tier",
        "minimum kyc", "kyc tier", "officially valid document",
    ),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "FinBase Customer Support Assistant"
    app_env: str = "development"
    log_level: str = "INFO"

    llm_provider: str = "gemini"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = "https://api.groq.com/openai/v1"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_backend: str = "fastembed"  # ONNX runtime of all-MiniLM-L6-v2; "sentence-transformers" also supported

    vector_db_path: str = "./vector_store"
    collection_name: str = "finbase_knowledge"

    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 4
    retrieval_pool_size: int = 24
    relevance_threshold: float = 0.35
    use_hybrid_search: bool = True
    hybrid_alpha: float = 0.65
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    frontend_url: str = "http://localhost:5173"
    cors_origins: str = ""
    max_question_length: int = 1000
    rate_limit_per_minute: int = 30
    conversation_ttl_minutes: int = 60
    conversation_max_turns: int = 10

    @property
    def vector_path(self) -> Path:
        p = Path(self.vector_db_path)
        return p if p.is_absolute() else (BASE_DIR / p).resolve()

    @property
    def allowed_origins(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        origins.extend([self.frontend_url, "http://localhost:5173", "http://127.0.0.1:5173"])
        if self.app_env != "production":
            origins.extend(["http://localhost:3000", "http://127.0.0.1:3000"])
        return sorted(set(origins))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
