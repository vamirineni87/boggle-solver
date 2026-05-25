import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    DICTIONARY_PATH: Path = field(init=False)
    TEMPLATES_DIR: Path = field(init=False)

    NTFY_TOPIC: str = "boggle-solver"
    NTFY_URL: str = "https://ntfy.sh"

    MIN_WORD_LENGTH: int = 3
    MAX_RESULTS: int = 50

    CELL_INSET: float = 0.15
    # Template confidence below this triggers EasyOCR tiebreaker. Audit on real
    # 6x6 boards: agreement-cell conf p10=0.89, disagreement-cell conf p75=0.87.
    # 0.50 leaves a clear margin so good cells skip the ~3.5s EasyOCR pass.
    OCR_CONFIDENCE_THRESHOLD: float = 0.50

    MAX_UPLOAD_BYTES: int = 5_000_000
    COMMON_WORDS_ONLY: bool = True
    NOTIFY_WORDS_PER_GROUP: int = 20
    DEBUG: bool = False

    TORCH_NUM_THREADS: int = 4
    WARP_SIZE: int = 400
    PORT: int = 10001

    DICTIONARY_COMMON_PATH: Path = field(init=False)

    def __post_init__(self):
        self.DICTIONARY_PATH = self.BASE_DIR / "dictionary.txt"
        self.DICTIONARY_COMMON_PATH = self.BASE_DIR / "dictionary_common.txt"
        self.TEMPLATES_DIR = self.BASE_DIR / "templates" / "letters"

        # Override from environment
        for fld in self.__dataclass_fields__:
            env_val = os.environ.get(fld)
            if env_val is not None:
                current = getattr(self, fld)
                if isinstance(current, bool):
                    setattr(self, fld, env_val.lower() in ("1", "true", "yes"))
                elif isinstance(current, int):
                    setattr(self, fld, int(env_val))
                elif isinstance(current, float):
                    setattr(self, fld, float(env_val))
                elif isinstance(current, Path):
                    setattr(self, fld, Path(env_val))
                else:
                    setattr(self, fld, env_val)


EDITABLE_FIELDS: dict[str, type] = {
    "NOTIFY_WORDS_PER_GROUP": int,
    "MAX_RESULTS": int,
    "MIN_WORD_LENGTH": int,
    "COMMON_WORDS_ONLY": bool,
    "DEBUG": bool,
    "NTFY_TOPIC": str,
    "OCR_CONFIDENCE_THRESHOLD": float,
}


def update_settings(cfg: "Settings", **kwargs) -> dict[str, str]:
    """Update editable settings in-place. Returns dict of errors (empty on success)."""
    errors = {}
    for key, value in kwargs.items():
        if key not in EDITABLE_FIELDS:
            errors[key] = f"not an editable field"
            continue
        expected_type = EDITABLE_FIELDS[key]
        try:
            if expected_type is bool:
                if isinstance(value, bool):
                    coerced = value
                elif isinstance(value, str):
                    coerced = value.lower() in ("1", "true", "yes")
                else:
                    coerced = bool(value)
            else:
                coerced = expected_type(value)
            setattr(cfg, key, coerced)
        except (ValueError, TypeError) as e:
            errors[key] = f"invalid value: {e}"
    return errors


def get_editable_settings(cfg: "Settings") -> dict:
    """Return current values of all editable fields."""
    return {key: getattr(cfg, key) for key in EDITABLE_FIELDS}


settings = Settings()
