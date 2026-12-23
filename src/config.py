"""De configuratie inlezen. Geen paden of parameters hardcoded in de rest van de code."""

from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent.parent


def laad_config(pad: str | Path = PROJECT / "configs" / "default.yaml") -> dict:
    """Lees de YAML-config en maak de paden absoluut."""
    cfg = yaml.safe_load(Path(pad).read_text(encoding="utf-8"))
    cfg["data"]["pad"] = PROJECT / cfg["data"]["pad"]
    cfg["model"]["pad"] = PROJECT / cfg["model"]["pad"]
    cfg["logboek"]["pad"] = PROJECT / cfg["logboek"]["pad"]
    return cfg


def alle_features(cfg: dict) -> list[str]:
    return cfg["features"]["numeriek"] + cfg["features"]["categorisch"]
