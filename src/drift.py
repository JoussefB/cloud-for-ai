"""Data drift opsporen: lijkt de input van nu nog op de data waarmee het model getraind is?

Per feature berekenen we de PSI (Population Stability Index):

    PSI = som van (huidig - referentie) x ln(huidig / referentie)

Huidig en referentie zijn het aandeel rijen in elke klasse. 0 betekent: precies dezelfde verdeling.

python -m src.drift                      het logboek uit de config
python -m src.drift pad/naar/logboek     een ander logboek, bv. uit Render
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import alle_features, laad_config
from .data import laad_data
from .logboek import lees_logboek
from .train import splits

# Een lege klasse zou ln(0) geven, daarom krijgt ze een heel klein aandeel.
KLEINSTE_AANDEEL = 0.0001


def psi(referentie: np.ndarray, huidig: np.ndarray) -> float:
    """De PSI tussen twee lijsten met aandelen per klasse."""
    referentie = np.clip(referentie, KLEINSTE_AANDEEL, None)
    huidig = np.clip(huidig, KLEINSTE_AANDEEL, None)
    return float(np.sum((huidig - referentie) * np.log(huidig / referentie)))


def psi_numeriek(referentie: pd.Series, huidig: pd.Series, klassen: int) -> float:
    """Verdeel in klassen op de kwantielen van de referentie, en vergelijk de aandelen."""
    grenzen = np.unique(np.quantile(referentie, np.linspace(0, 1, klassen + 1)[1:-1]))

    def aandelen(waarden: pd.Series) -> np.ndarray:
        klasse = np.searchsorted(grenzen, waarden)
        return np.bincount(klasse, minlength=len(grenzen) + 1) / len(waarden)

    return psi(aandelen(referentie), aandelen(huidig))


def psi_categorisch(referentie: pd.Series, huidig: pd.Series) -> float:
    """Bij een categorie is elke waarde een klasse."""
    waarden = sorted(set(referentie) | set(huidig))
    return psi(
        referentie.value_counts(normalize=True).reindex(waarden, fill_value=0).to_numpy(),
        huidig.value_counts(normalize=True).reindex(waarden, fill_value=0).to_numpy(),
    )


def bereken_drift(referentie: pd.DataFrame, huidig: pd.DataFrame, cfg: dict) -> dict[str, float]:
    """De PSI van elke feature, de hoogste eerst."""
    resultaat = {
        naam: psi_numeriek(referentie[naam], huidig[naam], cfg["drift"]["klassen"])
        for naam in cfg["features"]["numeriek"]
    }
    for naam in cfg["features"]["categorisch"]:
        resultaat[naam] = psi_categorisch(referentie[naam], huidig[naam])
    return dict(sorted(resultaat.items(), key=lambda paar: paar[1], reverse=True))


def main(argv: list[str]) -> int:
    cfg = laad_config()
    pad = Path(argv[0]) if argv else cfg["logboek"]["pad"]
    venster, drempel = cfg["drift"]["venster"], cfg["drift"]["drempel"]

    voorspellingen = lees_logboek(pad)[-venster:]
    if len(voorspellingen) < venster:
        raise SystemExit(
            f"Te weinig voorspellingen: {len(voorspellingen)}, we hebben er {venster} nodig."
        )

    huidig = pd.DataFrame([v["input"] for v in voorspellingen])[alle_features(cfg)]
    referentie = splits(laad_data(cfg["data"]["pad"]), cfg)[0]
    drift = bereken_drift(referentie, huidig, cfg)

    print(
        f"Referentie: {len(referentie)} trainingsrijen. Venster: laatste {venster} voorspellingen."
    )
    print(f"\n{'feature':<26}{'PSI':>8}")
    for naam, waarde in drift.items():
        print(f"{naam:<26}{waarde:>8.3f}{'  DRIFT' if waarde > drempel else ''}")

    alarm = max(drift.values()) > drempel
    print(f"\n{'ALARM' if alarm else 'Geen alarm'} (drempel {drempel})")
    # Exitcode 1 bij drift, zodat een geplande taak of workflow erop kan reageren.
    return 1 if alarm else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
