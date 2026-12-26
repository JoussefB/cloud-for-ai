"""Machines naar de API sturen, om een logboek te vullen en de latency van buitenaf te meten.

python -m src.stuur_requests http://localhost:8000
python -m src.stuur_requests https://jouw-dienst.onrender.com --verschoven

Met --verschoven doen we alsof de fabriek overschakelt op een hardere staalsoort: het koppel stijgt
met 25% en de spindel draait 10% trager. De waarden blijven geldig, dus de API weigert ze niet.
"""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import requests

from .config import laad_config
from .data import laad_data
from .train import splits


def verschuif(machines: pd.DataFrame) -> pd.DataFrame:
    """Dezelfde machines, maar met een hardere staalsoort."""
    verschoven = machines.copy()
    verschoven["Torque [Nm]"] = (verschoven["Torque [Nm]"] * 1.25).round(1)
    verschoven["Rotational speed [rpm]"] = (
        (verschoven["Rotational speed [rpm]"] * 0.90).round().astype(int)
    )
    return verschoven


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="het adres van de API, zonder /predict")
    parser.add_argument("--aantal", type=int, default=200)
    parser.add_argument("--verschoven", action="store_true")
    opties = parser.parse_args()
    url = opties.url.rstrip("/")

    cfg = laad_config()
    # Machines uit de testset: die heeft het model tijdens de training nooit gezien.
    X_test = splits(laad_data(cfg["data"]["pad"]), cfg)[1]
    machines = X_test.sample(opties.aantal, random_state=cfg["split"]["seed"])
    if opties.verschoven:
        machines = verschuif(machines)

    with requests.Session() as sessie:
        # Een gratis dienst op Render slaapt na 15 minuten. Eerst wakker maken, dan pas meten.
        start = perf_counter()
        sessie.get(f"{url}/health", timeout=180).raise_for_status()
        print(f"Eerste antwoord na {perf_counter() - start:.1f} s")

        duur = []
        for machine in machines.to_dict(orient="records"):
            start = perf_counter()
            sessie.post(f"{url}/predict", json=machine, timeout=30).raise_for_status()
            duur.append((perf_counter() - start) * 1000)

    print(f"{len(duur)} voorspellingen gekregen")
    print(f"Wachttijd voor de gebruiker, mediaan:     {np.median(duur):.0f} ms")
    print(f"Wachttijd voor de gebruiker, traagste 5%: vanaf {np.percentile(duur, 95):.0f} ms")


if __name__ == "__main__":
    main()
