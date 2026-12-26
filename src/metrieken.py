"""Service- en modelmetrieken berekenen uit het logboek.

python -m src.metrieken                      het logboek uit de config
python -m src.metrieken pad/naar/logboek     een ander logboek, bv. uit Render
"""

import sys
from pathlib import Path

import numpy as np

from .config import laad_config
from .logboek import lees_logboek

GRENZEN = [0, 0.05, 0.15, 0.50, 1]


def bereken_metrieken(voorspellingen: list[dict]) -> dict:
    """Aantal, latency en verdeling van de voorspellingen."""
    # Bij een batch geldt de latency voor de hele batch, dus die telt hier niet mee.
    latency = [v["latency_ms"] for v in voorspellingen if v["batch_grootte"] == 1]
    kansen = np.array([v["kans"] for v in voorspellingen])
    aantallen, _ = np.histogram(kansen, bins=GRENZEN)

    return {
        "aantal": len(voorspellingen),
        "modelversies": sorted({v["modelversie"] for v in voorspellingen}),
        "latency_mediaan": float(np.median(latency)) if latency else None,
        "latency_p95": float(np.percentile(latency, 95)) if latency else None,
        "kans_gemiddeld": float(kansen.mean()),
        "aandeel_alarm": float(np.mean([v["alarm"] for v in voorspellingen])),
        "verdeling": aantallen.tolist(),
    }


def main(argv: list[str]) -> None:
    cfg = laad_config()
    pad = Path(argv[0]) if argv else cfg["logboek"]["pad"]
    voorspellingen = lees_logboek(pad)
    if not voorspellingen:
        raise SystemExit(f"Geen voorspellingen gevonden in {pad}.")

    m = bereken_metrieken(voorspellingen)
    print("SERVICE")
    print(f"  Voorspellingen:       {m['aantal']}")
    print(f"  Modelversie:          {', '.join(m['modelversies'])}")
    if m["latency_mediaan"] is not None:
        print(f"  Latency, mediaan:     {m['latency_mediaan']:.1f} ms")
        print(f"  Latency, traagste 5%: vanaf {m['latency_p95']:.1f} ms")

    print("MODEL")
    print(f"  Gemiddelde faalkans:  {m['kans_gemiddeld']:.3f}")
    print(f"  Aandeel alarm:        {m['aandeel_alarm']:.1%}")
    for onder, boven, aantal in zip(GRENZEN[:-1], GRENZEN[1:], m["verdeling"], strict=True):
        print(f"  Kans {onder:.2f} tot {boven:.2f}:    {aantal:>5} ({aantal / m['aantal']:.1%})")


if __name__ == "__main__":
    main(sys.argv[1:])
