"""Elke voorspelling bijhouden: de input, de voorspelling, de latency en de modelversie.

Eén regel JSON per voorspelling, naar twee plaatsen:

- de console: die toont Render onder Logs, ook nadat de schijf leeggemaakt is
- een bestand (.jsonl): daaruit berekenen we later de metrieken en de drift
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

# FastAPI handelt verzoeken tegelijk af. Het slot zorgt dat regels niet door elkaar lopen.
_slot = Lock()


def log_voorspellingen(pad: Path, regels: list[dict]) -> None:
    """Schrijf elke voorspelling als één regel JSON naar de console en naar het logboek."""
    tijdstip = datetime.now(UTC).isoformat(timespec="milliseconds")
    tekst = "\n".join(json.dumps({"tijdstip": tijdstip, **regel}) for regel in regels)

    with _slot:
        print(tekst, flush=True)
        try:
            pad.parent.mkdir(parents=True, exist_ok=True)
            with pad.open("a", encoding="utf-8") as bestand:
                bestand.write(tekst + "\n")
        except OSError as fout:
            # Een volle of alleen-lezen schijf mag de voorspelling zelf niet doen mislukken.
            print(f"Logboek niet weggeschreven: {fout}", flush=True)


def lees_logboek(pad: Path) -> list[dict]:
    """Lees de voorspellingen uit een logboek.

    Werkt ook op regels die je uit de Logs van Render haalt: alles vóór de eerste accolade en alle
    regels zonder voorspelling, zoals die van uvicorn, slaan we over.
    """
    voorspellingen = []
    for regel in Path(pad).read_text(encoding="utf-8-sig").splitlines():
        try:
            gegevens = json.loads(regel[regel.index("{") :])
        except ValueError:
            continue
        if "kans" in gegevens:
            voorspellingen.append(gegevens)
    return voorspellingen
