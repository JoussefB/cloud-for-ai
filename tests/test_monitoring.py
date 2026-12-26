"""Tests voor de driftdetector en de metrieken uit het logboek."""

import pytest

from src.drift import bereken_drift, psi
from src.logboek import lees_logboek, log_voorspellingen
from src.metrieken import bereken_metrieken
from src.stuur_requests import verschuif
from src.train import splits


def test_psi_is_nul_bij_gelijke_verdeling():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0


def test_psi_met_de_hand_nagerekend():
    """(0.8 - 0.5) x ln(0.8 / 0.5) + (0.2 - 0.5) x ln(0.2 / 0.5) = 0.4159"""
    assert psi([0.5, 0.5], [0.8, 0.2]) == pytest.approx(0.4159, abs=0.0001)


def test_gewone_machines_geven_geen_alarm(df, cfg):
    X_train, X_test, _, _ = splits(df, cfg)
    drift = bereken_drift(X_train, X_test.sample(200, random_state=42), cfg)
    assert max(drift.values()) < cfg["drift"]["drempel"]


def test_hardere_staalsoort_geeft_alarm_op_koppel(df, cfg):
    X_train, X_test, _, _ = splits(df, cfg)
    drift = bereken_drift(X_train, verschuif(X_test.sample(200, random_state=42)), cfg)
    assert drift["Torque [Nm]"] > cfg["drift"]["drempel"]
    assert drift["Air temperature [K]"] < cfg["drift"]["drempel"]


def maak_regel(latency_ms: float, kans: float = 0.0, batch_grootte: int = 1) -> dict:
    return {
        "input": {},
        "kans": kans,
        "alarm": kans >= 0.15,
        "latency_ms": latency_ms,
        "batch_grootte": batch_grootte,
        "modelversie": "1.0.0",
    }


def test_metrieken_tellen_latency_van_een_batch_niet_mee():
    regels = [maak_regel(10), maak_regel(20), maak_regel(30, kans=0.9)]
    regels.append(maak_regel(5000, batch_grootte=50))

    m = bereken_metrieken(regels)

    assert m["aantal"] == 4
    assert m["latency_mediaan"] == 20
    assert m["aandeel_alarm"] == 0.25
    assert sum(m["verdeling"]) == 4


def test_logboek_lezen_slaat_andere_regels_over(tmp_path):
    """Kopieer je de Logs van Render, dan staan er ook regels van uvicorn tussen."""
    pad = tmp_path / "render.log"
    log_voorspellingen(pad, [maak_regel(12)])
    regel = pad.read_text(encoding="utf-8")
    pad.write_text(
        'INFO:     "GET /health HTTP/1.1" 200 OK\n2026-12-26T10:00:00Z ' + regel, encoding="utf-8"
    )

    assert [v["latency_ms"] for v in lees_logboek(pad)] == [12]
