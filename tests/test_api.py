"""Tests voor het FastAPI endpoint en inputvalidatie (les 9 / deel 3 vereisten).

Test of:
1. Health endpoint en root informatie leveren.
2. Geldige payloads een predictie en alarm teruggeven.
3. Ongeldige payloads een nette 422 JSON fout geven (geen stacktrace!).
4. Fysische grenzen (negatieve slijtage, extreme temperaturen) netjes afgevangen worden.
"""

import json

import pytest
from fastapi.testclient import TestClient

from src.app import app, laad_model_en_config


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(app) as test_client:
        # Tests schrijven naar een tijdelijk logboek, niet naar het echte.
        _, cfg = laad_model_en_config()
        cfg["logboek"]["pad"] = tmp_path_factory.mktemp("logs") / "voorspellingen.jsonl"
        yield test_client


@pytest.fixture
def logboek(client):
    """Een leeg logboek, en een functie om de regels eruit te lezen."""
    _, cfg = laad_model_en_config()
    pad = cfg["logboek"]["pad"]
    pad.unlink(missing_ok=True)

    def lees() -> list[dict]:
        if not pad.exists():
            return []
        return [json.loads(regel) for regel in pad.read_text(encoding="utf-8").splitlines()]

    return lees


def test_root_endpoint(client):
    """Controleer of de root endpoint metadata teruggeeft."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert data["decision_threshold"] == 0.15


def test_health_endpoint(client):
    """Controleer of de healthcheck aangeeft dat het model geladen is."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_modelversie_staat_in_elk_antwoord(client, cfg):
    """Health, predict en batch geven de modelversie uit de config terug."""
    payload = {
        "Type": "L",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0,
    }
    verwacht = cfg["model"]["versie"]

    assert client.get("/health").json()["model_version"] == verwacht
    assert client.post("/predict", json=payload).json()["model_version"] == verwacht

    batch = client.post("/predict/batch", json=[payload, payload]).json()
    assert [p["model_version"] for p in batch["predictions"]] == [verwacht, verwacht]


def test_predict_normale_machine(client):
    """Een machine met normale parameters mag geen alarm triggeren."""
    payload = {
        "Type": "L",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "failure_probability" in data
    assert 0.0 <= data["failure_probability"] <= 1.0
    assert data["threshold"] == 0.15
    assert data["alarm"] is False
    assert data["status"] == "NORMAL_OPERATION"


def test_predict_defecte_machine_triggert_alarm(client):
    """Een machine met zware overbelasting (hoog koppel + maximale slijtage) moet alarm slaan."""
    payload = {
        "Type": "L",
        "Air temperature [K]": 304.0,
        "Process temperature [K]": 313.0,
        "Rotational speed [rpm]": 1200,
        "Torque [Nm]": 75.0,  # Zeer hoog koppel
        "Tool wear [min]": 240,  # Kritieke gereedschapsslijtage
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["alarm"] is True
    assert data["failure_probability"] >= 0.15
    assert data["status"] == "WARNING_FAILURE_PREDICTED"
    assert "Spoedinspectie vereist" in data["action"]


def test_validatie_onbekend_type_geeft_422_zonder_stacktrace(client):
    """Een ongeldig type (bv. 'Z' ipv L/M/H) moet een nette 422 fout geven, geen 500 error."""
    payload = {
        "Type": "Z",  # Ongeldig
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "Validatiefout in invoergegevens"
    assert "details" in data
    # Bevat geen Python stacktrace
    assert "Traceback" not in response.text


def test_validatie_negatieve_slijtage_geeft_422(client):
    """Negatieve tool wear is fysisch onmogelijk en moet netjes geweigerd worden."""
    payload = {
        "Type": "L",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": -15,  # Onmogelijk
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "Validatiefout in invoergegevens"


def test_validatie_ontbrekend_veld_geeft_422(client):
    """Als een verplicht veld ontbreekt (bv. Torque), moet de API 422 geven."""
    payload = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        # Torque ontbreekt
        "Tool wear [min]": 10,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_batch_prediction(client):
    """Test of meerdere machines tegelijk in batch verwerkt kunnen worden."""
    batch_payload = [
        {
            "Type": "L",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1551,
            "Torque [Nm]": 42.8,
            "Tool wear [min]": 0,
        },
        {
            "Type": "H",
            "Air temperature [K]": 304.0,
            "Process temperature [K]": 313.0,
            "Rotational speed [rpm]": 1200,
            "Torque [Nm]": 75.0,
            "Tool wear [min]": 240,
        },
    ]
    response = client.post("/predict/batch", json=batch_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


PAYLOAD = {
    "Type": "L",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0,
}


def test_voorspelling_komt_in_het_logboek(client, logboek, cfg):
    """Elke voorspelling logt de input, de voorspelling, de latency en de modelversie."""
    antwoord = client.post("/predict", json=PAYLOAD).json()

    regels = logboek()
    assert len(regels) == 1
    assert regels[0]["input"] == PAYLOAD
    assert regels[0]["kans"] == antwoord["failure_probability"]
    assert regels[0]["alarm"] == antwoord["alarm"]
    assert regels[0]["latency_ms"] > 0
    assert regels[0]["modelversie"] == cfg["model"]["versie"]


def test_batch_logt_een_regel_per_machine(client, logboek):
    client.post("/predict/batch", json=[PAYLOAD, PAYLOAD, PAYLOAD])

    regels = logboek()
    assert len(regels) == 3
    assert all(regel["batch_grootte"] == 3 for regel in regels)


def test_geweigerde_invoer_komt_niet_in_het_logboek(client, logboek):
    """Een 422 bereikt het model nooit, dus er is geen voorspelling om te loggen."""
    client.post("/predict", json={**PAYLOAD, "Type": "Z"})
    assert logboek() == []


def test_kapot_logboek_houdt_de_voorspelling_niet_tegen(client, tmp_path, monkeypatch):
    """Kan het logboek niet geschreven worden, dan krijgt de klant toch zijn antwoord."""
    _, cfg = laad_model_en_config()
    bestand = tmp_path / "geen_map"
    bestand.write_text("ik ben een bestand")
    monkeypatch.setitem(cfg["logboek"], "pad", bestand / "voorspellingen.jsonl")

    assert client.post("/predict", json=PAYLOAD).status_code == 200
