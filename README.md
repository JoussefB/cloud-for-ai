# Predictive Maintenance — Machine Failure Prediction

Voorspel of een machine binnenkort zal falen op basis van sensordata, zodat een technicus
gericht kan worden ingeschakeld vóór het defect optreedt. Gebouwd als binair classificatiemodel
op de [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset) (10.000 rijen sensordata van freesmachines).

**Auteur:** Joussef Boulbane  
**Repository:** [github.com/JoussefB/cloud-for-ai](https://github.com/JoussefB/cloud-for-ai)

---

## Snel starten

```bash
# 1. Virtuele omgeving aanmaken en activeren
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

# 2. Afhankelijkheden installeren
pip install -r requirements.txt

# 3. Dataset downloaden (indien nog niet aanwezig)
python -m src.download_data

# 4. Model trainen (vergelijkt baseline vs challenger, slaat het beste model op)
python -m src.train

# 5. Tests draaien (schema, model en API; de API-tests hebben het model van stap 4 nodig)
pytest

# 6. Stijl- en codekwaliteitscontroles
ruff check .
ruff format --check .

# 7. Voorspellen op data (berekent storingskansen met lage drempelwaarde 0.15)
python -m src.predict data/ai4i2020.csv

```

Draai alle commando's **vanuit de projectmap**, niet vanuit `src/`.

---

## Draaien met Docker

Het image bevat de API, haar packages en het model. Wie het image heeft, heeft enkel Docker nodig.
Om het zelf te bouwen, train je eerst het model met de omgeving uit Snel starten.

```bash
# 1. Model trainen: het zit niet in git, maar moet wel mee in het image
python -m src.train

# 2. Image bouwen (linux/amd64 is wat Render verwacht)
docker build --platform linux/amd64 -t predictive-maintenance-api:1.0.0 .

# 3. Container starten op poort 8000
docker run --rm -p 8000:8000 predictive-maintenance-api:1.0.0
```

Open daarna <http://localhost:8000/docs> om een voorspelling te proberen, of
<http://localhost:8000/health> om te zien of het model geladen is. Stoppen doe je met Ctrl+C.

**Keuzes**

- **Model in het image.** Eén image bevat code én model, dus ze passen altijd bij elkaar.
  Terugrollen is een vorig image starten. Het nadeel: een nieuw model vraagt een nieuwe build.
- **`requirements-api.txt`** bevat enkel wat de API nodig heeft, met vaste versies. Tools als
  pytest en ruff zitten niet in het image. `requirements.txt` gebruikt hetzelfde bestand, zodat
  trainen en voorspellen met dezelfde scikit-learn gebeuren.
- **Geen secrets in het image.** `.env` staat in `.dockerignore`. Een secret geef je mee bij het
  starten, met `docker run -e NAAM=waarde`.

---

## Logboek

De API logt elke voorspelling als één regel JSON: de input, de kans, het alarm, de latency in
milliseconden en de modelversie. Een regel gaat naar twee plaatsen:

- **de console**, te lezen met `docker logs` of op Render onder Logs
- **`logs/voorspellingen.jsonl`**, om later metrieken en drift uit te berekenen

Het bestand staat niet in git en verdwijnt op Render bij elke deploy. Een geweigerd verzoek (422)
staat er niet in, want het model heeft het nooit gezien. Bij `/predict/batch` geldt de latency voor
de hele batch. Daarom staat `batch_grootte` ernaast.

---

## Monitoring

Drie scripts, die je vanuit de projectmap draait. De API moet daarvoor ergens draaien, lokaal of op
Render.

```bash
# 1. Vul het logboek met 200 machines uit de testset, en meet de wachttijd van buitenaf
python -m src.stuur_requests http://localhost:8000

# 2. Service- en modelmetrieken uit het logboek
python -m src.metrieken logboek.txt

# 3. Vergelijk de laatste 200 voorspellingen met de trainingsdata
python -m src.drift logboek.txt
```

`logboek.txt` is een kopie van de logs: `docker logs <container> > logboek.txt`, of de Logs van
Render. Draait de API zonder Docker, laat het pad dan weg. De scripts lezen dan
`logs/voorspellingen.jsonl`.

De driftdetector berekent per feature de PSI, met tien klassen op de kwantielen van de
trainingsdata. Boven 0.25 slaat hij alarm en stopt hij met exitcode 1. Zien hoe dat eruitziet?
Voeg `--verschoven` toe aan stap 1: dan simuleren we een hardere staalsoort, met 25% meer koppel en
een 10% tragere spindel.

---

## CI/CD

Bij elke push naar `main` draait `.github/workflows/ci.yml`:

1. **test-en-bouw**: stijl controleren, model trainen, tests draaien, image bouwen en de container
   uitproberen. Slaagt alles, dan gaat het image naar Docker Hub, met de commit-hash als tag.
2. **deploy**: vraagt Render om precies dat image live te zetten. Deze job start enkel als de
   eerste groen is. Faalt er iets, dan blijft de oude versie draaien.

Instellen in GitHub, onder Settings > Secrets and variables > Actions:

| Naam | Soort | Wat |
|---|---|---|
| `DOCKERHUB_USERNAME` | variable | je gebruikersnaam op Docker Hub |
| `DOCKERHUB_TOKEN` | secret | een access token van Docker Hub (Read & Write) |
| `RENDER_DEPLOY_HOOK_URL` | secret | de deploy hook van je dienst op Render |

Zolang `DOCKERHUB_USERNAME` ontbreekt, test en bouwt de workflow wel, maar pusht en deployt hij niet.

---

## Projectstructuur

Conform de indeling uit les 5:

```
.github/workflows/ci.yml       testen, image bouwen en deployen na elke push
configs/
  default.yaml                 paden, features, doel, seed, drempelwaarde (0.15), minimum recall
ruff.toml                      linter- en formatterregels
Dockerfile                     recept voor het image van de API
.dockerignore                  wat niet mee mag in het image
requirements-api.txt           packages voor de API, met vaste versies
requirements.txt               alles om te ontwikkelen (bevat ook requirements-api.txt)
src/
  __init__.py                  pakketdefinitie
  config.py                    inlezen en valideren van de YAML-config
  schema.py                    Pandera-schema: types, ID-uniciteit, categorieën en fysieke grenzen
  data.py                      data laden en lazy schema-validatie
  train.py                     modellen trainen, vergelijken op Recall en wegschrijven
  app.py                       FastAPI-endpoints, invoervalidatie en foutmeldingen
  logboek.py                   elke voorspelling loggen naar console en bestand
  drift.py                     PSI per feature: logboek vergelijken met de trainingsdata
  metrieken.py                 service- en modelmetrieken uit het logboek
  stuur_requests.py            machines naar de API sturen, gewoon of verschoven
  predict.py                   opgeslagen model laden en batches evalueren
  download_data.py             dataset downloaden van het officiële UCI Machine Learning Repository
  generate_report.py           grafieken en het 2-pagina's PDF-rapport bouwen (ReportLab)
tests/
  conftest.py                  herberekende pytest fixtures (data en getrainde pijplijn)
  test_api.py                  endpoints, inputvalidatie en logging
  test_monitoring.py           driftdetector en metrieken
  test_data.py                 schema-tests (weigering bij foute types, hernoemde kolommen, extreme eenheden)
  test_model.py                ML-tests (uitvoervorm, kansinvarianten [0, 1], persistentie, ondergrens)
notebooks/
  exploratie.py                data-exploratie, correlaties, klasse-onbalans (draaibaar als notebook)
  modelvergelijking.png        vergelijkende verwarringsmatrices bij drempel 0.15
data/
  ai4i2020.csv                 de AI4I 2020 Predictive Maintenance dataset (10.000 rijen)
models/                        bevat het opgeslagen model.joblib (aangemaakt door src.train)
Cloud_for_AI_Deel_2_Rapport.pdf  het officiële 2-pagina's evaluatierapport
```

---

## Modellen & Resultaten

Twee modellen worden vergeleken op de testset (2.000 rijen, 68 defecten) bij de in Deel 1 gekozen drempelwaarde van **0.15**:

| Model | Recall (drempel 0.15) | Precision | F1-Score | Accuracy | Gemiste Defecten (FN) | Valse Alarmen (FP) |
|---|---|---|---|---|---|---|
| **Logistic Regression (Baseline)** | **95.6%** (65/68) | 6.2% | 0.117 | 50.8% | 3 | 979 |
| **Random Forest (Gekozen)** | **91.2%** (62/68) | **34.8%** | **0.504** | **94.0%** | 6 | **116** |

### Waarom we Random Forest behouden
Hoewel de baseline op papier fractioneel hoger scoort op ruwe recall (95.6% vs 91.2%), veroorzaakt het een onacceptabel aantal valse alarmen (979 op 1.932 gezonde machines, precisie slechts 6.2%). Dit leidt onherroepelijk tot **alert fatigue** (meldingsmoeheid bij technici), waardoor meldingen genegeerd worden.  

**Random Forest** vangt ruim 91% van alle storingen en vermindert het aantal valse alarmen met **88%** (van 979 naar 116). Financieel levert dit een **netto meerwaarde van €99.450** op over de testset. Bovendien blijft de inferentietijd onder **1 milliseconde per machine**, wat ruimschoots voldoet aan de softwaremetriek (< 1 seconde).

---

## Data Leakage & Eerlijke Split

1. **Waar zat het risico in de data?**  
   De AI4I 2020 dataset bevat 5 storingsmodus-kolommen: `TWF`, `HDF`, `PWF`, `OSF` en `RNF`. Deze kolommen zijn deterministische sub-labels van de doelvariabele `Machine failure`. Zouden deze als feature worden meegegeven, dan ontstaat 100% data leakage: het model leert triviale identiteitsregels die in een operationele omgeving waardeloos zijn omdat deze diagnoses pas *na demontage* gekend zijn. Deze kolommen en identifiers (`UDI`, `Product ID`) zijn daarom strikt uitgesloten in `configs/default.yaml`.

2. **Hoe weten we dat de split eerlijk is?**  
   We passen een gestratificeerde split toe (`train_test_split(..., stratify=y, test_size=0.2, random_state=42)`), zodat beide subsets exact 3.39% storingen bevatten. Bovendien zitten alle voorbewerkingen (`StandardScaler` en `OneHotEncoder`) hermetisch opgesloten in een Scikit-learn `Pipeline`. De transformers worden uitsluitend gefit op trainingsdata en transformeren testdata blind, waardoor er geen gemiddelden of varianties lekken.

---
