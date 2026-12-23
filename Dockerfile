# Klein basisimage met Python. Geen alpine: daar ontbreken vaak kant-en-klare
# versies van pandas en scikit-learn.
FROM python:3.12-slim

WORKDIR /app

# Eerst de packages, dan pas de code. Wijzigt enkel je code, dan haalt Docker
# deze stap uit de cache en bouwt het image veel sneller.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY configs/ configs/
# Het model zit niet in git. Draai dus eerst `python -m src.train`.
COPY models/ models/

EXPOSE 8000

# 0.0.0.0 en niet localhost, anders is de API van buiten de container niet bereikbaar.
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
