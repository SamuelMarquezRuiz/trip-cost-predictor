# trip-cost-predictor

Aplicación full-stack para estimar el gasto total de viajes con pernoctación de residentes en España a partir de microdatos de la Encuesta de Turismo de Residentes (INE ETR / Familitur). Integra un script de ingesta incremental de CSV, un pipeline `VotingRegressor` en `scikit-learn`, una API REST en FastAPI y una interfaz web standalone en Angular.

## Índice de Documentación Técnica

| Documento | Contenido |
| --- | --- |
| [Arquitectura y Visión General](docs/architecture.md) | Propósito del sistema, stack con versiones exactas, arquitectura cliente-servidor/batch, diagrama del pipeline ML y árbol de directorios. |
| [Modelo de Datos y Persistencia](docs/data-model.md) | Artefactos en disco (`combined_data.csv`, `.merge_manifest.json`, `schema.json`, `trip_model.joblib`), diagrama ER, catálogo de 31 variables + 9 derivadas y gestión de caché. |
| [Interfaces, APIs y Contratos](docs/api-and-cli.md) | Especificación completa de `GET /health`, `GET /schema`, `POST /predict` con payloads reales, y referencia CLI de `merge_csvs.py` y `backend/train.py`. |
| [Flujos Críticos, Operación y Deuda Técnica](docs/flows-and-operations.md) | Diagramas de secuencia de ingesta, entrenamiento e inferencia, validaciones/seguridad, guía de operación local y auditoría de deuda técnica. |

## Inicio Rápido en Local

### 1. Instalar dependencias

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd frontend && npm install && cd ..
```

### 2. Actualizar dataset y reentrenar (opcional)

```bash
.venv/bin/python merge_csvs.py
.venv/bin/python backend/train.py
```

### 3. Levantar backend y frontend

```bash
# Terminal 1: API FastAPI en http://localhost:8000
.venv/bin/uvicorn backend.main:app --reload --port 8000

# Terminal 2: UI Angular en http://localhost:4200
cd frontend && npm start
```

## Despliegue (GitHub Pages + Backend Docker)

- **Frontend (GitHub Pages):** El workflow [deploy-pages.yml](.github/workflows/deploy-pages.yml) compila `frontend/` con `npm run build:gh-pages` (`--base-href /trip-cost-predictor/`) e inyecta la variable de repositorio `API_BASE_URL` en `environment.prod.ts`.
- **Backend (Render / Docker):** [render.yaml](render.yaml) y [backend/Dockerfile](backend/Dockerfile) empaquetan la API FastAPI + `trip_model.joblib` con `CORS_ORIGINS` configurable. Consulta los pasos completos en [Flujos Críticos, Operación y Deuda Técnica](docs/flows-and-operations.md).
