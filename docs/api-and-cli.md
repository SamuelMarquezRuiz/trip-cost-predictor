# Interfaces, APIs y Contratos

## 1. API REST (FastAPI — `backend/main.py`)

- **URL base local:** `http://localhost:8000`
- **Título / Versión OpenAPI:** `Trip Cost Predictor API` / `1.0.0`
- **Autenticación:** Ninguna (API abierta en entorno local).
- **CORS:** Habilitado vía `CORSMiddleware` para los orígenes configurados en la variable `CORS_ORIGINS` (por defecto `http://localhost:4200` y `https://samuelmarquezruiz.github.io`, con `allow_credentials=True`, `allow_methods=["*"]`, `allow_headers=["*"]`).

### Resumen de Endpoints

| Método | Ruta | Descripción | Códigos de estado |
| --- | --- | --- | --- |
| `GET` | `/health` | Comprobación de disponibilidad del servicio. | `200` |
| `GET` | `/schema` | Sirve `backend/schema.json` para renderizado dinámico del formulario. | `200`, `500` |
| `POST` | `/predict` | Estima el gasto total del viaje en euros a partir de campos opcionales. | `200`, `422`, `500` |

---

### `GET /health`

Comprueba que la aplicación FastAPI responde. No carga `trip_model.joblib` ni `schema.json`.

**Respuesta (`200 OK`):**
```json
{
  "status": "ok"
}
```

---

### `GET /schema`

Devuelve el contenido íntegro de `backend/schema.json`.

**Respuesta (`200 OK`, fragmento real):**
```json
{
  "target": "GASTOFI_TOTAL",
  "currency": "EUR",
  "sections": [
    "Destination & Dates",
    "Trip Details & Logistics",
    "Travel Party",
    "Traveler & Household Profile"
  ],
  "fields": [
    {
      "name": "MES",
      "label": "Travel month",
      "section": "Destination & Dates",
      "type": "categorical",
      "default": 8,
      "options": [
        { "value": 1, "label": "January" }
      ]
    },
    {
      "name": "NPERNOC_CORR",
      "label": "Number of overnight stays (nights)",
      "section": "Trip Details & Logistics",
      "type": "number",
      "default": 3.0,
      "min": 1,
      "max": 60
    }
  ],
  "reference_year": 2026
}
```

**Error (`500 Internal Server Error`):** Si falta `backend/trip_model.joblib` o `backend/schema.json` en disco (`{"detail": "Model artifact not found at ..."}`).

---

### `POST /predict`

Estima el gasto total del viaje en euros. El esquema Pydantic `TripPredictionRequest` declara los 31 campos como opcionales con valor por defecto `None` y `extra="ignore"` (cualquier clave desconocida en el JSON se descarta sin error).

- **Headers:** `Content-Type: application/json`
- **Campos enteros (`int | None`):** `MES`, `DESTESP`, `PAISDEST`, `CCAADEST`, `MOTIV`, `TIPOVIAJ`, `ALOJAPRIN`, `TRANSPRIN`, `PAQUETE`, `BLOQUE_ETAPAS`, `VIAJA_SOLO`, `VIAJA_PAREJA`, `VIAJA_HIJOS`, `VIAJA_OTROSFAMILIARES`, `VIAJA_AMIGOS`, `VIAJA_COMPTRABAJO`, `SEXO`, `CCAA_RESIDENCIA`, `TAMAMU`, `URBA`, `NIVELEST`, `RELAECON`, `TIPHOGAR`, `VIVSEC`, `INGR_HOG`.
- **Campos numéricos (`float | None`):** `NPERNOC_CORR`, `MIEMV`, `MIEMV_15MAS`, `MIEMV_15MENOS`, `EDAD`, `MH`.

#### Ejemplo 1: Petición parcial (solo 4 campos informados, resto `null` u omitidos)

**Petición:**
```json
{
  "MES": 7,
  "DESTESP": 1,
  "NPERNOC_CORR": 4,
  "ALOJAPRIN": 1,
  "TRANSPRIN": null,
  "EDAD": null
}
```

**Respuesta verificada (`200 OK`):**
```json
{
  "estimated_cost": 558.96,
  "currency": "EUR",
  "provided_count": 4,
  "defaulted_count": 27,
  "provided_fields": {
    "MES": 7,
    "DESTESP": 1,
    "NPERNOC_CORR": 4.0,
    "ALOJAPRIN": 1
  }
}
```

#### Ejemplo 2: Petición completa (31 campos)

**Respuesta verificada (`200 OK`):**
```json
{
  "estimated_cost": 1882.44,
  "currency": "EUR",
  "provided_count": 31,
  "defaulted_count": 0,
  "provided_fields": {
    "MES": 12,
    "DESTESP": 6,
    "PAISDEST": 1,
    "CCAADEST": 0,
    "MOTIV": 1,
    "TIPOVIAJ": 8,
    "NPERNOC_CORR": 7.0,
    "ALOJAPRIN": 1,
    "TRANSPRIN": 1,
    "PAQUETE": 1,
    "BLOQUE_ETAPAS": 6,
    "VIAJA_SOLO": 0,
    "VIAJA_PAREJA": 1,
    "VIAJA_HIJOS": 1,
    "VIAJA_OTROSFAMILIARES": 0,
    "VIAJA_AMIGOS": 0,
    "VIAJA_COMPTRABAJO": 0,
    "MIEMV": 3.0,
    "MIEMV_15MAS": 2.0,
    "MIEMV_15MENOS": 1.0,
    "SEXO": 1,
    "EDAD": 46.0,
    "CCAA_RESIDENCIA": 9,
    "TAMAMU": 1,
    "URBA": 1,
    "NIVELEST": 4,
    "RELAECON": 1,
    "TIPHOGAR": 4,
    "MH": 3.0,
    "VIVSEC": 1,
    "INGR_HOG": 6
  }
}
```

**Respuestas de error:**
- `422 Unprocessable Entity`: Si algún campo presente en el JSON no es convertible al tipo Pydantic (`int` o `float`).
- `500 Internal Server Error`: Si fallan la carga de artefactos o la predicción.

---

## 2. Interfaces CLI

### `merge_csvs.py`

Script autónomo para fusionar incrementalmente los CSV de `raw_data/` en `combined_data.csv`.

```bash
python3 merge_csvs.py [--input-dir PATH] [--output PATH] [--rebuild] [--allow-schema-drift]
```

| Flag | Tipo / Default | Comportamiento |
| --- | --- | --- |
| `--input-dir` | `Path`, default `raw_data` | Directorio escaneado en orden alfabético buscando `*.csv`. |
| `--output` | `Path`, default `combined_data.csv` | Ruta del CSV maestro de salida. El manifiesto `.merge_manifest.json` se escribe en `output.parent`. |
| `--rebuild` | Flag booleano | Limpia el manifiesto en memoria y reconstruye `--output` desde cero con los CSV actuales de `--input-dir`. |
| `--allow-schema-drift` | Flag booleano | Permite fusionar CSV con columnas faltantes o adicionales rellenando ausentes con `NaN` en lugar de omitir el archivo. |

**Salida resumida en consola:** Muestra `Input directory`, `Output file`, `Skipped (merged)`, `Skipped (schema)` (si procede), `Newly merged` (con conteo de filas por fichero) y `Total rows`.

---

### `backend/train.py`

Script de entrenamiento y comparación sin argumentos CLI (lee rutas constantes `DATA_PATH = ROOT_DIR / "combined_data.csv"`, `MODEL_PATH = BACKEND_DIR / "trip_model.joblib"`, `SCHEMA_PATH = BACKEND_DIR / "schema.json"`).

```bash
.venv/bin/python backend/train.py
```

**Comportamiento:**
1. Carga `combined_data.csv` y filtra `ORDEN_REP == 1` y `NPERNOC_CORR <= 60` (`150.054` filas actuales).
2. Baraja (`sample(frac=1, random_state=42)`) y divide `80/20` (`random_state=42`).
3. Evalúa `Current (HistGB + log1p)` frente a `VotingEnsemble (Poisson + log1p + L1)` midiendo `MAE`, `RMSE`, `R2`, `Bias`, `Train (s)` y `Size (MB)`.
4. Imprime la tabla comparativa ordenada por `MAE` ascendente y, solo si `VotingEnsemble` mejora el `MAE` de test frente al modelo actual (`70.67 < 71.54` en la última ejecución), reentrena sobre el 100 % de los viajes filtrados y sobreescribe `backend/trip_model.joblib` y `backend/schema.json`.
