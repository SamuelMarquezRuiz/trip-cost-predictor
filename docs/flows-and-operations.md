# Flujos Críticos, Operación y Deuda Técnica

## 1. Flujos Críticos y Lógica de Negocio

### Flujo A: Fusión Incremental y Escritura Atómica (`merge_csvs.py`)

```mermaid
sequenceDiagram
    participant U as "Usuario / CLI"
    participant M as "merge_csvs.py"
    participant MAN as ".merge_manifest.json"
    participant RAW as "raw_data/*.csv"
    participant OUT as "combined_data.csv"

    U->>M: "Ejecuta merge_csvs.py"
    M->>MAN: "Carga hashes SHA-256 previos (o vacio si --rebuild)"
    M->>RAW: "Lista *.csv ordenados por nombre"
    loop Por cada fichero CSV
        M->>M: "Calcula SHA-256"
        alt Hash coincide con manifiesto
            M->>M: "Omite fichero (idempotente)"
        else Fichero nuevo o modificado
            M->>RAW: "Detecta encoding (utf-8-sig/utf-8/latin-1) y separador (,/;/tab)"
            M->>M: "Lee como dtype=str y valida esquema (align_schema)"
        end
    end
    opt Hay nuevos datos validos
        M->>OUT: "Escribe temporal, verifica cabeceras y os.replace()"
        M->>MAN: "Escribe temporal y os.replace()"
    end
    M-->>U: "Imprime resumen de omitidos, fusionados y total de filas"
```

### Flujo B: Entrenamiento Comparativo y Exportación (`backend/train.py`)

```mermaid
sequenceDiagram
    participant U as "Operador"
    participant T as "backend/train.py"
    participant CSV as "combined_data.csv"
    participant JOB as "backend/trip_model.joblib"
    participant SCH as "backend/schema.json"

    U->>T: "Ejecuta backend/train.py"
    T->>CSV: "Lee CSV (sep=',', decimal=',')"
    T->>T: "Filtra ORDEN_REP == 1 y NPERNOC_CORR <= 60 (150.054 filas)"
    T->>T: "Divide 80% train / 20% test (random_state=42)"
    T->>T: "Entrena y evalua Current (HistGB + log1p)"
    T->>T: "Entrena y evalua VotingEnsemble (Poisson + log1p + L1)"
    alt ensemble_mae < current_mae
        T->>T: "Reentrena VotingEnsemble sobre el 100% de X, y"
        T->>JOB: "Exporta Pipeline ganador con joblib.dump"
        T->>SCH: "Genera schema.json con defaults y reference_year=2026"
    else Sin mejora en MAE
        T-->>U: "Mantiene artefacto previo sin sobrescribir"
    end
```

### Flujo C: Ciclo de Vida de Petición Online (`frontend` → `backend/main.py`)

```mermaid
sequenceDiagram
    participant B as "Navegador (Angular)"
    participant API as "FastAPI (:8000)"
    participant MOD as "VotingRegressor Pipeline"

    B->>API: "GET /schema"
    API->>API: "get_artifacts() carga trip_model.joblib y schema.json"
    API-->>B: "200 OK (4 secciones, 31 campos, options, defaults)"
    B->>B: "Inicializa formValues con null ('I don't know / Not decided')"
    opt Usuario selecciona un preset rapido
        B->>B: "applyPreset() rellena perfil y dispara submit()"
    end

    B->>API: "POST /predict (JSON con campos opcionales)"
    API->>API: "Rellena None/omitidos con defaults de schema.json"
    API->>API: "Construye DataFrame (31 cols) y asigna ANYO = reference_year (2026)"
    API->>MOD: "model.predict(df)"
    MOD->>MOD: "add_domain_features -> OrdinalEncoder -> VotingRegressor"
    MOD-->>API: "Prediccion en EUR (euros escala original)"
    API->>API: "Asegura prediction = max(0.0, prediction) y redondea a 2 decimales"
    API-->>B: "200 OK (estimated_cost, provided_count, defaulted_count, provided_fields)"
    B->>B: "Muestra coste total, coste/noche, coste/viajero y chips eliminables"
```

### Validaciones, Errores, Concurrencia y Seguridad

- **Integridad de ingesta (`merge_csvs.py`):** Escribe en ficheros temporales dentro del mismo directorio y valida que el archivo temporal no esté vacío y sea legible con `pd.read_csv(..., nrows=5)` antes de invocar `os.replace()`. Si un CSV tiene columnas extra o faltantes y no se pasa `--allow-schema-drift`, se omite con `WARNING` sin registrarse en `.merge_manifest.json`.
- **Tolerancia a categorías desconocidas y nulos:** `OrdinalEncoder` está configurado con `handle_unknown="use_encoded_value"`, `unknown_value=-1` y `encoded_missing_value=-1`, evitando fallos en producción ante códigos no vistos en entrenamiento.
- **División segura en features de dominio:** En `backend/features.py`, `HH_TRAVEL_SHARE` y `CHILD_SHARE` usan `np.maximum(MH, 1)` y `np.maximum(MIEMV, 1)` para impedir divisiones por cero.
- **Validación HTTP:** FastAPI + Pydantic validan los tipos de `TripPredictionRequest` ignorando campos extra (`extra="ignore"`). Las predicciones negativas se acotan con `max(0.0, prediction)`.
- **CORS:** Configurado en `backend/main.py` mediante `_get_cors_origins()`, permitiendo `http://localhost:4200` y `https://samuelmarquezruiz.github.io` por defecto o los orígenes definidos en `CORS_ORIGINS`. No existe autenticación, control de roles ni limitación de tasa (*rate limiting*).
- **Concurrencia:** En `backend/main.py`, `get_artifacts()` usa inicialización perezosa sobre variables globales sin cerrojo (`threading.Lock`); una ráfaga simultánea en el arranque podría cargar el modelo más de una vez antes de asignarse `_model`.

---

## 2. Entorno de Desarrollo, Despliegue y Operación

### Requisitos Previos

- **Python:** `3.13.x` (verificado `3.13.3`) con `pip` y `venv`.
- **Node.js y npm:** Node `v26.0.0` / npm `11.12.1` (Angular CLI `^19.2.18` instalado como dependencia local del proyecto).

### Variables de Entorno

| Variable | Alcance | Descripción | Valor por defecto | Obligatoria |
| --- | --- | --- | --- | --- |
| `CORS_ORIGINS` | Backend (`backend/main.py`) | Lista de orígenes CORS permitidos separados por comas. | `http://localhost:4200,https://samuelmarquezruiz.github.io` | No |
| `PORT` | Docker (`backend/Dockerfile`) | Puerto de escucha de `uvicorn` en el contenedor. | `8000` | No |
| `API_BASE_URL` | GitHub Actions (`deploy-pages.yml`) | URL pública del backend FastAPI inyectada en `environment.prod.ts` antes de `build:gh-pages`. | `http://localhost:8000` (en `environment.prod.ts`) | Recomendada en producción |

### Guía Paso a Paso en Local

1. **Instalar dependencias del backend:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r backend/requirements.txt
   ```
2. **Instalar dependencias del frontend:**
   ```bash
   cd frontend
   npm install
   cd ..
   ```
3. **(Opcional) Actualizar datos y reentrenar el modelo:**
   ```bash
   .venv/bin/python merge_csvs.py
   .venv/bin/python backend/train.py
   ```
4. **Arrancar la API FastAPI (terminal 1, desde la raíz del repositorio):**
   ```bash
   .venv/bin/uvicorn backend.main:app --reload --port 8000
   ```
5. **Arrancar el frontend Angular (terminal 2):**
   ```bash
   cd frontend
   npm start
   ```
   Acceder a `http://localhost:4200`.

### Tests, Verificación y Despliegue

- **Tests automatizados:** No existen tests unitarios ni de integración en `backend/` (no hay `pytest`), y `frontend/` tiene `skipTests: true` en `frontend/angular.json` sin archivos `*.spec.ts`.
- **Compilación de producción del frontend (genérica y GitHub Pages):**
  ```bash
  cd frontend
  npm run build
  npm run build:gh-pages
  ```
  El script `build:gh-pages` compila con `--base-href /trip-cost-predictor/` en `frontend/dist/frontend/browser`.

#### Despliegue en Producción (Backend Docker + GitHub Pages)

1. **Desplegar el backend FastAPI (Render, Railway u otro host Docker):**
   - El repositorio incluye `backend/Dockerfile`, `.dockerignore` y `render.yaml` (con `healthCheckPath: /health` y `CORS_ORIGINS` preconfigurado para `https://samuelmarquezruiz.github.io`).
   - En Render: **New + → Blueprint** apuntando al repositorio (detecta `render.yaml`) y esperar la URL pública (ej. `https://trip-cost-predictor-api.onrender.com`).
   - Alternativamente en cualquier plataforma Docker:
     ```bash
     docker build -f backend/Dockerfile -t trip-cost-predictor-api .
     docker run -p 8000:8000 -e CORS_ORIGINS="https://samuelmarquezruiz.github.io" trip-cost-predictor-api
     ```
2. **Activar GitHub Pages en el repositorio:**
   - Ir a **Settings → Pages → Build and deployment → Source** y seleccionar **GitHub Actions**.
   - Ir a **Settings → Secrets and variables → Actions → Variables → New repository variable**, crear `API_BASE_URL` con la URL pública del backend (sin barra final, ej. `https://trip-cost-predictor-api.onrender.com`).
   - Ejecutar manualmente el workflow **Deploy Angular Frontend to GitHub Pages** (`workflow_dispatch`) o hacer `push` a `main` tocando `frontend/**`. La web quedará publicada en `https://samuelmarquezruiz.github.io/trip-cost-predictor/`.

---

## 3. Deuda Técnica y Puntos de Mejora

| Área | Hallazgo concreto en el código | Impacto / Riesgo | Recomendación |
| --- | --- | --- | --- |
| **Cobertura de tests** | Ausencia de suite `pytest` en `backend/` y `skipTests: true` en `frontend/angular.json` sin ficheros `.spec.ts`. | Cambios en `features.py`, `train.py` o `main.py` solo se validan mediante ejecución manual. | Añadir tests unitarios para `add_domain_features`, `merge_csvs.py` y pruebas `TestClient` sobre `/schema` y `/predict`. |
| **Lógica de imputación duplicada** | Las imputaciones del cuestionario (`VIAJA_* -> 0`, `PAQUETE -> 6`, `NIVELEST -> 1`, `RELAECON -> 4`) están replicadas en `backend/preprocessing.py` (`_prepare_base`) y `backend/features.py` (`add_domain_features`). | Riesgo de divergencia si se añaden nuevas reglas de imputación. | Centralizar la función de limpieza base en un único helper compartido. |
| **Concurrencia en carga inicial** | `get_artifacts()` en `backend/main.py` inicializa `_model` y `_schema` sin `threading.Lock`. | En arranque bajo carga simultánea puede cargar el modelo más de una vez. | Proteger la inicialización con `threading.Lock` o usar `lifespan` de FastAPI. |
| **Validación de dominio en API** | `TripPredictionRequest` acepta cualquier entero o flotante (incluidos negativos en `NPERNOC_CORR` o `EDAD`). | Entradas absurdas (ej. `-5` noches) producen estimaciones inconsistentes sin error `422`. | Añadir restricciones `Field(ge=..., le=...)` en Pydantic alineadas con los límites de `schema.json`. |
| **Notebook desincronizado** | `Proyecto_machine_learning_SMR.ipynb` conserva el análisis exploratorio con el flujo antiguo (`RandomForest` + `get_dummies` sobre 2025-11/12). | Puede inducir a confusión respecto al pipeline actual en producción (`VotingRegressor` sobre 2023–2026). | Añadir una nota de cabecera en el notebook o documentar que `backend/train.py` es la fuente de verdad productiva. |
