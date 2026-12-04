# Arquitectura del Sistema y Visión General

## 1. Visión General y Propósito

**trip-cost-predictor** es una aplicación full-stack orientada a estimar el gasto total (`GASTOFI_TOTAL`, en euros) de un viaje con pernoctación realizado por residentes en España a partir de los microdatos de la **Encuesta de Turismo de Residentes (ETR / Familitur)** del Instituto Nacional de Estadística (INE).

### Problema que resuelve y alcance funcional

Los microdatos mensuales del INE se distribuyen en ficheros CSV independientes separados por punto y coma, con formato decimal europeo (`,`) y repeticiones de viajes recurrentes. El sistema cubre el ciclo completo de datos a inferencia:

1. **Ingesta incremental e idempotente:** Unifica ficheros CSV heterogéneos de `raw_data/` en un único maestro (`combined_data.csv`) evitando duplicados mediante un manifiesto SHA-256 (`.merge_manifest.json`).
2. **Entrenamiento y selección automática de modelo:** Filtra viajes únicos (`ORDEN_REP == 1`) y estancias de hasta 60 noches (`NPERNOC_CORR <= 60`), genera variables derivadas de dominio, evalúa el ensamblado `VotingRegressor` frente al modelo previo y exporta el artefacto (`backend/trip_model.joblib`) y el esquema de formulario (`backend/schema.json`).
3. **API REST de inferencia:** Expone el esquema dinámico (`GET /schema`) y un endpoint tolerante a campos omitidos o `null` (`POST /predict`) que completa los valores ausentes con los valores por defecto del conjunto de datos y fija el año de referencia (`reference_year: 2026`).
4. **Estimador web interactivo:** Una SPA en Angular renderiza el formulario por secciones colapsables a partir de `GET /schema`, ofrece perfiles rápidos de ejemplo (*presets*), controles segmentados para booleanos, selectores numéricos con botones `−`/`+` y la opción `"I don't know / Not decided"` (`null`) por defecto en todos los campos, mostrando el coste total estimado junto con el desglose por noche y por viajero.

### Stack Tecnológico

| Capa | Tecnología / Paquete | Versión exacta detectada | Origen |
| --- | --- | --- | --- |
| **Runtime Backend** | Python | `3.13.3` | `.venv` |
| **API Web** | `fastapi` | `0.165.0` | [backend/requirements.txt](../backend/requirements.txt) |
| **Servidor ASGI** | `uvicorn` | `0.54.0` | [backend/requirements.txt](../backend/requirements.txt) |
| **Machine Learning** | `scikit-learn` | `1.9.1` | [backend/requirements.txt](../backend/requirements.txt) |
| **Procesamiento tabular** | `pandas` | `3.1.1` | [backend/requirements.txt](../backend/requirements.txt) |
| **Cálculo numérico** | `numpy` | `2.5.5` | [backend/requirements.txt](../backend/requirements.txt) |
| **Serialización de modelos** | `joblib` | `1.6.0` | [backend/requirements.txt](../backend/requirements.txt) |
| **Runtime Frontend** | Node.js / npm | `v26.0.0` / `11.12.1` | Entorno local |
| **Framework SPA** | `@angular/core` (y módulos Angular) | `^19.2.0` | [frontend/package.json](../frontend/package.json) |
| **Reactividad** | `rxjs` | `~7.8.0` | [frontend/package.json](../frontend/package.json) |
| **Detección de cambios** | `zone.js` | `~0.15.0` | [frontend/package.json](../frontend/package.json) |
| **Lenguaje / Compilador** | `typescript` | `~5.7.2` | [frontend/package.json](../frontend/package.json) |
| **Tooling Angular** | `@angular/cli` / `@angular-devkit/build-angular` | `^19.2.18` | [frontend/package.json](../frontend/package.json) |

---

## 2. Arquitectura del Sistema

### Patrón Arquitectónico

El proyecto combina dos patrones desacoplados sobre almacenamiento en sistema de archivos:

- **Pipeline Batch ETL + ML offline:** Compuesto por `merge_csvs.py` y `backend/train.py`. Opera sobre disco local transformando CSVs mensuales en un dataset maestro (`combined_data.csv`), un modelo serializado (`backend/trip_model.joblib`) y un contrato de UI (`backend/schema.json`).
- **Cliente–Servidor REST stateless en tiempo de ejecución:** El backend (`backend/main.py`) carga en memoria los artefactos preentrenados y sirve JSON vía HTTP con CORS habilitado para `http://localhost:4200`. El frontend (`frontend/`) es una aplicación Angular *standalone* sin enrutamiento ni estado persistente que construye la interfaz dinámicamente a partir del esquema devuelto por la API.

### Diagrama de Arquitectura de Alto Nivel

```mermaid
flowchart LR
    subgraph Offline["Pipeline Batch (CLI y ML)"]
        RAW["raw_data/*.csv (42 ficheros INE)"] --> MERGE["merge_csvs.py"]
        MANIFEST[".merge_manifest.json"] <--> MERGE
        MERGE --> MASTER["combined_data.csv (199.662 filas)"]
        MASTER --> TRAIN["backend/train.py"]
        FEAT["backend/features.py + preprocessing.py"] --> TRAIN
        TRAIN --> MODEL["backend/trip_model.joblib (VotingRegressor)"]
        TRAIN --> SCHEMA["backend/schema.json (31 campos)"]
    end

    subgraph Runtime["Ejecución Online (Cliente - Servidor)"]
        MODEL --> API["FastAPI backend/main.py (:8000)"]
        SCHEMA --> API
        FEAT --> API
        SPA["Angular AppComponent (:4200)"] -- "GET /schema" --> API
        SPA -- "POST /predict (JSON parcial o completo)" --> API
    end
```

### Arquitectura Interna del Pipeline ML (`backend/trip_model.joblib`)

El artefacto exportado tras la última ejecución de `backend/train.py` encapsula todo el preprocesamiento y la inferencia en un único `sklearn.pipeline.Pipeline` de tres etapas:

```mermaid
flowchart LR
    IN["DataFrame (31 campos + ANYO)"] --> FT["FunctionTransformer (add_domain_features)"]
    FT --> CT["ColumnTransformer"]
    CT --> OE["OrdinalEncoder (19 categóricas, unknown=-1)"]
    CT --> PASS["Passthrough (numéricas, binarias, ANYO y 9 derivadas)"]
    OE --> VR["VotingRegressor (weights: 0.4, 0.4, 0.2)"]
    PASS --> VR
    VR --> P1["poisson: HistGB (loss=poisson, seed=42)"]
    VR --> P2["log1p: TransformedTargetRegressor + HistGB (squared_error, seed=43)"]
    VR --> P3["l1: HistGB (loss=absolute_error, seed=44)"]
    P1 --> OUT["Gasto estimado (EUR)"]
    P2 --> OUT
    P3 --> OUT
```

### Estructura de Directorios Comentada

```text
trip-cost-predictor/
├── .github/
│   └── workflows/
│       └── deploy-pages.yml             # Workflow de build e inyección de API_BASE_URL hacia GitHub Pages
├── .gitignore                           # Exclusiones de .venv, __pycache__, raw_data/, combined_data.csv y manifiesto
├── .dockerignore                        # Contexto reducido para construir la imagen Docker del backend
├── render.yaml                          # Manifiesto de despliegue Docker en Render (/health + CORS_ORIGINS)
├── merge_csvs.py                        # CLI incremental e idempotente para fusionar raw_data/*.csv
├── raw_data/                            # 42 CSV mensuales originales del INE (2023-01 a 2026-06)
├── combined_data.csv                    # Dataset maestro consolidado (57 MB, 199.662 filas, 117 columnas)
├── .merge_manifest.json                 # Registro SHA-256 y conteo de filas por fichero fusionado
├── Proyecto_machine_learning_SMR.ipynb  # Notebook original de análisis exploratorio y modelado
├── README.md                            # Punto de entrada de documentación e inicio rápido
├── docs/                                # Documentación técnica modular
│   ├── architecture.md                  # Visión general, stack, arquitectura y estructura
│   ├── data-model.md                    # Persistencia en disco, esquema y catálogo de variables
│   ├── api-and-cli.md                   # Especificación de endpoints REST y herramientas CLI
│   └── flows-and-operations.md          # Flujos críticos, operación, despliegue y deuda técnica
├── backend/
│   ├── Dockerfile                       # Imagen Python 3.13-slim con uvicorn para producción
│   ├── features.py                      # Ingeniería de 9 variables de dominio (add_domain_features)
│   ├── preprocessing.py                 # Constantes de esquema y transformadores base/one-hot
│   ├── train.py                         # Comparación de modelos, selección por MAE y exportación
│   ├── main.py                          # Servidor FastAPI (/health, /schema, /predict)
│   ├── trip_model.joblib                # Pipeline entrenado ganador (~13 MB)
│   ├── schema.json                      # Metadatos del formulario, rangos, opciones y defaults
│   └── requirements.txt                 # Dependencias Python fijadas con versión exacta
└── frontend/
    ├── angular.json                     # Configuración de build/serve Angular 19
    ├── package.json                     # Scripts npm y dependencias Angular/TypeScript
    └── src/
        ├── index.html                   # Documento HTML raíz ("Trip Cost Estimator · INE ETR")
        ├── main.ts                      # Arranque standalone con bootstrapApplication
        ├── styles.css                   # Sistema de diseño global (variables CSS, botones, tarjetas y layout)
        ├── environments/
        │   ├── environment.ts           # Configuración local (apiBase: http://localhost:8000)
        │   └── environment.prod.ts      # Configuración producción (sobrescrita en CI con API_BASE_URL)
        └── app/
            ├── app.config.ts            # Registro de provideZoneChangeDetection y provideHttpClient
            ├── app.component.ts         # Estado del formulario, presets, secciones colapsables, métricas y HTTP
            ├── app.component.html       # Cabecera con estado, presets, acordeón de secciones y panel lateral sticky
            └── app.component.css        # Estilos base del host del componente raíz
```
