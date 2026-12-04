# Modelo de Datos y Persistencia

El sistema no utiliza un motor de base de datos relacional ni NoSQL; toda la persistencia se apoya en ficheros estructurados en disco (CSV, JSON y Joblib) y estado efímero en memoria.

## 1. Almacenes de Datos y Artefactos

| Artefacto | Ruta | Formato | Tamaño / Volumen | Rol en el sistema |
| --- | --- | --- | --- | --- |
| **Microdatos origen** | `raw_data/FU_A{YYYY}MM{MM}V.csv` | CSV (`;`, decimal `,`, `latin-1`/`utf-8`) | 42 ficheros (2023-01 a 2026-06) | Fuente primaria mensual de viajes ETR (INE). |
| **Manifiesto de ingesta** | `.merge_manifest.json` | JSON UTF-8 | ~5,6 KB (42 entradas) | Control de idempotencia por nombre de archivo y SHA-256. |
| **Dataset maestro** | `combined_data.csv` | CSV (`,`, decimal `,`, UTF-8) | ~57 MB, 199.662 filas, 117 columnas | Fuente única para entrenamiento y cálculo de estadísticas. |
| **Esquema de formulario** | `backend/schema.json` | JSON UTF-8 | 936 líneas, 31 campos | Contrato dinámico entre backend y frontend + valores por defecto. |
| **Artefacto ML** | `backend/trip_model.joblib` | Binario `joblib` | ~13 MB | `Pipeline` completo entrenado sobre 150.054 viajes únicos. |

## 2. Diagrama Entidad-Relación de Artefactos y Entidades Lógicas

```mermaid
erDiagram
    RAW_CSV_FILE {
        string filename PK
        string encoding
        string delimiter
        int row_count
    }

    MERGE_MANIFEST_ENTRY {
        string filename PK
        string sha256
        int rows
    }

    COMBINED_TRIP_RECORD {
        int ANYO
        int MES
        string IDSEC
        string ORDEN_VIAJE
        int ORDEN_REP
        int NPERNOC_CORR
        float GASTOFI_TOTAL
    }

    SCHEMA_FIELD {
        string name PK
        string label
        string section
        string type
        float default_value
        int min_value
        int max_value
    }

    SCHEMA_OPTION {
        string field_name FK
        int value
        string label
    }

    MODEL_ARTIFACT {
        string pipeline_steps
        int reference_year
        float test_mae_eur
        float test_rmse_eur
        float test_r2
    }

    RAW_CSV_FILE ||--o| MERGE_MANIFEST_ENTRY : "registrado en"
    RAW_CSV_FILE ||--o{ COMBINED_TRIP_RECORD : "aporta filas a"
    COMBINED_TRIP_RECORD }o--|| MODEL_ARTIFACT : "entrena"
    COMBINED_TRIP_RECORD }o--o{ SCHEMA_FIELD : "define rangos y defaults"
    SCHEMA_FIELD ||--o{ SCHEMA_OPTION : "contiene"
```

## 3. Contrato de Variables de Entrada, Ingeniería de Dominio y Target

De las 117 columnas originales en `combined_data.csv`, el modelo excluye desgloses de gasto (`GASTOFI_*`, `GASTO_*`, `IGASTOFI_*`), factores de elevación (`FACTORVI_*`, `FACTORGAS_TOT`, `CORR15_VT`), identificadores (`IDSEC`, `ORDEN_VIAJE`), valoraciones post-viaje (`GRADO_SATISF`, `FIDELIDAD_DEST`) y `NPERNOC` (sustituida por `NPERNOC_CORR`), evitando fuga de datos (*data leakage*).

### Variables del Formulario (`RAW_FEATURE_COLUMNS`, 31 campos)

#### Sección 1: `Destination & Dates`
| Columna | Tipo en esquema | Valores / Rango | Default (`schema.json`) | Descripción |
| --- | --- | --- | --- | --- |
| `MES` | `categorical` | `1`–`12` (12 opciones) | `8` | Mes de realización del viaje. |
| `DESTESP` | `categorical` | `1` (España), `6` (Extranjero) | `1` | Ámbito nacional o internacional. |
| `PAISDEST` | `categorical` | `108` (España), `1`–`4` (5 opciones) | `108` | Región/país de destino agregado. |
| `CCAADEST` | `categorical` | `0` (Extranjero), `1`–`19` (20 opciones) | `1` | Comunidad autónoma de destino. |

#### Sección 2: `Trip Details & Logistics`
| Columna | Tipo en esquema | Valores / Rango | Default (`schema.json`) | Descripción |
| --- | --- | --- | --- | --- |
| `MOTIV` | `categorical` | `1`–`18` (18 opciones) | `8` | Motivo principal del viaje. |
| `TIPOVIAJ` | `categorical` | `1`–`10` (10 opciones) | `2` | Clasificación del tipo de viaje. |
| `NPERNOC_CORR` | `number` | `1`–`60` | `3.0` | Pernoctaciones corregidas (filtrado `<= 60` en entrenamiento). |
| `ALOJAPRIN` | `categorical` | `1`–`14` (14 opciones) | `11` | Alojamiento principal (`1`–`9` mercado, `10`–`14` no mercado). |
| `TRANSPRIN` | `categorical` | `1`–`12` (12 opciones) | `5` | Medio de transporte principal. |
| `PAQUETE` | `categorical` | `1` (Sí), `6` (No), `8` (NS) | `6` | Contratación de paquete turístico (nulos imputados a `6`). |
| `BLOQUE_ETAPAS` | `categorical` | `1` (Sí), `6` (No) | `6` | Indicador de viaje con múltiples etapas. |

#### Sección 3: `Travel Party`
| Columna | Tipo en esquema | Valores / Rango | Default (`schema.json`) | Descripción |
| --- | --- | --- | --- | --- |
| `VIAJA_SOLO` | `boolean` | `0` (No), `1` (Sí) | `0` | Viaja solo (nulos imputados a `0`). |
| `VIAJA_PAREJA` | `boolean` | `0` (No), `1` (Sí) | `1` | Viaja en pareja (nulos imputados a `0`). |
| `VIAJA_HIJOS` | `boolean` | `0` (No), `1` (Sí) | `0` | Viaja con hijos (nulos imputados a `0`). |
| `VIAJA_OTROSFAMILIARES` | `boolean` | `0` (No), `1` (Sí) | `0` | Viaja con otros familiares (nulos imputados a `0`). |
| `VIAJA_AMIGOS` | `boolean` | `0` (No), `1` (Sí) | `0` | Viaja con amigos (nulos imputados a `0`). |
| `VIAJA_COMPTRABAJO` | `boolean` | `0` (No), `1` (Sí) | `0` | Viaja con compañeros de trabajo (nulos imputados a `0`). |
| `MIEMV` | `number` | `1`–`12` | `2.0` | Total de miembros del hogar en el viaje. |
| `MIEMV_15MAS` | `number` | `1`–`9` | `2.0` | Viajeros del hogar de 15 o más años. |
| `MIEMV_15MENOS` | `number` | `0`–`9` | `0.0` | Viajeros del hogar menores de 15 años. |

#### Sección 4: `Traveler & Household Profile`
| Columna | Tipo en esquema | Valores / Rango | Default (`schema.json`) | Descripción |
| --- | --- | --- | --- | --- |
| `SEXO` | `categorical` | `1` (Hombre), `2` (Mujer) | `2` | Sexo del viajero. |
| `EDAD` | `number` | `15`–`85` | `50.0` | Edad del viajero en años. |
| `CCAA_RESIDENCIA` | `categorical` | `1`–`19` (19 opciones) | `13` | Comunidad autónoma de residencia. |
| `TAMAMU` | `categorical` | `1`–`5` (5 opciones) | `1` | Tamaño del municipio de residencia. |
| `URBA` | `categorical` | `1`–`3` (3 opciones) | `1` | Grado de urbanización. |
| `NIVELEST` | `categorical` | `1`–`4` (4 opciones) | `4` | Nivel de estudios (nulos imputados a `1`). |
| `RELAECON` | `categorical` | `1`–`4` (4 opciones) | `1` | Situación laboral (nulos imputados a `4`). |
| `TIPHOGAR` | `categorical` | `1`–`5` (5 opciones) | `4` | Tipo de hogar. |
| `MH` | `number` | `1`–`17` | `2.0` | Número total de miembros del hogar. |
| `VIVSEC` | `categorical` | `1` (Sí), `6` (No) | `6` | Disponibilidad de vivienda secundaria. |
| `INGR_HOG` | `categorical` | `1`–`6`, `9` (7 opciones) | `3` | Tramo de ingresos mensuales netos del hogar (`9`: no contesta). |

### Variable Temporal Interna y Variables Derivadas (`backend/features.py`)

Además de los 31 campos del formulario:
- **`ANYO`** (`int`): Se incluye en entrenamiento si existe en `combined_data.csv`. En inferencia, `backend/main.py` asigna automáticamente `schema["reference_year"]` (`2026` actualmente, con fallback `2025`) para evitar el sesgo de precios de años anteriores (2023–2024).
- **9 variables generadas por `add_domain_features(X_df)`**:

| Feature derivada | Fórmula exacta en `backend/features.py` |
| --- | --- |
| `PERSON_NIGHTS` | `NPERNOC_CORR * MIEMV` |
| `ADULT_EQUIV_NIGHTS` | `NPERNOC_CORR * (MIEMV_15MAS + 0.5 * MIEMV_15MENOS)` |
| `IS_PAID_ACCOM` | `ALOJAPRIN.isin([1, 2, 3, 4, 5, 6, 7, 8, 9]).astype(float)` |
| `PAID_ACCOM_NIGHTS` | `NPERNOC_CORR * IS_PAID_ACCOM` |
| `PAID_ACCOM_PERSON_NIGHTS` | `PERSON_NIGHTS * IS_PAID_ACCOM` |
| `IS_INTER_CCAA` | `(CCAA_RESIDENCIA != CCAADEST).astype(float)` |
| `COMPANION_TYPES` | `VIAJA_PAREJA + VIAJA_HIJOS + VIAJA_OTROSFAMILIARES + VIAJA_AMIGOS + VIAJA_COMPTRABAJO` |
| `HH_TRAVEL_SHARE` | `MIEMV / np.maximum(MH, 1)` |
| `CHILD_SHARE` | `MIEMV_15MENOS / np.maximum(MIEMV, 1)` |

- **Variable objetivo (`TARGET_COLUMN`):** `GASTOFI_TOTAL` (euros en escala original; rango observado en `ORDEN_REP == 1`: `9,81 €` a `120.697,88 €`, sin valores nulos).

## 4. Estrategia de Caché y Estado en Cliente/Servidor

- **Backend (`backend/main.py`):** Utiliza caché en memoria mediante variables globales de módulo (`_model` y `_schema`) cargadas perezosamente en la primera llamada a `get_artifacts()`. No existe invalidación ni recarga automática en caliente cuando se regeneran `trip_model.joblib` o `schema.json`; requiere reiniciar el proceso `uvicorn`.
- **Frontend (`frontend/src/app/app.component.ts`):** Mantiene estado en memoria dentro de `AppComponent` (`schema`, `sectionGroups`, `expandedSections`, `formValues`, `activePreset`, `prediction`, `inputSummary`). No usa `localStorage`, `sessionStorage` ni servicios de estado globales. Al inicializar (`ngOnInit`), descarga `GET /schema` (mostrando `reference_year` en cabecera si está presente), expande por defecto `Destination & Dates` y `Trip Details & Logistics`, e inicializa todos los campos de `formValues` a `null`. Además calcula en cliente métricas derivadas de visualización (`costPerNight`, `costPerTraveler`, `providedPercent`, `filledCount`).
