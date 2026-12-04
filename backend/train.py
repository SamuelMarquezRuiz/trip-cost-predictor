#!/usr/bin/env python3
"""Train and compare trip-cost prediction pipelines from combined_data.csv and export the winner."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from features import add_domain_features  # noqa: E402
from preprocessing import (  # noqa: E402
    ALL_CATEGORICAL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TripBaseTransformer,
)

DATA_PATH = ROOT_DIR / "combined_data.csv"
MODEL_PATH = BACKEND_DIR / "trip_model.joblib"
SCHEMA_PATH = BACKEND_DIR / "schema.json"

CCAA_LABELS = {
    0: "Abroad (Outside Spain)",
    1: "Andalucía",
    2: "Aragón",
    3: "Asturias",
    4: "Illes Balears",
    5: "Canarias",
    6: "Cantabria",
    7: "Castilla y León",
    8: "Castilla-La Mancha",
    9: "Cataluña",
    10: "Comunitat Valenciana",
    11: "Extremadura",
    12: "Galicia",
    13: "Comunidad de Madrid",
    14: "Región de Murcia",
    15: "Navarra",
    16: "País Vasco",
    17: "La Rioja",
    18: "Ceuta",
    19: "Melilla",
}

FIELD_METADATA: dict[str, dict[str, object]] = {
    "MES": {
        "label": "Travel month",
        "section": "Destination & Dates",
        "type": "categorical",
        "labels": {
            1: "January", 2: "February", 3: "March", 4: "April",
            5: "May", 6: "June", 7: "July", 8: "August",
            9: "September", 10: "October", 11: "November", 12: "December",
        },
    },
    "DESTESP": {
        "label": "Is the destination in Spain or abroad?",
        "section": "Destination & Dates",
        "type": "categorical",
        "labels": {1: "Spain (Domestic)", 6: "Abroad (International)"},
    },
    "PAISDEST": {
        "label": "Destination region / country",
        "section": "Destination & Dates",
        "type": "categorical",
        "labels": {
            108: "Spain",
            1: "Rest of Europe",
            2: "Africa",
            3: "America",
            4: "Rest of the world",
        },
    },
    "CCAADEST": {
        "label": "Destination Autonomous Community",
        "section": "Destination & Dates",
        "type": "categorical",
        "labels": CCAA_LABELS,
    },
    "MOTIV": {
        "label": "Main purpose of the trip",
        "section": "Trip Details & Logistics",
        "type": "categorical",
        "labels": {
            1: "Leisure / cultural / city tourism",
            2: "Beach / sun & sea holidays",
            3: "Nature / rural / mountain tourism",
            4: "Sports / adventure / active tourism",
            5: "Gastronomy / wellness / relaxation",
            6: "Other leisure & holidays",
            7: "Other personal holidays",
            8: "Visiting family or friends",
            9: "Shopping",
            10: "Education / studies",
            11: "Health / medical",
            12: "Religious / pilgrimage",
            13: "Second home stay",
            14: "Other personal reasons",
            15: "Events / celebrations",
            16: "Business / professional travel",
            17: "Commuting to workplace / studies",
            18: "Other professional reasons",
        },
    },
    "TIPOVIAJ": {
        "label": "Type of trip",
        "section": "Trip Details & Logistics",
        "type": "categorical",
        "labels": {
            1: "Long weekend (Puente)",
            2: "Weekend getaway",
            3: "Work / business trip",
            4: "Work-related short stay",
            5: "Study / training trip",
            6: "Other work / study trip",
            7: "Summer holidays",
            8: "Christmas holidays",
            9: "Easter holidays",
            10: "Other trip type",
        },
    },
    "NPERNOC_CORR": {
        "label": "Number of overnight stays (nights)",
        "section": "Trip Details & Logistics",
        "type": "number",
    },
    "ALOJAPRIN": {
        "label": "Main accommodation type",
        "section": "Trip Details & Logistics",
        "type": "categorical",
        "labels": {
            1: "Hotel or aparthotel",
            2: "Guesthouse or hostel",
            3: "Rented dwelling",
            4: "Rented room",
            5: "Rural tourism accommodation",
            6: "Youth hostel / shelter",
            7: "Campsite",
            8: "Cruise",
            9: "Other market accommodation",
            10: "Own dwelling",
            11: "Home of family or friends",
            12: "Timeshare",
            13: "Exchanged dwelling",
            14: "Other non-market accommodation",
        },
    },
    "TRANSPRIN": {
        "label": "Main mode of transport",
        "section": "Trip Details & Logistics",
        "type": "categorical",
        "labels": {
            1: "Airplane",
            2: "Cruise ship",
            3: "Ferry",
            4: "Other maritime",
            5: "Private or borrowed car",
            6: "Rental car",
            7: "Taxi / VTC",
            8: "Shared car",
            9: "Bus / coach",
            10: "Train",
            11: "Non-motorized (bike / walking)",
            12: "Other transport",
        },
    },
    "PAQUETE": {
        "label": "Booked as a package tour?",
        "section": "Trip Details & Logistics",
        "type": "categorical",
        "labels": {1: "Yes", 6: "No", 8: "Don't know"},
    },
    "BLOQUE_ETAPAS": {
        "label": "Multi-stage trip (multiple stops)?",
        "section": "Trip Details & Logistics",
        "type": "categorical",
        "labels": {1: "Yes", 6: "No"},
    },
    "VIAJA_SOLO": {
        "label": "Traveling alone?",
        "section": "Travel Party",
        "type": "boolean",
        "labels": {0: "No", 1: "Yes"},
    },
    "VIAJA_PAREJA": {
        "label": "Traveling with partner?",
        "section": "Travel Party",
        "type": "boolean",
        "labels": {0: "No", 1: "Yes"},
    },
    "VIAJA_HIJOS": {
        "label": "Traveling with children?",
        "section": "Travel Party",
        "type": "boolean",
        "labels": {0: "No", 1: "Yes"},
    },
    "VIAJA_OTROSFAMILIARES": {
        "label": "Traveling with other relatives?",
        "section": "Travel Party",
        "type": "boolean",
        "labels": {0: "No", 1: "Yes"},
    },
    "VIAJA_AMIGOS": {
        "label": "Traveling with friends?",
        "section": "Travel Party",
        "type": "boolean",
        "labels": {0: "No", 1: "Yes"},
    },
    "VIAJA_COMPTRABAJO": {
        "label": "Traveling with coworkers?",
        "section": "Travel Party",
        "type": "boolean",
        "labels": {0: "No", 1: "Yes"},
    },
    "MIEMV": {
        "label": "Total household members on the trip",
        "section": "Travel Party",
        "type": "number",
    },
    "MIEMV_15MAS": {
        "label": "Household travelers aged 15 or older",
        "section": "Travel Party",
        "type": "number",
    },
    "MIEMV_15MENOS": {
        "label": "Household travelers under 15",
        "section": "Travel Party",
        "type": "number",
    },
    "SEXO": {
        "label": "Traveler sex",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {1: "Male", 2: "Female"},
    },
    "EDAD": {
        "label": "Traveler age (years)",
        "section": "Traveler & Household Profile",
        "type": "number",
    },
    "CCAA_RESIDENCIA": {
        "label": "Autonomous Community of residence",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": CCAA_LABELS,
    },
    "TAMAMU": {
        "label": "Municipality population size",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {
            1: "Over 100,000 inhabitants (or provincial capital)",
            2: "50,001 to 100,000 inhabitants",
            3: "20,001 to 50,000 inhabitants",
            4: "10,001 to 20,000 inhabitants",
            5: "10,000 inhabitants or fewer",
        },
    },
    "URBA": {
        "label": "Degree of urbanization",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {
            1: "Densely populated area",
            2: "Intermediate density area",
            3: "Sparsely populated area",
        },
    },
    "NIVELEST": {
        "label": "Education level",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {
            1: "Primary education or lower",
            2: "Lower secondary education",
            3: "Upper secondary / vocational",
            4: "Higher education (university)",
        },
    },
    "RELAECON": {
        "label": "Employment status",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {
            1: "Employed",
            2: "Unemployed",
            3: "Retired / pensioner",
            4: "Other inactive (student, homemaker, etc.)",
        },
    },
    "TIPHOGAR": {
        "label": "Household type",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {
            1: "Single-person household",
            2: "Couple without children",
            3: "Couple with children",
            4: "Single-parent household",
            5: "Other household type",
        },
    },
    "MH": {
        "label": "Total household members",
        "section": "Traveler & Household Profile",
        "type": "number",
    },
    "VIVSEC": {
        "label": "Has access to a second home?",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {1: "Yes", 6: "No"},
    },
    "INGR_HOG": {
        "label": "Monthly net household income bracket",
        "section": "Traveler & Household Profile",
        "type": "categorical",
        "labels": {
            1: "Under €1,000",
            2: "€1,000 – €1,499",
            3: "€1,500 – €2,499",
            4: "€2,500 – €3,499",
            5: "€3,500 – €4,999",
            6: "€5,000 or more",
            9: "Prefer not to answer",
        },
    },
}


def load_unique_trips(csv_path: Path) -> pd.DataFrame:
    """Load combined_data.csv keeping unique trips (ORDEN_REP == 1) and NPERNOC_CORR <= 60."""
    df = pd.read_csv(csv_path, sep=",", decimal=",", encoding="utf-8", low_memory=False)
    nights = pd.to_numeric(df["NPERNOC_CORR"], errors="coerce")
    unique_trips = df[(df["ORDEN_REP"] == 1) & (nights <= 60)].copy()
    cols = list(RAW_FEATURE_COLUMNS)
    if "ANYO" in unique_trips.columns:
        cols.append("ANYO")
    cols.append(TARGET_COLUMN)
    return unique_trips[cols].copy()


def build_schema(
    df_unique: pd.DataFrame,
    defaults: dict[str, float | int],
    reference_year: int | None = None,
) -> dict[str, object]:
    """Build schema.json metadata directly from combined_data.csv and fitted defaults."""
    fields: list[dict[str, object]] = []
    for col in RAW_FEATURE_COLUMNS:
        meta = FIELD_METADATA[col]
        field_type = str(meta["type"])
        entry: dict[str, object] = {
            "name": col,
            "label": meta["label"],
            "section": meta["section"],
            "type": field_type,
            "default": defaults[col],
        }

        series = pd.to_numeric(df_unique[col], errors="coerce").dropna()
        if field_type == "number":
            entry["min"] = int(series.min())
            entry["max"] = int(series.max())
        else:
            label_map: dict[int, str] = meta.get("labels", {})  # type: ignore[assignment]
            unique_vals = sorted({int(v) for v in series.unique()})
            entry["options"] = [
                {"value": val, "label": label_map.get(val, f"Code {val}")}
                for val in unique_vals
            ]
        fields.append(entry)

    sections = list(dict.fromkeys(str(FIELD_METADATA[c]["section"]) for c in RAW_FEATURE_COLUMNS))
    schema: dict[str, object] = {
        "target": TARGET_COLUMN,
        "currency": "EUR",
        "sections": sections,
        "fields": fields,
    }
    if reference_year is not None:
        schema["reference_year"] = int(reference_year)
    return schema


def make_ordinal_encoder() -> ColumnTransformer:
    """Encode the 19 categorical columns ordinally with -1 for unseen or missing values."""
    return ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                ALL_CATEGORICAL_COLUMNS,
            )
        ],
        remainder="passthrough",
    )


def build_candidates() -> dict[str, Pipeline]:
    """Create the current baseline pipeline and the new VotingRegressor ensemble pipeline."""
    cat_indices = list(range(len(ALL_CATEGORICAL_COLUMNS)))
    current_hgb = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42,
        categorical_features=cat_indices,
    )

    ensemble_params = dict(
        max_iter=600,
        learning_rate=0.04,
        max_leaf_nodes=45,
        min_samples_leaf=25,
        l2_regularization=2.0,
        early_stopping=True,
        categorical_features=cat_indices,
    )

    return {
        "Current (HistGB + log1p)": Pipeline([
            ("features", TripBaseTransformer()),
            ("encoder", make_ordinal_encoder()),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=current_hgb,
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]),
        "VotingEnsemble (Poisson + log1p + L1)": Pipeline([
            ("features", FunctionTransformer(add_domain_features)),
            ("encoder", make_ordinal_encoder()),
            (
                "regressor",
                VotingRegressor(
                    estimators=[
                        (
                            "poisson",
                            HistGradientBoostingRegressor(
                                loss="poisson", random_state=42, **ensemble_params
                            ),
                        ),
                        (
                            "log1p",
                            TransformedTargetRegressor(
                                regressor=HistGradientBoostingRegressor(
                                    loss="squared_error", random_state=43, **ensemble_params
                                ),
                                func=np.log1p,
                                inverse_func=np.expm1,
                            ),
                        ),
                        (
                            "l1",
                            HistGradientBoostingRegressor(
                                loss="absolute_error", random_state=44, **ensemble_params
                            ),
                        ),
                    ],
                    weights=[0.4, 0.4, 0.2],
                ),
            ),
        ]),
    }


def serialized_size_mb(pipeline: Pipeline) -> float:
    """Measure serialized joblib artifact size in megabytes."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.getbuffer().nbytes / (1024 * 1024)


def train_and_export(csv_path: Path = DATA_PATH) -> None:
    """Compare the VotingRegressor ensemble against the current model and export if MAE improves."""
    print(f"Loading dataset from {csv_path}...")
    df_unique = load_unique_trips(csv_path)
    print(f"Unique trips (ORDEN_REP == 1, NPERNOC_CORR <= 60): {len(df_unique)}")

    has_anyo = "ANYO" in df_unique.columns
    reference_year = (
        int(pd.to_numeric(df_unique["ANYO"], errors="coerce").dropna().max())
        if has_anyo
        else None
    )

    df_shuffled = df_unique.sample(frac=1, random_state=42)
    feature_cols = list(RAW_FEATURE_COLUMNS) + (["ANYO"] if has_anyo else [])
    X = df_shuffled[feature_cols]
    y = pd.to_numeric(df_shuffled[TARGET_COLUMN], errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = build_candidates()
    results: list[dict[str, object]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        print(f"Training {name}...")
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_secs = time.perf_counter() - t0

        y_pred = pipeline.predict(X_test)
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        bias = float(np.mean(y_pred - y_test))
        size_mb = serialized_size_mb(pipeline)

        fitted_pipelines[name] = pipeline
        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Bias": bias,
            "Train (s)": train_secs,
            "Size (MB)": size_mb,
        })

    comparison = pd.DataFrame(results).sort_values("MAE", ascending=True).reset_index(drop=True)
    formatted = comparison.copy()
    formatted["MAE"] = formatted["MAE"].map(lambda v: f"{v:.2f}")
    formatted["RMSE"] = formatted["RMSE"].map(lambda v: f"{v:.2f}")
    formatted["R2"] = formatted["R2"].map(lambda v: f"{v:.4f}")
    formatted["Bias"] = formatted["Bias"].map(lambda v: f"{v:+.2f}")
    formatted["Train (s)"] = formatted["Train (s)"].map(lambda v: f"{v:.2f}")
    formatted["Size (MB)"] = formatted["Size (MB)"].map(lambda v: f"{v:.2f}")

    print("\n=== Test Set Comparison (sorted by MAE) ===")
    print(formatted.to_string(index=False))

    metrics_by_name = {row["Model"]: row for row in results}
    current_mae = float(metrics_by_name["Current (HistGB + log1p)"]["MAE"])
    ensemble_mae = float(metrics_by_name["VotingEnsemble (Poisson + log1p + L1)"]["MAE"])

    if ensemble_mae < current_mae:
        winner_name = "VotingEnsemble (Poisson + log1p + L1)"
        print(f"\nNew ensemble improved test MAE ({ensemble_mae:.2f} < {current_mae:.2f}); exporting.")
    else:
        print(
            f"\nNew ensemble did not improve test MAE ({ensemble_mae:.2f} >= {current_mae:.2f}); "
            "keeping existing artifact."
        )
        return

    winner_pipeline = fitted_pipelines[winner_name]
    winner_pipeline.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_pipeline, MODEL_PATH)
    print(f"Saved model pipeline to {MODEL_PATH}")

    defaults = TripBaseTransformer().fit(df_unique[RAW_FEATURE_COLUMNS]).fallback_defaults_
    schema = build_schema(df_unique, defaults, reference_year=reference_year)
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved schema to {SCHEMA_PATH}")


if __name__ == "__main__":
    train_and_export()
