"""Importable domain feature engineering for training and FastAPI inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import ALL_CATEGORICAL_COLUMNS, RAW_FEATURE_COLUMNS, VIAJA_COLUMNS


def add_domain_features(X_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw trip inputs and append domain-engineered travel cost features."""
    cols = list(RAW_FEATURE_COLUMNS)
    if "ANYO" in X_df.columns:
        cols.append("ANYO")

    out = X_df[cols].copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out[VIAJA_COLUMNS] = out[VIAJA_COLUMNS].fillna(0)
    out["PAQUETE"] = out["PAQUETE"].fillna(6)
    out["NIVELEST"] = out["NIVELEST"].fillna(1)
    out["RELAECON"] = out["RELAECON"].fillna(4)

    out["PERSON_NIGHTS"] = out["NPERNOC_CORR"] * out["MIEMV"]
    out["ADULT_EQUIV_NIGHTS"] = out["NPERNOC_CORR"] * (
        out["MIEMV_15MAS"] + 0.5 * out["MIEMV_15MENOS"]
    )
    out["IS_PAID_ACCOM"] = out["ALOJAPRIN"].isin([1, 2, 3, 4, 5, 6, 7, 8, 9]).astype(float)
    out["PAID_ACCOM_NIGHTS"] = out["NPERNOC_CORR"] * out["IS_PAID_ACCOM"]
    out["PAID_ACCOM_PERSON_NIGHTS"] = out["PERSON_NIGHTS"] * out["IS_PAID_ACCOM"]
    out["IS_INTER_CCAA"] = (out["CCAA_RESIDENCIA"] != out["CCAADEST"]).astype(float)
    out["COMPANION_TYPES"] = (
        out["VIAJA_PAREJA"]
        + out["VIAJA_HIJOS"]
        + out["VIAJA_OTROSFAMILIARES"]
        + out["VIAJA_AMIGOS"]
        + out["VIAJA_COMPTRABAJO"]
    )
    out["HH_TRAVEL_SHARE"] = out["MIEMV"] / np.maximum(out["MH"], 1)
    out["CHILD_SHARE"] = out["MIEMV_15MENOS"] / np.maximum(out["MIEMV"], 1)

    for col in ALL_CATEGORICAL_COLUMNS:
        out[col] = out[col].round().astype(int)

    return out
