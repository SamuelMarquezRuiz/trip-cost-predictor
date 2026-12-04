"""Shared preprocessing and feature engineering for the trip cost model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURE_COLUMNS = [
    "MES",
    "DESTESP",
    "PAISDEST",
    "CCAADEST",
    "MOTIV",
    "TIPOVIAJ",
    "NPERNOC_CORR",
    "ALOJAPRIN",
    "TRANSPRIN",
    "PAQUETE",
    "BLOQUE_ETAPAS",
    "VIAJA_SOLO",
    "VIAJA_PAREJA",
    "VIAJA_HIJOS",
    "VIAJA_OTROSFAMILIARES",
    "VIAJA_AMIGOS",
    "VIAJA_COMPTRABAJO",
    "MIEMV",
    "MIEMV_15MAS",
    "MIEMV_15MENOS",
    "SEXO",
    "EDAD",
    "CCAA_RESIDENCIA",
    "TAMAMU",
    "URBA",
    "NIVELEST",
    "RELAECON",
    "TIPHOGAR",
    "MH",
    "VIVSEC",
    "INGR_HOG",
]

TARGET_COLUMN = "GASTOFI_TOTAL"

VIAJA_COLUMNS = [
    "VIAJA_SOLO",
    "VIAJA_PAREJA",
    "VIAJA_HIJOS",
    "VIAJA_OTROSFAMILIARES",
    "VIAJA_AMIGOS",
    "VIAJA_COMPTRABAJO",
]

CATEGORICAL_COLUMNS = [
    "PAISDEST",
    "CCAADEST",
    "MOTIV",
    "TIPOVIAJ",
    "ALOJAPRIN",
    "TRANSPRIN",
    "PAQUETE",
    "CCAA_RESIDENCIA",
    "NIVELEST",
    "RELAECON",
    "TIPHOGAR",
    "INGR_HOG",
]

ALL_CATEGORICAL_COLUMNS = [
    "MES",
    "DESTESP",
    "PAISDEST",
    "CCAADEST",
    "MOTIV",
    "TIPOVIAJ",
    "ALOJAPRIN",
    "TRANSPRIN",
    "PAQUETE",
    "BLOQUE_ETAPAS",
    "SEXO",
    "CCAA_RESIDENCIA",
    "TAMAMU",
    "URBA",
    "NIVELEST",
    "RELAECON",
    "TIPHOGAR",
    "VIVSEC",
    "INGR_HOG",
]

NUMERIC_COLUMNS = [
    "NPERNOC_CORR",
    "MIEMV",
    "MIEMV_15MAS",
    "MIEMV_15MENOS",
    "EDAD",
    "MH",
]


class TripBaseTransformer(BaseEstimator, TransformerMixin):
    """Apply questionnaire imputation and feature engineering without one-hot encoding."""

    def __init__(self) -> None:
        self.fallback_defaults_: dict[str, float | int] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TripBaseTransformer":
        df = self._prepare_base(X)
        self.fallback_defaults_ = {}
        for col in RAW_FEATURE_COLUMNS:
            if col in NUMERIC_COLUMNS:
                self.fallback_defaults_[col] = float(df[col].median())
            else:
                mode_series = df[col].mode(dropna=True)
                self.fallback_defaults_[col] = int(mode_series.iloc[0]) if not mode_series.empty else 0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._prepare_base(X)
        for col, default_val in self.fallback_defaults_.items():
            if col not in df.columns:
                df[col] = default_val
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)

        out = self._add_engineered_features(df)
        for col in ALL_CATEGORICAL_COLUMNS:
            out[col] = out[col].round().astype(int)
        return out

    def _prepare_base(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[RAW_FEATURE_COLUMNS].copy()
        for col in RAW_FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df[VIAJA_COLUMNS] = df[VIAJA_COLUMNS].fillna(0)
        df["PAQUETE"] = df["PAQUETE"].fillna(6)
        df["NIVELEST"] = df["NIVELEST"].fillna(1)
        df["RELAECON"] = df["RELAECON"].fillna(4)
        return df

    def _add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ES_EXTRANJERO"] = (out["DESTESP"] == 6).astype(int)
        out["ALOJAMIENTO_MERCADO"] = (out["ALOJAPRIN"] <= 9).astype(int)
        out["TRANSPORTE_AEREO"] = (out["TRANSPRIN"] == 1).astype(int)
        out["TIENE_ETAPAS"] = (out["BLOQUE_ETAPAS"] == 1).astype(int)
        out["TIENE_VIVSEC"] = (out["VIVSEC"] == 1).astype(int)
        miemv_safe = out["MIEMV"].replace(0, np.nan).fillna(1.0)
        out["NOCHES_POR_MIEMBRO"] = out["NPERNOC_CORR"] / miemv_safe
        return out


class TripFeatureTransformer(TripBaseTransformer):
    """Apply imputation, feature engineering, and one-hot encoding for tree ensembles."""

    def __init__(self) -> None:
        super().__init__()
        self.encoded_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TripFeatureTransformer":
        super().fit(X, y)
        engineered = self._engineer_and_encode(super().transform(X))
        self.encoded_columns_ = engineered.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        engineered = self._engineer_and_encode(super().transform(X))
        return engineered.reindex(columns=self.encoded_columns_, fill_value=0)

    def _engineer_and_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.drop(["DESTESP", "BLOQUE_ETAPAS", "VIVSEC"], axis=1)
        for col in CATEGORICAL_COLUMNS:
            out[col] = out[col].round().astype(int)
        return pd.get_dummies(out, columns=CATEGORICAL_COLUMNS, dtype=int)
