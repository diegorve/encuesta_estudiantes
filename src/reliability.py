# src/reliability.py

import numpy as np
import pandas as pd


# Calcular alpha de crombach
def cronbach_alpha(df_scale: pd.DataFrame) -> float:
    """
    Calcula Cronbach's alpha para un conjunto de ítems (columnas Likert).
    """
    df = df_scale.dropna()
    k = df.shape[1]
    variances_items = df.var(axis=0, ddof=1)
    total_score = df.sum(axis=1)
    variance_total = total_score.var(ddof=1)

    alpha = (k / (k - 1)) * (1 - (variances_items.sum() / variance_total))
    return alpha

# Calcular correlación ítem-total
def item_total_correlation(df_scale: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula correlación de cada ítem con el total de la escala.
    """
    df = df_scale.dropna()
    total_score = df.sum(axis=1)
    correlations = {}

    for col in df.columns:
        correlations[col] = df[col].corr(total_score)

    return pd.DataFrame.from_dict(correlations, orient="index", columns=["item_total_corr"])

# Resumen de confiabilidad para todas las escalas

from src.config import SCALES

def reliability_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for scale_name, items in SCALES.items():
        df_scale = df[items]
        alpha = cronbach_alpha(df_scale)
        item_corr = item_total_correlation(df_scale)

        for item, corr in item_corr["item_total_corr"].items():
            rows.append({
                "scale": scale_name,
                "item": item,
                "cronbach_alpha_scale": alpha,
                "item_total_corr": corr,
            })

    return pd.DataFrame(rows)
