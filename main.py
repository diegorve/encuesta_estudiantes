# src/main.py

from pathlib import Path
import pandas as pd

from src.load_data import load_survey_data
from src.reliability import cronbach_alpha, item_total_correlation
from src.factor_analysis import run_efa
from src.preprocess import recode_pl_variables   # si ya creaste este módulo

DATA_PATH = "data/encuesta_satisfaccion_2025.xlsx"
REPORT_RELIABILITY = "reports/confiabilidad_pl.xlsx"
REPORT_FACTORS = "reports/factores_pl.xlsx"


def main():
    # 1. Cargar datos
    df = load_survey_data(DATA_PATH)

    # 2. Recodificar variables pl_
    df = recode_pl_variables(df)

    # 3. Seleccionar únicamente columnas pl_
    pl_cols = [col for col in df.columns if col.startswith("pl_")]
    df_pl = df[pl_cols].dropna()

    print(f"Variables pl_ detectadas: {len(pl_cols)}")

    # 4. Confiabilidad (Cronbach + item-total)
    alpha = cronbach_alpha(df_pl)
    item_corr = item_total_correlation(df_pl)

    reliability_report = pd.DataFrame({
        "item": item_corr.index,
        "item_total_corr": item_corr["item_total_corr"],
        "cronbach_alpha_scale": alpha
    })

    reliability_report.to_excel(REPORT_RELIABILITY, index=False)
    print("Reporte de confiabilidad guardado en:", REPORT_RELIABILITY)

    # 5. AFE para todas las variables pl_
    loadings = run_efa(df_pl)
    loadings.to_excel(REPORT_FACTORS)
    print("Cargas factoriales guardadas en:", REPORT_FACTORS)


if __name__ == "__main__":
    main()
