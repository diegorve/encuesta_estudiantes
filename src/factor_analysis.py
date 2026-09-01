# src/factor_analysis.py

import pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

def run_efa(df_scale: pd.DataFrame, n_factors: int = None):
    """
    Ejecuta AFE sobre una escala.
    Si n_factors es None, se puede decidir por eigenvalues > 1.
    """
    df = df_scale.dropna()
    
    # KMO y Bartlett
    kmo_all, kmo_model = calculate_kmo(df)
    chi_square_value, p_value = calculate_bartlett_sphericity(df)

    print(f"KMO: {kmo_model:.3f}")
    print(f"Bartlett chi2: {chi_square_value:.3f}, p-value: {p_value:.5f}")

    # Si no se especifica número de factores, se puede explorar
    fa = FactorAnalyzer(rotation="varimax")
    fa.fit(df)

    eigenvalues, _ = fa.get_eigenvalues()
    print("Eigenvalues:", eigenvalues)

    if n_factors is None:
        n_factors = sum(eigenvalues > 1)

    fa = FactorAnalyzer(n_factors=n_factors, rotation="varimax")
    fa.fit(df)

    loadings = pd.DataFrame(
        fa.loadings_,
        index=df.columns,
        columns=[f"Factor_{i+1}" for i in range(n_factors)]
    )

    return loadings
