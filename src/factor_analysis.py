import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from scipy.stats import chi2
from numpy.linalg import inv, det

# -----------------------------
# 1. KMO (implementación propia)
# -----------------------------
def calculate_kmo_sklearn(df):
    corr = df.corr().values
    inv_corr = inv(corr)

    partial_corr = -inv_corr / np.sqrt(np.outer(np.diag(inv_corr), np.diag(inv_corr)))
    np.fill_diagonal(partial_corr, 0)

    corr_sq = corr**2
    partial_corr_sq = partial_corr**2

    kmo_num = np.sum(corr_sq) - np.sum(np.diag(corr_sq))
    kmo_den = kmo_num + (np.sum(partial_corr_sq) - np.sum(np.diag(partial_corr_sq)))

    kmo_model = kmo_num / kmo_den
    return kmo_model


# ---------------------------------
# 2. Bartlett (implementación propia)
# ---------------------------------
def calculate_bartlett_sklearn(df):
    corr = df.corr().values
    n = df.shape[0]
    p = df.shape[1]

    chi_square = -(n - 1 - (2*p + 5)/6) * np.log(det(corr))
    df_bartlett = p*(p-1)/2
    p_value = 1 - chi2.cdf(chi_square, df_bartlett)

    return chi_square, p_value


# -----------------------------
# 3. Rotación Varimax manual
# -----------------------------
def varimax(Phi, gamma=1.0, q=20, tol=1e-6):
    p, k = Phi.shape
    R = np.eye(k)
    d = 0

    for i in range(q):
        d_old = d
        Lambda = np.dot(Phi, R)
        u, s, vh = np.linalg.svd(
            np.dot(
                Phi.T,
                Lambda**3 - (gamma/p) * np.dot(Lambda, np.diag(np.diag(np.dot(Lambda.T, Lambda))))
            )
        )
        R = np.dot(u, vh)
        d = np.sum(s)

        if d_old != 0 and d/d_old < 1 + tol:
            break

    return np.dot(Phi, R)


# -----------------------------
# 4. AFE con sklearn + Varimax
# -----------------------------
def run_efa_sklearn(df, n_factors=None):

    # Limpieza crítica
    df = df.replace(0, np.nan)
    df = df.dropna(axis=1, how="all")
    df = df.loc[:, df.var() > 0]
    df = df.loc[:, df.nunique() > 1]
    df = df.fillna(df.mean())
    df = df.apply(pd.to_numeric, errors="coerce")

    # KMO y Bartlett
    kmo = calculate_kmo_sklearn(df)
    chi_square, p_value = calculate_bartlett_sklearn(df)

    print(f"KMO: {kmo:.3f}")
    print(f"Bartlett chi2: {chi_square:.3f}, p-value: {p_value:.5f}")

    # Factor Analysis sin rotación
    fa = FactorAnalysis()
    fa.fit(df)

    # Eigenvalues
    corr = df.corr().values
    eigenvalues = np.linalg.eigvals(corr)
    print("Eigenvalues:", eigenvalues)

    # Selección automática de factores
    if n_factors is None:
        n_factors = sum(eigenvalues > 1)

    fa = FactorAnalysis(n_components=n_factors)
    fa.fit(df)

    # Cargas factoriales sin rotación
    loadings = fa.components_.T

    # Rotación Varimax
    loadings_rot = varimax(loadings)

    # DataFrame final
    loadings_df = pd.DataFrame(
        loadings_rot,
        index=df.columns,
        columns=[f"Factor_{i+1}" for i in range(n_factors)]
    )

    return loadings_df
