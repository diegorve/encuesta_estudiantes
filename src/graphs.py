import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================
# 1. Cargar la matriz factorial desde Excel
# ============================
df = pd.read_excel("reports/factores_pl.xlsx")

# ============================
# 2. Convertir comas decimales a puntos
# ============================
df = df.replace(",", ".", regex=True)

# ============================
# 3. Convertir columnas numéricas
# ============================
for col in df.columns[1:]:   # la primera columna es el nombre del ítem
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ============================
# 4. Tomar valores absolutos
# ============================
df_abs = df.copy()
df_abs.iloc[:, 1:] = df_abs.iloc[:, 1:].abs()

# ============================
# 5. Crear el heatmap SIN eje Y
# ============================
plt.figure(figsize=(16, 22))

ax = sns.heatmap(
    df_abs.iloc[:, 1:],              # solo columnas de factores
    cmap="magma",                    # paleta de alto contraste
    #annot=True,                      # mostrar valores
    fmt=".2f",                       # formato de números
    xticklabels=df_abs.columns[1:],  # nombres de factores
    yticklabels=False                # quitar eje Y completamente
)

# Quitar ticks del eje Y
ax.set_yticks([])

plt.title("Mapa de calor de cargas factoriales (valor absoluto)", fontsize=18)
plt.xlabel("Factores", fontsize=14)
plt.ylabel("")  # sin eje Y

plt.tight_layout()
plt.show()
