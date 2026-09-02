import pandas as pd

def recode_pl_variables(df):
    pl_cols = [col for col in df.columns if col.startswith("pl_")]

    for col in pl_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.extract(r"(\d)")   # captura el PRIMER dígito
            .astype(float)        # flotante
        )

    return df