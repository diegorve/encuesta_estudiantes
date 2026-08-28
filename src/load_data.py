import pandas as pd 
from pathlib import Path

def load_survey_data(file_path: str) -> pd.DataFrame:
    file_path = Path(file_path)
    df = pd.read_excel(file_path)
    return df