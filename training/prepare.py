"""Étape DVC `prepare` : data/raw -> data/processed/churn_clean.csv (nettoyé et validé)."""

import pandas as pd

from attrition.config import CLEAN_DATA_PATH, RAW_DATA_PATH
from attrition.features import clean_raw_data
from attrition.schema import validate_clients


def prepare() -> pd.DataFrame:
    df = validate_clients(clean_raw_data(pd.read_csv(RAW_DATA_PATH)), with_target=True)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    data = prepare()
    print(f"{CLEAN_DATA_PATH.relative_to(CLEAN_DATA_PATH.parents[2])} : {len(data)} clients, "
          f"{data.columns.size} colonnes, {data['Churn'].mean():.1%} de partants")
