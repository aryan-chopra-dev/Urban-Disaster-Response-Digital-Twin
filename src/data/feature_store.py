import datetime
import pandas as pd
from sqlalchemy import text
from src.data.db import get_session, ZoneHourFeatures, engine
from src.utils.logger import logger

def get_features(zone_id: int, timestamp: datetime.datetime) -> pd.Series:
    """Retrieves a single feature vector for a zone at a specific hour."""
    query_str = "SELECT * FROM zone_hour_features WHERE zone_id = :zone_id AND hour_timestamp = :timestamp"
    df = pd.read_sql_query(
        text(query_str),
        con=engine,
        params={"zone_id": zone_id, "timestamp": timestamp}
    )
    if df.empty:
        return pd.Series(dtype=float)
    return df.iloc[0]

def get_features_range(zone_ids: list[int], start: datetime.datetime, end: datetime.datetime) -> pd.DataFrame:
    """Retrieves feature vectors for a list of zones across a time range."""
    if not zone_ids:
        return pd.DataFrame()
    query_str = "SELECT * FROM zone_hour_features WHERE zone_id = ANY(:zone_ids) AND hour_timestamp >= :start AND hour_timestamp <= :end"
    return pd.read_sql_query(
        text(query_str),
        con=engine,
        params={"zone_ids": zone_ids, "start": start, "end": end}
    )

def get_train_val_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retrieves all feature store rows split chronologically for train/val/test.
    
    Train: 2023
    Val: Early 2024 (Jan 1 - Jun 30)
    Test: Late 2024 - 2025 (Jul 1, 2024 - Dec 31, 2025)
    """
    logger.info("Retrieving train, validation, and test datasets from feature store using optimized read_sql...")
    
    # Query database using pandas read_sql for speed
    df = pd.read_sql_query(
        text("SELECT * FROM zone_hour_features ORDER BY hour_timestamp"),
        con=engine
    )
    
    if df.empty:
        logger.warning("Feature store is empty!")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        
    df["hour_timestamp"] = pd.to_datetime(df["hour_timestamp"])
    
    # Localize/normalize dates
    df_ts = df["hour_timestamp"]
    if df_ts.dt.tz is None:
        df_ts = df_ts.dt.tz_localize("UTC")
    else:
        df_ts = df_ts.dt.tz_convert("UTC")

    # Chronological 70% Train / 15% Val / 15% Test split
    n = len(df)
    train_cutoff = int(n * 0.70)
    val_cutoff = int(n * 0.85)

    train_df = df.iloc[:train_cutoff].reset_index(drop=True)
    val_df = df.iloc[train_cutoff:val_cutoff].reset_index(drop=True)
    test_df = df.iloc[val_cutoff:].reset_index(drop=True)

    # 6-hour horizon target classification (0=LOW, 1-2=MEDIUM, 3+=HIGH)
    def categorize_6h(c):
        if c == 0:
            return 0
        elif c <= 2:
            return 1
        else:
            return 2

    for d in [train_df, val_df, test_df]:
        if "future_incident_count_6h" in d.columns:
            d["target_6h"] = d["future_incident_count_6h"].apply(categorize_6h)
            d["future_high_risk"] = d["target_6h"]
    
    logger.info("Split sizes (70/15/15): Train=%d, Val=%d, Test=%d", len(train_df), len(val_df), len(test_df))
    return train_df, val_df, test_df

