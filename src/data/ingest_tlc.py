import datetime
import numpy as np
import pandas as pd
from sqlalchemy import text
from src.data.db import get_session, Mobility, Zone, Weather
from src.utils.config import get_config
from src.utils.logger import logger

def fetch_tlc_mobility_sample(month: int = 1) -> pd.DataFrame:
    """Attempts to fetch and sample real TLC Yellow Taxi trip data from S3."""
    cfg = get_config()
    url = f"https://d37gvrvc0wt4s1.cloudfront.net/trip-data/yellow_tripdata_{cfg.data.ingestion.tlc_year}-{month:02d}.parquet"
    
    logger.info("Attempting to load real TLC Taxi dataset from: %s", url)
    try:
        columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "PULocationID", "DOLocationID"]
        df = pd.read_parquet(url, columns=columns)
        df = df.sample(frac=0.05, random_state=42)
        logger.info("Successfully fetched and sampled %d rows from TLC parquet.", len(df))
        return df
    except Exception as e:
        logger.error("Failed to load TLC Parquet: %s. Using synthetic mobility fallback.", str(e))
        return pd.DataFrame()

def generate_synthetic_mobility(zones: list[int], start_date: str, end_date: str) -> pd.DataFrame:
    """Generates realistic hourly mobility activity for each zone, coupled with weather."""
    logger.info("Generating synthetic taxi mobility data coupled with weather...")
    
    np.random.seed(42)
    timestamps = pd.date_range(start=start_date, end=end_date, freq='h', tz='UTC')
    
    precipitation_map = {}
    with get_session() as session:
        result = session.execute(text("SELECT timestamp, precipitation FROM weather")).fetchall()
        for ts, prcp in result:
            precipitation_map[ts.replace(tzinfo=datetime.timezone.utc)] = prcp

    hours = timestamps.hour.values
    day_of_weeks = timestamps.dayofweek.values
    
    # Base diurnal traffic pattern
    base_activity = 10.0 + 30.0 * np.exp(-((hours - 8.5)**2) / 2.0) + 40.0 * np.exp(-((hours - 18.0)**2) / 4.0)
    weekend_mask = day_of_weeks >= 5
    base_activity[weekend_mask] = 15.0 + 20.0 * np.sin(2 * np.pi * (hours[weekend_mask] - 12) / 24)
    
    data = []
    # Process all official zones dynamically
    sample_zones = zones

    for zone_id in sample_zones:
        zone_mult = np.random.uniform(0.5, 2.5)
        
        pickup_counts = base_activity * zone_mult * np.random.uniform(0.8, 1.2, len(timestamps))
        dropoff_counts = base_activity * zone_mult * np.random.uniform(0.8, 1.2, len(timestamps))
        
        # Weather coupling: rain reduces mobility activity
        for idx, ts in enumerate(timestamps):
            prcp = precipitation_map.get(ts, 0.0)
            if prcp > 0:
                reduction_factor = max(0.5, 1.0 - (prcp / 10.0))
                pickup_counts[idx] *= reduction_factor
                dropoff_counts[idx] *= reduction_factor
        
        pickup_counts = np.round(pickup_counts).astype(int)
        dropoff_counts = np.round(dropoff_counts).astype(int)
        
        avg_dist = np.random.uniform(1.5, 4.0, len(timestamps))
        avg_dur = avg_dist * np.random.uniform(4.0, 8.0, len(timestamps))
        
        mob_density = (pickup_counts + dropoff_counts) / 10.0
        
        for idx, ts in enumerate(timestamps):
            data.append({
                "timestamp": ts,
                "zone_id": zone_id,
                "pickup_count": int(pickup_counts[idx]),
                "dropoff_count": int(dropoff_counts[idx]),
                "avg_trip_distance": float(avg_dist[idx]),
                "avg_trip_duration": float(avg_dur[idx]),
                "mobility_density": float(mob_density[idx])
            })
            
    return pd.DataFrame(data)

def ingest_tlc() -> None:
    """Runs TLC taxi mobility ingestion and stores it in the database."""
    cfg = get_config()
    
    with get_session() as session:
        zone_ids = [z.zone_id for z in session.query(Zone.zone_id).all()]
        if not zone_ids:
            logger.error("No zones found in database. Ingest zones first!")
            return
            
        session.query(Mobility).delete()
        
    df_sample = fetch_tlc_mobility_sample(month=1)
    
    if not df_sample.empty:
        logger.info("Processing real TLC mobility sample data...")
        df_sample["pickup_hour"] = pd.to_datetime(df_sample["tpep_pickup_datetime"]).dt.floor("h")
        df_sample["duration_min"] = (pd.to_datetime(df_sample["tpep_dropoff_datetime"]) - pd.to_datetime(df_sample["tpep_pickup_datetime"])).dt.total_seconds() / 60.0
        
        agg_pickup = df_sample.groupby(["pickup_hour", "PULocationID"]).agg(
            pickup_count=("tpep_pickup_datetime", "count"),
            avg_trip_distance=("trip_distance", "mean"),
            avg_trip_duration=("duration_min", "mean")
        ).reset_index().rename(columns={"PULocationID": "zone_id", "pickup_hour": "timestamp"})
        
        agg_dropoff = df_sample.groupby(["pickup_hour", "DOLocationID"]).agg(
            dropoff_count=("tpep_pickup_datetime", "count")
        ).reset_index().rename(columns={"DOLocationID": "zone_id", "pickup_hour": "timestamp"})
        
        merged = pd.merge(agg_pickup, agg_dropoff, on=["timestamp", "zone_id"], how="outer").fillna(0)
        merged = merged[merged["zone_id"].isin(zone_ids)]
        merged["mobility_density"] = (merged["pickup_count"] + merged["dropoff_count"]) / 10.0
        
        with get_session() as session:
            for _, row in merged.iterrows():
                mob = Mobility(
                    timestamp=row["timestamp"].to_pydatetime(),
                    zone_id=int(row["zone_id"]),
                    pickup_count=int(row["pickup_count"]),
                    dropoff_count=int(row["dropoff_count"]),
                    avg_trip_distance=float(row["avg_trip_distance"]),
                    avg_trip_duration=float(row["avg_trip_duration"]),
                    mobility_density=float(row["mobility_density"])
                )
                session.add(mob)
            logger.info("Successfully ingested %d real TLC taxi mobility records.", len(merged))
    else:
        df_sync = generate_synthetic_mobility(zone_ids, cfg.data.ingestion.start_date, cfg.data.ingestion.end_date)
        
        logger.info("Loading synthetic mobility records into database...")
        with get_session() as session:
            batch = []
            for _, row in df_sync.iterrows():
                mob = Mobility(
                    timestamp=row["timestamp"].to_pydatetime(),
                    zone_id=int(row["zone_id"]),
                    pickup_count=int(row["pickup_count"]),
                    dropoff_count=int(row["dropoff_count"]),
                    avg_trip_distance=float(row["avg_trip_distance"]),
                    avg_trip_duration=float(row["avg_trip_duration"]),
                    mobility_density=float(row["mobility_density"])
                )
                batch.append(mob)
                if len(batch) >= 10000:
                    session.add_all(batch)
                    session.flush()
                    batch = []
            if batch:
                session.add_all(batch)
                session.flush()
                
            logger.info("Successfully ingested %d synthetic TLC taxi mobility records.", len(df_sync))

if __name__ == "__main__":
    ingest_tlc()
