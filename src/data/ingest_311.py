import datetime
from typing import Any
import numpy as np
import pandas as pd
import requests
from src.data.db import get_session, Incident, init_db
from src.utils.config import get_config
from src.utils.logger import logger

def fetch_nyc_311(limit: int = 60000) -> pd.DataFrame:
    """Fetches disaster-relevant 311 complaints from NYC Socrata API across all 12 months of 2024."""
    cfg = get_config()
    complaints = [
        "Street Flooding", "Sewer Backup", "Water Leak", "Water System", 
        "Blocked Driveway", "Street Condition", "Traffic", "Hazardous Materials"
    ]
    complaint_query = " OR ".join([f"complaint_type = '{c}'" for c in complaints])
    
    monthly_dfs = []
    records_per_month = max(1000, limit // 12)
    
    for month in range(1, 13):
        start_str = f"2024-{month:02d}-01T00:00:00"
        end_day = 31 if month in [1, 3, 5, 7, 8, 10, 12] else (29 if month == 2 else 30)
        end_str = f"2024-{month:02d}-{end_day:02d}T23:59:59"
        
        where_clause = f"({complaint_query}) AND created_date >= '{start_str}' AND created_date <= '{end_str}'"
        params = {
            "$where": where_clause,
            "$limit": records_per_month,
            "$order": "created_date ASC"
        }
        
        try:
            logger.info("Requesting 311 data for month %d/2024 from Socrata API...", month)
            response = requests.get(cfg.data.ingestion.nyc_311_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            if data:
                m_df = pd.DataFrame(data)
                monthly_dfs.append(m_df)
        except Exception as e:
            logger.warning("Failed fetching month %d 311 data: %s", month, str(e))

    if monthly_dfs:
        full_df = pd.concat(monthly_dfs, ignore_index=True)
        logger.info("Successfully fetched %d records across all 12 months from NYC 311 API.", len(full_df))
        return full_df
    else:
        logger.error("Failed to fetch monthly 311 API data. Falling back to synthetic 2024 311 generation.")
        return generate_synthetic_311(limit)

def generate_synthetic_311(count: int = 50000) -> pd.DataFrame:
    """Generates synthetic 311 disaster requests for testing and offline run matching config timeframe."""
    logger.info("Generating %d synthetic 311 service request records for 2024...", count)
    np.random.seed(42)
    cfg = get_config()
    
    start_ts = datetime.datetime.fromisoformat(cfg.data.ingestion.start_date).replace(tzinfo=datetime.timezone.utc).timestamp()
    end_ts = datetime.datetime.fromisoformat(cfg.data.ingestion.end_date).replace(tzinfo=datetime.timezone.utc).timestamp()
    
    created_ts = np.random.uniform(start_ts, end_ts, count)
    created_dates = [datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc) for ts in created_ts]
    
    resolution_days = np.random.exponential(scale=1.5, size=count)
    closed_dates = []
    for cd, rd in zip(created_dates, resolution_days):
        if np.random.random() < 0.1:
            closed_dates.append(None)
        else:
            closed_dates.append(cd + datetime.timedelta(days=float(rd)))
            
    complaint_types = ["Street Flooding", "Sewer Backup", "Water Leak", "Blocked Driveway", "Street Condition", "Traffic"]
    descriptors = {
        "Street Flooding": "Catch Basin Clogged/Flooding",
        "Sewer Backup": "Sewer Backup/Overflow",
        "Water Leak": "Water Leak On Street",
        "Blocked Driveway": "No Access",
        "Street Condition": "Pothole",
        "Traffic": "Congestion/Delay"
    }
    
    agencies = ["DEP", "DEP", "DEP", "NYPD", "DOT", "DOT"]
    boroughs = ["MANHATTAN", "BROOKLYN", "QUEENS", "BRONX", "STATEN ISLAND"]
    
    latitudes = np.random.uniform(40.50, 40.90, count)
    longitudes = np.random.uniform(-74.25, -73.70, count)
    
    data = []
    for i in range(count):
        comp = np.random.choice(complaint_types)
        desc = descriptors[comp]
        idx = complaint_types.index(comp)
        agency = agencies[idx]
        boro = np.random.choice(boroughs)
        
        data.append({
            "created_date": created_dates[i].isoformat(),
            "closed_date": closed_dates[i].isoformat() if closed_dates[i] else None,
            "complaint_type": comp,
            "descriptor": desc,
            "location_type": "Street",
            "agency": agency,
            "borough": boro,
            "incident_zip": f"10{np.random.randint(10, 99)}",
            "latitude": str(latitudes[i]),
            "longitude": str(longitudes[i])
        })
        
    return pd.DataFrame(data)

def _sanitize(val: Any) -> Any:
    """Helper to convert pandas NaN/NAT values to None for SQL safety."""
    if pd.isna(val):
        return None
    return str(val) if isinstance(val, (str, int)) else val

def ingest_311() -> None:
    """Runs 311 ingestion pipeline: fetch, clean, write to PostgreSQL."""
    df = fetch_nyc_311()
    
    logger.info("Cleaning and transforming 311 incident data...")
    df = df.dropna(subset=["latitude", "longitude"])
    if df.empty:
        logger.warning("No incidents with valid coordinates found. Aborting ingestion.")
        return
        
    with get_session() as session:
        session.query(Incident).delete()
        
        incidents_added = 0
        for _, row in df.iterrows():
            try:
                created_at = pd.to_datetime(row["created_date"]).to_pydatetime()
                closed_at = pd.to_datetime(row["closed_date"]).to_pydatetime() if pd.notnull(row.get("closed_date")) else None
                
                resolution_hours = None
                if closed_at and created_at:
                    resolution_hours = float((closed_at - created_at).total_seconds() / 3600.0)
                    
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                
                incident = Incident(
                    created_at=created_at,
                    closed_at=closed_at,
                    incident_type=_sanitize(row.get("complaint_type")),
                    descriptor=_sanitize(row.get("descriptor")),
                    location_type=_sanitize(row.get("location_type")),
                    agency=_sanitize(row.get("agency")),
                    borough=_sanitize(row.get("borough")),
                    zip_code=_sanitize(row.get("incident_zip")),
                    latitude=lat,
                    longitude=lon,
                    geometry=f"SRID=4326;POINT({lon} {lat})",
                    resolution_hours=resolution_hours
                )
                session.add(incident)
                incidents_added += 1
            except Exception as e:
                logger.debug("Failed parsing 311 row: %s", str(e))
                continue
                
        session.flush()
        logger.info("Ingested %d 311 incidents into DB.", incidents_added)

if __name__ == "__main__":
    ingest_311()
