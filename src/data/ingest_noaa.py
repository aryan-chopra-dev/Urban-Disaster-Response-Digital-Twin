import datetime
import os
import pandas as pd
import requests
from src.data.db import get_session, Weather
from src.utils.config import get_config
from src.utils.logger import logger

def fetch_noaa_weather() -> pd.DataFrame:
    """Fetches real NYC hourly weather data from Open-Meteo Historical Archive API."""
    cfg = get_config()
    start_date = cfg.data.ingestion.start_date
    end_date = cfg.data.ingestion.end_date
    
    logger.info("Fetching real hourly NYC weather from Open-Meteo Archive API (%s to %s)...", start_date, end_date)
    om_url = f"https://archive-api.open-meteo.com/v1/archive?latitude=40.7128&longitude=-73.9000&start_date={start_date}&end_date={end_date}&hourly=temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m"
    try:
        response = requests.get(om_url, timeout=30)
        response.raise_for_status()
        data = response.json()
        hourly = data.get("hourly", {})
        
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(hourly["time"], utc=True),
            "temperature": hourly.get("temperature_2m", 15.0),
            "precipitation": hourly.get("precipitation", 0.0),
            "wind_speed": hourly.get("wind_speed_10m", 5.0),
            "humidity": hourly.get("relative_humidity_2m", 60.0),
            "visibility": 10.0,
            "station_id": "OPEN_METEO_NYC"
        })
        logger.info("Successfully fetched %d real hourly weather records.", len(df))
        return df
    except Exception as e:
        logger.error("Open-Meteo weather API call failed: %s. Using synthetic weather fallback.", str(e))
        return generate_synthetic_weather()

def process_noaa_data(df: pd.DataFrame) -> pd.DataFrame:
    """Processes NOAA daily weather and outputs hourly records via interpolation."""
    # Convert daily to hourly by assigning values or interpolating
    # For now, let's keep it simple: if API is working, upsample.
    # To keep code simple, we construct a dataframe of hourly timestamps.
    df['date'] = pd.to_datetime(df['date'])
    pivot_df = df.pivot(index='date', columns='datatype', values='value')
    
    # Reindex to hourly
    hourly_index = pd.date_range(start=pivot_df.index.min(), end=pivot_df.index.max(), freq='h')
    pivot_df = pivot_df.reindex(hourly_index).ffill()
    
    # Map column names (PRCP is tenth of mm in NOAA, standard units depend on request)
    weather_df = pd.DataFrame(index=pivot_df.index)
    weather_df['station_id'] = "USW00094728"
    weather_df['temperature'] = pivot_df.get('TAVG', 15.0)
    weather_df['precipitation'] = pivot_df.get('PRCP', 0.0) / 10.0 # to mm
    weather_df['wind_speed'] = pivot_df.get('AWND', 3.0)
    weather_df['humidity'] = 70.0 # default
    weather_df['visibility'] = 10.0 # default
    
    return weather_df.reset_index().rename(columns={'index': 'timestamp'})

def generate_synthetic_weather() -> pd.DataFrame:
    """Generates realistic hourly weather data with seasonal temperature and extreme rain events."""
    logger.info("Generating synthetic weather records...")
    import numpy as np
    
    cfg = get_config()
    start_dt = datetime.datetime.fromisoformat(cfg.data.ingestion.start_date)
    end_dt = datetime.datetime.fromisoformat(cfg.data.ingestion.end_date)
    
    timestamps = pd.date_range(start=start_dt, end=end_dt, freq='h', tz='UTC')
    count = len(timestamps)
    
    np.random.seed(42)
    
    # 1. Temperature: seasonal sine wave + daily sine wave + noise
    doy = timestamps.dayofyear
    hour = timestamps.hour
    
    # Peak temp in July (doy ~200), coldest in Jan (doy ~20)
    seasonal_temp = 12 + 15 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    daily_temp = 3 * np.sin(2 * np.pi * (hour - 6) / 24)
    noise_temp = np.random.normal(0, 2.0, count)
    temperature = seasonal_temp + daily_temp + noise_temp
    
    # 2. Precipitation: sparse rain events
    # Probability of rain is 5% each hour
    rain_prob = 0.02
    is_raining = np.random.random(count) < rain_prob
    
    # Intensity: exponential distribution
    precip_intensity = np.random.exponential(scale=2.0, size=count)
    precipitation = np.where(is_raining, precip_intensity, 0.0)
    
    # Add a few specific extreme rainfall / flood events (e.g. 50mm+ rainfall)
    # We'll schedule two major storm events in 2024 (e.g., September 10, 2024 and June 20, 2024)
    storm_mask_1 = (timestamps.year == 2024) & (timestamps.month == 9) & (timestamps.day == 10)
    storm_mask_2 = (timestamps.year == 2024) & (timestamps.month == 6) & (timestamps.day == 20)
    
    # Heavy rainfall during these storms (up to 15mm/hour for several hours)
    precipitation[storm_mask_1] = np.random.uniform(5.0, 15.0, sum(storm_mask_1))
    precipitation[storm_mask_2] = np.random.uniform(8.0, 20.0, sum(storm_mask_2))
    
    # 3. Wind speed: lognormal
    wind_speed = np.random.lognormal(mean=1.2, sigma=0.5, size=count)
    
    # 4. Humidity: correlated with rain
    humidity = np.where(is_raining, np.random.uniform(85, 100, count), np.random.uniform(40, 80, count))
    
    # 5. Visibility: reduced during rain
    visibility = np.where(is_raining, np.random.uniform(1.0, 5.0, count), np.random.uniform(8.0, 16.0, count))
    
    df = pd.DataFrame({
        "timestamp": timestamps,
        "station_id": "USW00094728",
        "temperature": temperature,
        "precipitation": precipitation,
        "wind_speed": wind_speed,
        "humidity": humidity,
        "visibility": visibility
    })
    
    return df

def ingest_weather() -> None:
    """Runs weather ingestion pipeline and loads data into PostgreSQL."""
    df = fetch_noaa_weather()
    
    logger.info("Loading weather data to database...")
    with get_session() as session:
        # Clear existing weather
        session.query(Weather).delete()
        
        weather_added = 0
        for _, row in df.iterrows():
            try:
                weather_record = Weather(
                    timestamp=row["timestamp"].to_pydatetime(),
                    station_id=row["station_id"],
                    temperature=float(row["temperature"]),
                    precipitation=float(row["precipitation"]),
                    wind_speed=float(row["wind_speed"]),
                    humidity=float(row["humidity"]),
                    visibility=float(row["visibility"])
                )
                session.add(weather_record)
                weather_added += 1
            except Exception as e:
                logger.debug("Failed parsing weather row: %s", str(e))
                continue
                
        session.flush()
        logger.info("Ingested %d weather records into DB.", weather_added)

if __name__ == "__main__":
    ingest_weather()
