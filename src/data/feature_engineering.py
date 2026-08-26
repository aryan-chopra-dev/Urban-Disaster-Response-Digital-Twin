import datetime
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from sqlalchemy import text
from shapely import wkt as swkt
from src.data.db import get_session, ZoneHourFeatures, engine
from src.utils.config import get_config
from src.utils.logger import logger

# Build feature store for the full calendar year (366 days)
_MAX_GRID_DAYS = 366

def build_features() -> None:
    """Combines spatial and temporal datasets to populate the central zone_hour_features store."""
    logger.info("Starting feature engineering pipeline...")
    
    with get_session() as session:
        # 1. Load Zones
        logger.info("Loading taxi zones...")
        zones_query = session.execute(text("SELECT zone_id, ST_AsText(geometry) FROM zones")).fetchall()
        if not zones_query:
            logger.error("No zones found. Run ingestion first!")
            return
        
        zones_df = pd.DataFrame(zones_query, columns=["zone_id", "geom_wkt"])
        zones_df["geometry"] = zones_df["geom_wkt"].apply(swkt.loads)
        zones_gdf = gpd.GeoDataFrame(zones_df, geometry="geometry", crs="EPSG:4326")
        
        # 2. Load Incidents
        logger.info("Loading 311 incidents...")
        incidents_query = session.execute(
            text("SELECT incident_id, created_at, closed_at, latitude, longitude, incident_type, resolution_hours FROM incidents")
        ).fetchall()
        
        incidents_df = pd.DataFrame(
            incidents_query, 
            columns=["incident_id", "created_at", "closed_at", "latitude", "longitude", "incident_type", "resolution_hours"]
        )
        
    # Spatial join: assign each incident to a zone
    if not incidents_df.empty:
        logger.info("Performing spatial join on incidents...")
        incidents_gdf = gpd.GeoDataFrame(
            incidents_df, 
            geometry=gpd.points_from_xy(incidents_df.longitude, incidents_df.latitude), 
            crs="EPSG:4326"
        )
        joined_incidents = gpd.sjoin(incidents_gdf, zones_gdf, how="inner", predicate="within")
        joined_incidents["hour"] = pd.to_datetime(joined_incidents["created_at"]).dt.floor("h")
    else:
        joined_incidents = pd.DataFrame(columns=["zone_id", "hour", "resolution_hours", "incident_type"])

    # Group incidents by hour and zone
    logger.info("Aggregating incidents by zone and hour...")
    if not joined_incidents.empty:
        # Count incidents
        inc_counts = joined_incidents.groupby(["hour", "zone_id"]).size().reset_index(name="incident_count")
        
        # Severity score (calculated as fraction of high-resolution-time or average resolution time)
        inc_res = joined_incidents.groupby(["hour", "zone_id"])["resolution_hours"].mean().reset_index(name="avg_resolution_hours")
        
        # Merge incident features
        inc_features = pd.merge(inc_counts, inc_res, on=["hour", "zone_id"], how="outer").fillna(0)
    else:
        inc_features = pd.DataFrame(columns=["hour", "zone_id", "incident_count", "avg_resolution_hours"])
        
    # 3. Load Weather
    logger.info("Loading weather data...")
    with get_session() as session:
        weather_query = session.execute(
            text("SELECT timestamp, temperature, precipitation, wind_speed, humidity, visibility FROM weather")
        ).fetchall()
    weather_df = pd.DataFrame(
        weather_query, 
        columns=["timestamp", "temperature", "precipitation", "wind_speed", "humidity", "visibility"]
    )
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"]).dt.floor("h")
    
    # Calculate rolling precipitation
    weather_df = weather_df.sort_values("timestamp")
    weather_df["precipitation_1h"] = weather_df["precipitation"]
    weather_df["precipitation_6h"] = weather_df["precipitation"].rolling(window=6, min_periods=1).sum()
    weather_df["precipitation_24h"] = weather_df["precipitation"].rolling(window=24, min_periods=1).sum()
    weather_df["extreme_weather_flag"] = (weather_df["precipitation_1h"] > 5.0) | (weather_df["wind_speed"] > 15.0)

    # 4. Load Mobility
    logger.info("Loading mobility data...")
    with get_session() as session:
        mobility_query = session.execute(
            text("SELECT timestamp, zone_id, pickup_count, dropoff_count, mobility_density FROM mobility")
        ).fetchall()
    mobility_df = pd.DataFrame(
        mobility_query, 
        columns=["timestamp", "zone_id", "pickup_count", "dropoff_count", "mobility_density"]
    )
    if not mobility_df.empty:
        mobility_df["timestamp"] = pd.to_datetime(mobility_df["timestamp"]).dt.floor("h")

    # 5. Build Base Grid: Time x Location (capped to _MAX_GRID_DAYS)
    logger.info("Constructing base modeling grid (Hour x Zone)...")
    cfg = get_config()
    start_dt = pd.to_datetime(cfg.data.ingestion.start_date).tz_localize("UTC")
    full_end_dt = pd.to_datetime(cfg.data.ingestion.end_date).tz_localize("UTC")
    # Cap to _MAX_GRID_DAYS to keep grid manageable
    end_dt = min(full_end_dt, start_dt + pd.Timedelta(days=_MAX_GRID_DAYS))
    all_hours = pd.date_range(start=start_dt, end=end_dt, freq='h')
    all_zones = zones_gdf["zone_id"].unique()
    logger.info("Grid: %d hours x %d zones = %d rows", len(all_hours), len(all_zones), len(all_hours) * len(all_zones))
    
    grid = pd.MultiIndex.from_product([all_hours, all_zones], names=["hour_timestamp", "zone_id"]).to_frame().reset_index(drop=True)
    grid["hour_timestamp"] = pd.to_datetime(grid["hour_timestamp"])
    
    # 6. Merge Datasets
    logger.info("Merging datasets into modeling grid...")
    # Merge incidents
    grid = pd.merge(grid, inc_features.rename(columns={"hour": "hour_timestamp"}), on=["hour_timestamp", "zone_id"], how="left").fillna(0)
    
    # Merge weather
    grid = pd.merge(grid, weather_df.rename(columns={"timestamp": "hour_timestamp"}), on="hour_timestamp", how="left").fillna(0)
    
    # Merge mobility
    if not mobility_df.empty:
        grid = pd.merge(grid, mobility_df.rename(columns={"timestamp": "hour_timestamp"}), on=["hour_timestamp", "zone_id"], how="left").fillna(0)
    else:
        grid["pickup_count"] = 0
        grid["dropoff_count"] = 0
        grid["mobility_density"] = 0.0

    # 7. Add Static Geographic Features (Roads, Facilities)
    logger.info("Calculating static spatial features (road density, facility counts)...")
    # Load Roads
    with get_session() as session:
        roads_query = session.execute(text("SELECT road_id, ST_AsText(geometry), length FROM roads")).fetchall()
    
    if roads_query:
        roads_df = pd.DataFrame(roads_query, columns=["road_id", "geom_wkt", "length"])
        roads_df["geometry"] = roads_df["geom_wkt"].apply(swkt.loads)
        roads_gdf = gpd.GeoDataFrame(roads_df, geometry="geometry", crs="EPSG:4326")
        
        # Spatial join roads to zones
        roads_joined = gpd.sjoin(roads_gdf, zones_gdf, how="inner", predicate="intersects")
        road_stats = roads_joined.groupby("zone_id").agg(
            road_density=("length", "sum"),
            intersection_count=("road_id", "count")
        ).reset_index()
    else:
        road_stats = pd.DataFrame(columns=["zone_id", "road_density", "intersection_count"])

    grid = pd.merge(grid, road_stats, on="zone_id", how="left").fillna(0)

    # Add simulated facility counts per zone (hospital and fire station)
    # Typically central zones have more hospitals and fire stations
    np.random.seed(42)
    hospitals = {zid: int(np.random.choice([0, 1, 2], p=[0.7, 0.2, 0.1])) for zid in all_zones}
    fire_stations = {zid: int(np.random.choice([0, 1], p=[0.8, 0.2])) for zid in all_zones}
    
    grid["hospital_count"] = grid["zone_id"].map(hospitals)
    grid["fire_station_count"] = grid["zone_id"].map(fire_stations)

    # 8. Temporal features
    logger.info("Generating temporal features...")
    grid["hour_of_day"] = grid["hour_timestamp"].dt.hour
    grid["day_of_week"] = grid["hour_timestamp"].dt.dayofweek
    grid["month"] = grid["hour_timestamp"].dt.month
    grid["is_weekend"] = grid["day_of_week"] >= 5
    grid["is_holiday"] = grid["month"].isin([1, 7, 11, 12]) & grid["hour_timestamp"].dt.day.isin([1, 4, 25, 31])
    
    # 9. Lag Features & Zero-Leakage Spatial Neighbor Lags
    logger.info("Calculating historical lags, spatial neighbor features, and future targets...")
    grid = grid.sort_values(["zone_id", "hour_timestamp"]).reset_index(drop=True)
    
    # Historical Lags (Strictly past information before prediction timestamp)
    grid["hist_incident_count_1h"] = grid.groupby("zone_id")["incident_count"].shift(1).fillna(0.0)
    grid["hist_incident_count_3h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum()).fillna(0.0)
    grid["hist_incident_count_6h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(1).rolling(6, min_periods=1).sum()).fillna(0.0)
    grid["hist_incident_count_24h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(1).rolling(24, min_periods=1).sum()).fillna(0.0)
    grid["hist_incident_count_7d"] = grid.groupby("zone_id")["incident_count"].shift(168).fillna(0.0)
    grid["hist_incident_count_30d"] = grid.groupby("zone_id")["incident_count"].shift(720).fillna(0.0)
    
    # High-risk percentile calculation at current time t
    grid["zone_risk_percentile"] = grid.groupby("hour_timestamp")["incident_count"].rank(pct=True).fillna(0.0)

    # Spatial Adjacency Neighbor Features (No future leakage)
    import json
    adj_path = "data/interim/spatial_adjacency.json"
    if os.path.exists(adj_path):
        logger.info("Loading spatial adjacency graph for neighbor feature aggregation...")
        with open(adj_path) as f:
            adj_dict = {int(k): v for k, v in json.load(f).items()}
            
        # Create lookup pivot tables indexed by (hour_timestamp, zone_id)
        pivot_inc_1h = grid.pivot(index="hour_timestamp", columns="zone_id", values="hist_incident_count_1h").fillna(0.0)
        pivot_inc_3h = grid.pivot(index="hour_timestamp", columns="zone_id", values="hist_incident_count_3h").fillna(0.0)
        pivot_inc_6h = grid.pivot(index="hour_timestamp", columns="zone_id", values="hist_incident_count_6h").fillna(0.0)
        pivot_inc_24h = grid.pivot(index="hour_timestamp", columns="zone_id", values="hist_incident_count_24h").fillna(0.0)
        pivot_risk = grid.pivot(index="hour_timestamp", columns="zone_id", values="zone_risk_percentile").fillna(0.0)
        
        neigh_1h_series = {}
        neigh_3h_series = {}
        neigh_6h_series = {}
        neigh_24h_series = {}
        neigh_risk_series = {}
        
        for zid in all_zones:
            neighbors = adj_dict.get(zid, [])
            if neighbors:
                neigh_1h_series[zid] = pivot_inc_1h[neighbors].sum(axis=1)
                neigh_3h_series[zid] = pivot_inc_3h[neighbors].sum(axis=1)
                neigh_6h_series[zid] = pivot_inc_6h[neighbors].sum(axis=1)
                neigh_24h_series[zid] = pivot_inc_24h[neighbors].sum(axis=1)
                neigh_risk_series[zid] = pivot_risk[neighbors].mean(axis=1)
            else:
                neigh_1h_series[zid] = pd.Series(0.0, index=pivot_inc_1h.index)
                neigh_3h_series[zid] = pd.Series(0.0, index=pivot_inc_3h.index)
                neigh_6h_series[zid] = pd.Series(0.0, index=pivot_inc_6h.index)
                neigh_24h_series[zid] = pd.Series(0.0, index=pivot_inc_24h.index)
                neigh_risk_series[zid] = pd.Series(0.0, index=pivot_risk.index)
                
        df_n1h = pd.DataFrame(neigh_1h_series).unstack().reset_index()
        df_n1h.columns = ["zone_id", "hour_timestamp", "neighbor_incident_count_1h"]
        
        df_n3h = pd.DataFrame(neigh_3h_series).unstack().reset_index()
        df_n3h.columns = ["zone_id", "hour_timestamp", "neighbor_incident_count_3h"]
        
        df_n6h = pd.DataFrame(neigh_6h_series).unstack().reset_index()
        df_n6h.columns = ["zone_id", "hour_timestamp", "neighbor_incident_count_6h"]
        
        df_n24h = pd.DataFrame(neigh_24h_series).unstack().reset_index()
        df_n24h.columns = ["zone_id", "hour_timestamp", "neighbor_incident_count_24h"]
        
        df_nrisk = pd.DataFrame(neigh_risk_series).unstack().reset_index()
        df_nrisk.columns = ["zone_id", "hour_timestamp", "neighbor_historical_risk"]
        
        grid = pd.merge(grid, df_n1h, on=["zone_id", "hour_timestamp"], how="left")
        grid = pd.merge(grid, df_n3h, on=["zone_id", "hour_timestamp"], how="left")
        grid = pd.merge(grid, df_n6h, on=["zone_id", "hour_timestamp"], how="left")
        grid = pd.merge(grid, df_n24h, on=["zone_id", "hour_timestamp"], how="left")
        grid = pd.merge(grid, df_nrisk, on=["zone_id", "hour_timestamp"], how="left")
    else:
        grid["neighbor_incident_count_1h"] = 0.0
        grid["neighbor_incident_count_3h"] = 0.0
        grid["neighbor_incident_count_6h"] = 0.0
        grid["neighbor_incident_count_24h"] = 0.0
        grid["neighbor_historical_risk"] = 0.0

    # Fill NaNs
    spatial_cols = ["neighbor_incident_count_1h", "neighbor_incident_count_3h", "neighbor_incident_count_6h", "neighbor_incident_count_24h", "neighbor_historical_risk"]
    grid[spatial_cols] = grid[spatial_cols].fillna(0.0)

    # Candidate Future Targets (Multi-Horizon)
    grid["future_incident_count_1h"] = grid.groupby("zone_id")["incident_count"].shift(-1).fillna(0).astype(int)
    grid["future_incident_count_3h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(-3).rolling(3, min_periods=1).sum()).fillna(0).astype(int)
    grid["future_incident_count_6h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(-6).rolling(6, min_periods=1).sum()).fillna(0).astype(int)
    grid["future_incident_count_12h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(-12).rolling(12, min_periods=1).sum()).fillna(0).astype(int)
    grid["future_incident_count_24h"] = grid.groupby("zone_id")["incident_count"].transform(lambda x: x.shift(-24).rolling(24, min_periods=1).sum()).fillna(0).astype(int)
    
    # Baseline default target (1-hour fixed count threshold for database compatibility)
    def classify_risk(count: int) -> int:
        if count == 0:
            return 0
        elif count <= 2:
            return 1
        else:
            return 2
            
    grid["future_high_risk"] = grid["future_incident_count_1h"].apply(classify_risk)
    
    # 10. Load into PostgreSQL via fast bulk insert
    logger.info("Loading feature store into database table zone_hour_features (%d rows)...", len(grid))
    
    # Prepare the dataframe for bulk insert
    insert_df = pd.DataFrame({
        "zone_id": grid["zone_id"].astype(int),
        "hour_timestamp": grid["hour_timestamp"],
        "incident_count": grid["incident_count"].astype(int),
        "severity_score": (grid["incident_count"] * 1.5).astype(float),
        "avg_resolution_hours": grid["avg_resolution_hours"].astype(float),
        "temperature": grid["temperature"].astype(float),
        "precipitation_1h": grid["precipitation_1h"].astype(float),
        "precipitation_6h": grid["precipitation_6h"].astype(float),
        "precipitation_24h": grid["precipitation_24h"].astype(float),
        "wind_speed": grid["wind_speed"].astype(float),
        "extreme_weather_flag": grid["extreme_weather_flag"].astype(bool),
        "pickup_count": grid["pickup_count"].astype(int),
        "dropoff_count": grid["dropoff_count"].astype(int),
        "mobility_density": grid["mobility_density"].astype(float),
        "road_density": grid["road_density"].astype(float),
        "intersection_count": grid["intersection_count"].astype(int),
        "hospital_count": grid["hospital_count"].astype(int),
        "fire_station_count": grid["fire_station_count"].astype(int),
        "hist_incident_count_1h": grid["hist_incident_count_1h"].astype(float),
        "hist_incident_count_3h": grid["hist_incident_count_3h"].astype(float),
        "hist_incident_count_6h": grid["hist_incident_count_6h"].astype(float),
        "hist_incident_count_24h": grid["hist_incident_count_24h"].astype(float),
        "hist_incident_count_7d": grid["hist_incident_count_7d"].astype(float),
        "hist_incident_count_30d": grid["hist_incident_count_30d"].astype(float),
        "neighbor_incident_count_1h": grid["neighbor_incident_count_1h"].astype(float),
        "neighbor_incident_count_3h": grid["neighbor_incident_count_3h"].astype(float),
        "neighbor_incident_count_6h": grid["neighbor_incident_count_6h"].astype(float),
        "neighbor_incident_count_24h": grid["neighbor_incident_count_24h"].astype(float),
        "neighbor_historical_risk": grid["neighbor_historical_risk"].astype(float),
        "zone_risk_percentile": grid["zone_risk_percentile"].astype(float),
        "hour_of_day": grid["hour_of_day"].astype(int),
        "day_of_week": grid["day_of_week"].astype(int),
        "month": grid["month"].astype(int),
        "is_weekend": grid["is_weekend"].astype(bool),
        "is_holiday": grid["is_holiday"].astype(bool),
        "future_incident_count_1h": grid["future_incident_count_1h"].astype(int),
        "future_incident_count_3h": grid["future_incident_count_3h"].astype(int),
        "future_incident_count_6h": grid["future_incident_count_6h"].astype(int),
        "future_incident_count_12h": grid["future_incident_count_12h"].astype(int),
        "future_incident_count_24h": grid["future_incident_count_24h"].astype(int),
        "future_high_risk": grid["future_high_risk"].astype(int),
    })

    # Bulk load using psycopg2 COPY FROM STDIN — fastest possible Postgres bulk insert
    import io
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE zone_hour_features")
            buf = io.StringIO()
            insert_df.to_csv(buf, index=False, header=False)
            buf.seek(0)
            columns = ", ".join(insert_df.columns.tolist())
            cur.copy_expert(
                f"COPY zone_hour_features ({columns}) FROM STDIN WITH (FORMAT CSV)",
                buf,
            )
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    logger.info("Feature engineering pipeline completed successfully! Inserted %d rows.", len(insert_df))

if __name__ == "__main__":
    build_features()
