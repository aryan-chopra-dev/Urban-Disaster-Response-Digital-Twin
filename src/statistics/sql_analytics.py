import pandas as pd
from sqlalchemy import text
from src.data.db import get_session
from src.utils.logger import logger

def query_incident_frequency_by_hour() -> pd.DataFrame:
    """SQL Query: Aggregates incident counts by hour of day (0-23)."""
    sql = """
        SELECT 
            EXTRACT(HOUR FROM created_at) AS hour_of_day,
            COUNT(*) AS total_incidents,
            AVG(resolution_hours) AS avg_resolution_hours
        FROM incidents
        GROUP BY hour_of_day
        ORDER BY hour_of_day;
    """
    with get_session() as session:
        result = session.execute(text(sql)).fetchall()
    return pd.DataFrame(result, columns=["hour_of_day", "total_incidents", "avg_resolution_hours"])

def query_top_complaints_by_borough() -> pd.DataFrame:
    """SQL Query: Top complaint types broken down by NYC borough."""
    sql = """
        SELECT 
            borough,
            incident_type,
            COUNT(*) AS complaint_count
        FROM incidents
        WHERE borough IS NOT NULL
        GROUP BY borough, incident_type
        ORDER BY borough, complaint_count DESC;
    """
    with get_session() as session:
        result = session.execute(text(sql)).fetchall()
    return pd.DataFrame(result, columns=["borough", "incident_type", "complaint_count"])

def query_resolution_percentiles_by_agency() -> pd.DataFrame:
    """SQL Query: Resolution time percentiles (50th, 90th) by managing agency."""
    sql = """
        SELECT 
            agency,
            COUNT(*) AS total_incidents,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY resolution_hours) AS p50_resolution_hours,
            PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY resolution_hours) AS p90_resolution_hours
        FROM incidents
        WHERE resolution_hours IS NOT NULL AND agency IS NOT NULL
        GROUP BY agency
        ORDER BY total_incidents DESC;
    """
    with get_session() as session:
        result = session.execute(text(sql)).fetchall()
    return pd.DataFrame(result, columns=["agency", "total_incidents", "p50_resolution_hours", "p90_resolution_hours"])

def query_weather_vs_incidents_correlation() -> pd.DataFrame:
    """SQL Query: Hourly incident counts matched with weather variables."""
    sql = """
        SELECT 
            zhf.hour_timestamp,
            zhf.temperature,
            zhf.precipitation_1h,
            zhf.wind_speed,
            SUM(zhf.incident_count) AS total_incidents
        FROM zone_hour_features zhf
        GROUP BY zhf.hour_timestamp, zhf.temperature, zhf.precipitation_1h, zhf.wind_speed
        ORDER BY zhf.hour_timestamp;
    """
    with get_session() as session:
        result = session.execute(text(sql)).fetchall()
    return pd.DataFrame(result, columns=["hour_timestamp", "temperature", "precipitation_1h", "wind_speed", "total_incidents"])
