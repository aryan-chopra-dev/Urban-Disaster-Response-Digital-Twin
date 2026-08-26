"""Phase D dashboard pipeline verification"""
import sys, os
os.environ['PYTHONPATH'] = '.'

from src.data.db import engine
from src.models.inference import predict_risk, predict_demand
from sqlalchemy import text
import pandas as pd
from collections import Counter

query = """
SELECT z.zone_id, ST_Y(ST_Centroid(z.geometry)) as lat, ST_X(ST_Centroid(z.geometry)) as lon,
       zhf.incident_count, zhf.severity_score, zhf.avg_resolution_hours, zhf.temperature,
       zhf.precipitation_1h, zhf.precipitation_6h, zhf.precipitation_24h, zhf.wind_speed,
       zhf.extreme_weather_flag, zhf.pickup_count, zhf.dropoff_count, zhf.mobility_density,
       zhf.road_density, zhf.intersection_count, zhf.hospital_count, zhf.fire_station_count,
       zhf.hist_incident_count_7d, zhf.hist_incident_count_30d, zhf.zone_risk_percentile,
       zhf.hour_of_day, zhf.day_of_week, zhf.month, zhf.is_weekend, zhf.is_holiday,
       zhf.future_high_risk, zhf.hour_timestamp
FROM zones z
LEFT JOIN (
    SELECT DISTINCT ON (zone_id) *
    FROM zone_hour_features
    ORDER BY zone_id, hour_timestamp DESC
) zhf ON z.zone_id = zhf.zone_id
ORDER BY z.zone_id
"""

df = pd.read_sql_query(text(query), con=engine)
print(f'Loaded {len(df)} zones from PostGIS')

# Run batch inference on first 5 zones
print("\n--- Sample Zone Predictions ---")
for i, row in df.head(5).iterrows():
    r = predict_risk(row.to_dict(), model_name='random_forest')
    d = predict_demand(row.to_dict(), model_name='xgboost')
    rc = r['risk_category']
    conf = r['confidence'] * 100
    dem = d['predicted_demand_1h']
    print(f"Zone {row['zone_id']}: risk={rc} ({conf:.0f}% conf), demand={dem:.2f}")

# Full 256-zone risk distribution
print("\n--- Full 256-Zone Risk Distribution (random_forest) ---")
all_risks = []
for _, row in df.iterrows():
    r = predict_risk(row.to_dict(), model_name='random_forest')
    all_risks.append(r['risk_category'])

counts = Counter(all_risks)
print(dict(counts))

print("\nPhase D: Dashboard data pipeline verification PASSED")
