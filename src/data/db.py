import os
from contextlib import contextmanager
from typing import Generator
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, ForeignKey, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from geoalchemy2 import Geometry
from src.utils.config import get_config

cfg = get_config()

# Database connection URL
DB_URL = f"postgresql://{cfg.db.user}:{cfg.db.password}@{cfg.db.host}:{cfg.db.port}/{cfg.db.database}"

engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Zone(Base):
    __tablename__ = "zones"
    zone_id = Column(Integer, primary_key=True)
    geometry = Column(Geometry("MULTIPOLYGON", srid=4326), nullable=True)
    population = Column(Float, default=0.0)
    area = Column(Float, default=0.0)

class Incident(Base):
    __tablename__ = "incidents"
    incident_id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime(timezone=True), nullable=False)
    closed_at = Column(DateTime(timezone=True), nullable=True)
    incident_type = Column(String(100), nullable=True)
    descriptor = Column(String(500), nullable=True)
    location_type = Column(String(200), nullable=True)
    agency = Column(String(50), nullable=True)
    borough = Column(String(50), nullable=True)
    zip_code = Column(String(20), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    geometry = Column(Geometry("POINT", srid=4326), nullable=True)
    resolution_hours = Column(Float, nullable=True)

class Weather(Base):
    __tablename__ = "weather"
    timestamp = Column(DateTime(timezone=True), primary_key=True)
    station_id = Column(String(20), primary_key=True)
    temperature = Column(Float, nullable=True)
    precipitation = Column(Float, nullable=True)
    wind_speed = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    visibility = Column(Float, nullable=True)

class Mobility(Base):
    __tablename__ = "mobility"
    timestamp = Column(DateTime(timezone=True), primary_key=True)
    zone_id = Column(Integer, ForeignKey("zones.zone_id"), primary_key=True)
    pickup_count = Column(Integer, default=0)
    dropoff_count = Column(Integer, default=0)
    avg_trip_distance = Column(Float, default=0.0)
    avg_trip_duration = Column(Float, default=0.0)
    mobility_density = Column(Float, default=0.0)

class Road(Base):
    __tablename__ = "roads"
    road_id = Column(String(100), primary_key=True)
    geometry = Column(Geometry("LINESTRING", srid=4326), nullable=False)
    road_type = Column(String(50), nullable=True)
    length = Column(Float, nullable=True)
    one_way = Column(Boolean, default=False)

class Prediction(Base):
    __tablename__ = "predictions"
    prediction_id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False)
    model_version = Column(String(20), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    zone_id = Column(Integer, nullable=False)
    prediction = Column(Float, nullable=False)
    probability = Column(Float, nullable=True)

class ZoneHourFeatures(Base):
    __tablename__ = "zone_hour_features"
    zone_id = Column(Integer, ForeignKey("zones.zone_id"), primary_key=True)
    hour_timestamp = Column(DateTime(timezone=True), primary_key=True)
    incident_count = Column(Integer, default=0)
    severity_score = Column(Float, default=0.0)
    avg_resolution_hours = Column(Float, default=0.0)
    temperature = Column(Float, default=0.0)
    precipitation_1h = Column(Float, default=0.0)
    precipitation_6h = Column(Float, default=0.0)
    precipitation_24h = Column(Float, default=0.0)
    wind_speed = Column(Float, default=0.0)
    extreme_weather_flag = Column(Boolean, default=False)
    pickup_count = Column(Integer, default=0)
    dropoff_count = Column(Integer, default=0)
    mobility_density = Column(Float, default=0.0)
    road_density = Column(Float, default=0.0)
    intersection_count = Column(Integer, default=0)
    hospital_count = Column(Integer, default=0)
    fire_station_count = Column(Integer, default=0)
    hist_incident_count_1h = Column(Float, default=0.0)
    hist_incident_count_3h = Column(Float, default=0.0)
    hist_incident_count_6h = Column(Float, default=0.0)
    hist_incident_count_24h = Column(Float, default=0.0)
    hist_incident_count_7d = Column(Float, default=0.0)
    hist_incident_count_30d = Column(Float, default=0.0)
    neighbor_incident_count_1h = Column(Float, default=0.0)
    neighbor_incident_count_3h = Column(Float, default=0.0)
    neighbor_incident_count_6h = Column(Float, default=0.0)
    neighbor_incident_count_24h = Column(Float, default=0.0)
    neighbor_historical_risk = Column(Float, default=0.0)
    zone_risk_percentile = Column(Float, default=0.0)
    hour_of_day = Column(Integer, nullable=False)
    day_of_week = Column(Integer, nullable=False)
    month = Column(Integer, nullable=False)
    is_weekend = Column(Boolean, default=False)
    is_holiday = Column(Boolean, default=False)
    future_incident_count_1h = Column(Integer, nullable=True)
    future_incident_count_3h = Column(Integer, nullable=True)
    future_incident_count_6h = Column(Integer, nullable=True)
    future_incident_count_12h = Column(Integer, nullable=True)
    future_incident_count_24h = Column(Integer, nullable=True)
    future_high_risk = Column(Integer, nullable=True)

def init_db(reset: bool = False) -> None:
    """Initializes schema and tables in the database."""
    if reset:
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Provides a transactional scope around a series of operations."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
