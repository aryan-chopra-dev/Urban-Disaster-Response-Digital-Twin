import os
import requests
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from src.data.db import get_session, Zone, init_db
from src.utils.logger import logger

import json
import os
import requests
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from src.data.db import get_session, Zone, init_db
from src.utils.logger import logger

def ingest_taxi_zones() -> None:
    """Fetches NYC Taxi Zones GeoJSON and loads all 263 official zones into PostgreSQL/PostGIS."""
    url = "https://grantmlong.com/data/taxi_zones.geojson"
    logger.info("Initializing database tables...")
    init_db(reset=True)
    
    logger.info("Fetching all official NYC Taxi Zones from public TLC dataset...")
    try:
        # Load GeoJSON from TLC dataset
        gdf = gpd.read_file(url)
        # Fix invalid geometries
        gdf["geometry"] = gdf["geometry"].make_valid()
        # Dissolve by location_id to combine multipart polygons and prevent duplicate primary key errors
        gdf = gdf.dissolve(by="location_id").reset_index()
        logger.info("Successfully fetched and dissolved %d official taxi zones.", len(gdf))
    except Exception as e:
        logger.error("Failed to download taxi zones GeoJSON: %s.", str(e))
        raise e

    # Standardize CRS to EPSG:4326
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    # Calculate spatial adjacency (polygon touches & small buffer intersection for topology tolerance)
    logger.info("Calculating spatial polygon adjacency across all %d zones...", len(gdf))
    adjacency = {}
    
    # Reproject to planar CRS for buffer tolerance (EPSG:2263 - NY Long Island ft)
    gdf_planar = gdf.to_crs(epsg=2263)
    
    for i, row_i in gdf_planar.iterrows():
        zid_i = int(row_i["location_id"])
        geom_i = row_i.geometry
        buffer_i = geom_i.buffer(100) # 100 feet tolerance buffer
        
        neighbors = []
        for j, row_j in gdf_planar.iterrows():
            zid_j = int(row_j["location_id"])
            if zid_i == zid_j:
                continue
            geom_j = row_j.geometry
            if geom_i.touches(geom_j) or buffer_i.intersects(geom_j):
                neighbors.append(zid_j)
                
        adjacency[zid_i] = sorted(neighbors)

    # Spatial Adjacency Validation Stats
    neighbor_counts = [len(n) for n in adjacency.values()]
    isolated_zones = [zid for zid, n in adjacency.items() if len(n) == 0]
    
    logger.info("Spatial Adjacency Stats (263 Zones):")
    logger.info("  Min Neighbors : %d", min(neighbor_counts))
    logger.info("  Max Neighbors : %d", max(neighbor_counts))
    logger.info("  Avg Neighbors : %.2f", sum(neighbor_counts) / len(neighbor_counts))
    logger.info("  Isolated Zones: %d (%s)", len(isolated_zones), isolated_zones)
    
    # Save spatial adjacency dictionary to disk
    os.makedirs("data/interim", exist_ok=True)
    adj_path = "data/interim/spatial_adjacency.json"
    with open(adj_path, "w") as f:
        json.dump({str(k): v for k, v in adjacency.items()}, f, indent=2)
    logger.info("Saved spatial adjacency graph to %s", adj_path)

    # Ingest all zones into the database
    with get_session() as session:
        session.query(Zone).delete()
        
        for idx, row in gdf.iterrows():
            geom = row.geometry
            if isinstance(geom, Polygon):
                geom = MultiPolygon([geom])
                
            zone_id = int(row["location_id"])
            
            zone_obj = Zone(
                zone_id=zone_id,
                geometry=f"SRID=4326;{geom.wkt}",
                population=10000.0,
                area=float(row.get("shape_area", 0.0))
            )
            session.add(zone_obj)
        
        session.flush()
        logger.info("Ingested %d official taxi zones into PostGIS database.", len(gdf))

if __name__ == "__main__":
    ingest_taxi_zones()

