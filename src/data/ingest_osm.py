import geopandas as gpd
from sqlalchemy import text
from shapely.geometry import LineString
from src.data.db import get_session, Road, Zone
from src.utils.logger import logger

def generate_synthetic_roads() -> None:
    """Generates synthetic road network linking adjacent taxi zones."""
    logger.info("Generating synthetic road network linking zones...")
    
    with get_session() as session:
        session.query(Road).delete()
        
        # Query centroids directly using PostGIS SQL
        result = session.execute(text("SELECT zone_id, ST_AsText(ST_Centroid(geometry)) FROM zones")).fetchall()
        if not result:
            logger.error("No zones found to connect. Cannot generate roads.")
            return

        from shapely import wkt as swkt
        zone_centroids = {}
        for zid, wkt in result:
            zone_centroids[zid] = swkt.loads(wkt)
            
        roads_added = 0
        connected_pairs = set()
        
        for z1, c1 in zone_centroids.items():
            distances = []
            for z2, c2 in zone_centroids.items():
                if z1 == z2:
                    continue
                dist = c1.distance(c2)
                distances.append((dist, z2))
            
            distances.sort()
            for dist, z2 in distances[:3]:
                pair = tuple(sorted([z1, z2]))
                if pair in connected_pairs:
                    continue
                connected_pairs.add(pair)
                
                c2 = zone_centroids[z2]
                line = LineString([c1, c2])
                
                road_id = f"r_{z1}_{z2}"
                road_record = Road(
                    road_id=road_id,
                    geometry=f"SRID=4326;{line.wkt}",
                    road_type="primary",
                    length=float(line.length * 111.0), # degree to km
                    one_way=False
                )
                session.add(road_record)
                roads_added += 1
                
        session.flush()
        logger.info("Ingested %d synthetic roads into DB.", roads_added)

def ingest_osm() -> None:
    """Ingests road network data into the database."""
    generate_synthetic_roads()

if __name__ == "__main__":
    ingest_osm()
