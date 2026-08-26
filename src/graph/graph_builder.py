import networkx as nx
import pandas as pd
import numpy as np
from sqlalchemy import text
from src.data.db import get_session
from src.utils.logger import logger

def build_nyc_graph() -> nx.MultiDiGraph:
    """Builds the city road network multi-digraph from PostgreSQL database."""
    logger.info("Constructing city road network graph from database...")
    G = nx.MultiDiGraph()
    
    with get_session() as session:
        # Load roads
        roads = session.execute(text("SELECT road_id, ST_AsText(geometry), road_type, length, one_way FROM roads")).fetchall()
        # Load zones
        zones = session.execute(text("SELECT zone_id, population, area, ST_AsText(ST_Centroid(geometry)) FROM zones")).fetchall()

    # Add zone nodes
    for zid, pop, area, centroid_wkt in zones:
        G.add_node(
            f"zone_{zid}",
            node_type="zone",
            zone_id=zid,
            population=pop or 10000.0,
            area=area or 1.0,
            risk_score=0.0
        )

    # Add road edges connecting zone nodes
    for rid, geom_wkt, rtype, length, oneway in roads:
        # Parse road ID r_z1_z2 or osm_u_v_k
        parts = rid.split("_")
        if len(parts) >= 3 and parts[0] == "r":
            u, v = f"zone_{parts[1]}", f"zone_{parts[2]}"
        else:
            # Fallback to random node connection if osm format
            u, v = f"zone_{np.random.randint(1, max(1, len(zones)))}", f"zone_{np.random.randint(1, max(1, len(zones)))}"

        if G.has_node(u) and G.has_node(v):
            dist = length or 1.0
            travel_time = dist / 0.5 # 30 km/h baseline speed
            G.add_edge(
                u, v,
                key=rid,
                road_id=rid,
                distance=dist,
                estimated_travel_time=travel_time,
                road_type=rtype or "primary",
                congestion=1.0,
                blocked=False
            )
            if not oneway:
                G.add_edge(
                    v, u,
                    key=f"{rid}_rev",
                    road_id=f"{rid}_rev",
                    distance=dist,
                    estimated_travel_time=travel_time,
                    road_type=rtype or "primary",
                    congestion=1.0,
                    blocked=False
                )

    logger.info("Graph constructed with %d nodes and %d edges.", G.number_of_nodes(), G.number_of_edges())
    return G

def update_node_features(G: nx.MultiDiGraph, features_dict: dict) -> nx.MultiDiGraph:
    """Updates dynamic node features (e.g. incident count, weather, mobility)."""
    for node, attrs in G.nodes(data=True):
        zid = attrs.get("zone_id")
        if zid in features_dict:
            for k, v in features_dict[zid].items():
                G.nodes[node][k] = v
    return G
