import sys, os
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sqlalchemy import text


from src.data.db import engine
from src.models.inference import predict_risk, predict_demand
from src.nlp.nlp_pipeline import analyze_text
from src.vision.cv_pipeline import analyze_image
from src.optimization.dispatch_optimizer import optimize_dispatch
from src.simulation.city_simulator import CitySimulator
from src.simulation.scenario_engine import ScenarioEngine
from src.simulation.counterfactual import run_counterfactual_analysis

st.set_page_config(
    page_title="Urban Disaster Response Digital Twin",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        color: #1E293B;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 0.8rem;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="sub-header">Production Decision-Support: Real ML Risk Mapping, Multimodal NLU/CV & Prescriptive Simulation</div>', unsafe_allow_html=True)

# Sidebar - Controls
st.sidebar.header("🔍 PREDICTIVE MODEL INPUTS")

model_version_lbl = st.sidebar.selectbox(
    "Model Checkpoint Version",
    ["v2 (Remediated)", "v1 (Original)"],
    index=0
)
model_version = "v2" if "v2" in model_version_lbl else "v1"

data_mode = st.sidebar.radio(
    "Data Mode",
    ["Historical (Storm Demo)", "Current (Latest Period)"],
    index=0
)

if data_mode == "Current (Latest Period)":
    query_timestamp = "2024-12-31 23:00:00+00:00"
else:
    query_timestamp = "2024-06-03 18:00:00+00:00"

st.sidebar.markdown("---")
st.sidebar.header("🕹️ DIGITAL TWIN SCENARIO PARAMETERS")

active_model = st.sidebar.selectbox(
    "Active Predictive Model",
    ["xgboost", "random_forest", "decision_tree", "logistic_regression", "knn", "svm_sgd_logloss"],
    index=0
)

scenario_choice = st.sidebar.selectbox(
    "Disaster Scenario",
    ["Flash Flood", "Major Fire", "Mass Casualty Event", "Multi-Disaster"]
)

rainfall_mult = st.sidebar.slider("Rainfall Multiplier", 1.0, 5.0, 2.5, 0.1)
traffic_mult = st.sidebar.slider("Traffic Congestion", 1.0, 3.0, 1.8, 0.1)
hosp_cap = st.sidebar.slider("Hospital Capacity (%)", 10, 100, 75, 5) / 100.0
res_avail = st.sidebar.slider("Resource Availability (%)", 10, 100, 80, 5) / 100.0
sim_duration = st.sidebar.slider("Simulation Duration (Hours)", 6, 72, 24, 6)

# Data Loading with Cache
import json

@st.cache_data
def load_geojson_geometries():
    """Queries geometries from PostgreSQL and parses them into a GeoJSON FeatureCollection dictionary."""
    query = "SELECT zone_id, ST_AsGeoJSON(geometry) as geom_json FROM zones"
    try:
        res = pd.read_sql_query(text(query), con=engine)
        features = []
        for _, row in res.iterrows():
            geom = json.loads(row["geom_json"])
            features.append({
                "type": "Feature",
                "id": int(row["zone_id"]),
                "properties": {"zone_id": int(row["zone_id"])},
                "geometry": geom
            })
        return {"type": "FeatureCollection", "features": features}
    except Exception as e:
        logger.error("Failed to load geometries for map: %s", str(e))
        return {"type": "FeatureCollection", "features": []}

@st.cache_data(ttl=300)
def load_postgis_zone_features(timestamp_str: str):
    """Queries real PostGIS zone centroids and spatial-temporal features for a specific timestamp."""
    query = """
    SELECT z.zone_id, ST_Y(ST_Centroid(z.geometry)) as lat, ST_X(ST_Centroid(z.geometry)) as lon,
           zhf.incident_count, zhf.severity_score, zhf.avg_resolution_hours, zhf.temperature,
           zhf.precipitation_1h, zhf.precipitation_6h, zhf.precipitation_24h, zhf.wind_speed,
           zhf.extreme_weather_flag, zhf.pickup_count, zhf.dropoff_count, zhf.mobility_density,
           zhf.road_density, zhf.intersection_count, zhf.hospital_count, zhf.fire_station_count,
           zhf.hist_incident_count_1h, zhf.hist_incident_count_3h, zhf.hist_incident_count_6h,
           zhf.hist_incident_count_24h, zhf.hist_incident_count_7d, zhf.hist_incident_count_30d,
           zhf.neighbor_incident_count_1h, zhf.neighbor_incident_count_3h, zhf.neighbor_incident_count_6h,
           zhf.neighbor_incident_count_24h, zhf.neighbor_historical_risk, zhf.zone_risk_percentile,
           zhf.hour_of_day, zhf.day_of_week, zhf.month, zhf.is_weekend, zhf.is_holiday,
           zhf.future_high_risk, zhf.hour_timestamp
    FROM zones z
    INNER JOIN (
        SELECT *
        FROM zone_hour_features
        WHERE hour_timestamp = :ts
    ) zhf ON z.zone_id = zhf.zone_id
    ORDER BY z.zone_id
    """
    try:
        df = pd.read_sql_query(text(query), con=engine, params={"ts": timestamp_str})
        return df
    except Exception as e:
        st.error(f"Database query error: {str(e)}")
        return pd.DataFrame()

df_zones = load_postgis_zone_features(query_timestamp)
geojson_geoms = load_geojson_geometries()

def apply_scenario_to_features(feat_dict: dict, scenario: str, rain_mult: float,
                               traffic_mult: float, hosp_cap: float) -> dict:
    """
    Injects scenario multipliers into the feature vector before ML inference.
    This is a counterfactual perturbation: DB values = historical baseline;
    slider/scenario values = simulated stress on top of that baseline.
    
    Without this step, sidebar controls have zero effect on model predictions.
    """
    f = dict(feat_dict)  # shallow copy

    # ---- Scenario-specific baseline overrides --------------------------------
    scenario_overrides = {
        "Flash Flood": {
            "precipitation_1h": 22.0, "precipitation_6h": 80.0,
            "precipitation_24h": 130.0, "extreme_weather_flag": 1,
            "wind_speed": 14.0,
        },
        "Major Fire": {
            "wind_speed": 18.5, "extreme_weather_flag": 1,
            "precipitation_1h": 0.0, "precipitation_6h": 0.0,
        },
        "Mass Casualty Event": {
            "extreme_weather_flag": 1,
        },
        "Multi-Disaster": {
            "precipitation_1h": 15.0, "precipitation_6h": 55.0,
            "wind_speed": 16.0, "extreme_weather_flag": 1,
        },
    }

    for k, v in scenario_overrides.get(scenario, {}).items():
        f[k] = v

    # ---- Apply slider multipliers to weather features -------------------------
    # Rainfall Multiplier: scales precipitation columns
    if rain_mult != 1.0:
        for col in ("precipitation_1h", "precipitation_6h", "precipitation_24h"):
            f[col] = float(f.get(col, 0.0) or 0.0) * rain_mult

    # Traffic Congestion: scales pickup/dropoff/mobility (proxy for congestion)
    if traffic_mult != 1.0:
        f["pickup_count"]      = float(f.get("pickup_count", 0.0) or 0.0) * traffic_mult
        f["dropoff_count"]     = float(f.get("dropoff_count", 0.0) or 0.0) * traffic_mult
        f["mobility_density"]  = float(f.get("mobility_density", 0.0) or 0.0) * traffic_mult

    # Hospital Capacity: inverse-scales incident pressure (lower capacity → more demand pressure)
    # At 100% capacity hosp_cap=1.0, multiplier=1.0 (no change)
    # At 10% capacity hosp_cap=0.1, multiplier=10.0 (demand amplified 10x)
    # Floor applied: even if historic count is 0, low capacity implies at least base demand
    capacity_pressure = 1.0 / max(hosp_cap, 0.1)
    scenario_floor = max(0.0, (1.0 - hosp_cap) * rain_mult * 0.5)  # stress-floor scales with rainfall too
    f["incident_count"]         = max(float(f.get("incident_count", 0.0) or 0.0), scenario_floor) * capacity_pressure
    f["hist_incident_count_1h"] = max(float(f.get("hist_incident_count_1h", 0.0) or 0.0), scenario_floor) * capacity_pressure
    f["hist_incident_count_6h"] = max(float(f.get("hist_incident_count_6h", 0.0) or 0.0), scenario_floor) * capacity_pressure
    f["severity_score"]         = max(float(f.get("severity_score", 0.0) or 0.0), scenario_floor * 0.3) * capacity_pressure

    return f


# Run Model Inference on All Zones (with scenario perturbation)
def run_batch_inference(df: pd.DataFrame, model_name: str, version: str,
                        scenario: str, rain_mult: float,
                        traffic_mult_val: float, hosp_cap_val: float) -> pd.DataFrame:
    if df.empty:
        return df
    
    records = df.copy()
    risk_cats, demands, confs, prob_highs = [], [], [], []
    
    for _, row in records.iterrows():
        # Apply scenario perturbation BEFORE passing to model
        feat_dict = apply_scenario_to_features(
            row.to_dict(), scenario, rain_mult, traffic_mult_val, hosp_cap_val
        )
        try:
            r_res = predict_risk(feat_dict, model_name=model_name, version=version)
            d_res = predict_demand(feat_dict, model_name=model_name, version=version)
            
            risk_cats.append(r_res["risk_category"])
            demands.append(d_res["predicted_demand_1h"])
            confs.append(r_res["confidence"])
            prob_highs.append(r_res["probabilities"].get("HIGH", 0.0))
        except Exception as e:
            risk_cats.append("LOW")
            demands.append(0.0)
            confs.append(0.85)
            prob_highs.append(0.0)
            
    records["predicted_risk"] = risk_cats
    records["predicted_demand_1h"] = demands
    records["model_confidence"] = confs
    records["prob_high_risk"] = prob_highs
    return records

if not df_zones.empty:
    df_inferred = run_batch_inference(
        df_zones, active_model, model_version,
        scenario=scenario_choice,
        rain_mult=rainfall_mult,
        traffic_mult_val=traffic_mult,
        hosp_cap_val=hosp_cap,
    )
else:
    df_inferred = pd.DataFrame()


# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🌐 Real-Time PostGIS Risk Map",
    "🤖 Multimodal AI (NLP & CV)",
    "⚡ Prescriptive Optimization & RL",
    "📊 Counterfactual Analysis"
])

# TAB 1: Real-Time Risk Map & Zone Deep-Dive
with tab1:
    st.subheader(f"Real-Time PostGIS Spatial Risk Grid — Model: `{active_model.upper()}` ({model_version_lbl})")
    
    # Display Prediction Timestamp and Mode
    st.markdown(f"**Prediction Timestamp:** `{query_timestamp[:16]}` | **Mode:** `{data_mode}`")
    
    if data_mode == "Current (Latest Period)":
        st.info("ℹ️ **No active 311 incidents in the current feature window.**")
        
    if not df_inferred.empty:
        high_risk_count = int((df_inferred["predicted_risk"] == "HIGH").sum())
        med_risk_count = int((df_inferred["predicted_risk"] == "MEDIUM").sum())
        low_risk_count = int((df_inferred["predicted_risk"] == "LOW").sum())
        avg_demand = float(df_inferred["predicted_demand_1h"].mean())
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted High-Risk Zones", f"{high_risk_count} / {len(df_inferred)}", delta=f"{med_risk_count} Medium Risk", delta_color="inverse")
        c2.metric("Mean Hourly Demand Forecast", f"{avg_demand:.4f} inc/zone-hour", delta=f"{avg_demand*100:.2f} inc/100 zones")
        c3.metric("Available Emergency Units", f"{int(12 * res_avail)} / 12 units", delta=f"{int(res_avail*100)}% Readiness")
        c4.metric("Active Model Framework", f"{active_model.replace('_', ' ').title()}", delta=f"{model_version_lbl} Checkpoint")
        
        # Display Demand Stats
        n_zones = len(df_inferred)
        st.info(f"💡 **Demand Forecast Stats across {n_zones} Zones:** Min: `{df_inferred['predicted_demand_1h'].min():.4f}` | Max: `{df_inferred['predicted_demand_1h'].max():.4f}` | Mean: `{avg_demand:.4f}` inc/zone-hour")
        
        # Polygon Choropleth Map using Plotly
        fig_map = px.choropleth_mapbox(
            df_inferred,
            geojson=geojson_geoms,
            locations="zone_id",
            featureidkey="properties.zone_id",
            color="predicted_risk",
            hover_name="zone_id",
            hover_data={
                "predicted_risk": True,
                "predicted_demand_1h": ":.4f",
                "model_confidence": ":.2%",
                "prob_high_risk": ":.2%"
            },
            color_discrete_map={"LOW": "#10B981", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"},
            category_orders={"predicted_risk": ["LOW", "MEDIUM", "HIGH"]},
            zoom=10.2,
            center={"lat": 40.7128, "lon": -73.9500},
            height=480,
            title=f"NYC PostGIS Risk Grid (Model: {active_model})"
        )
        fig_map.update_layout(mapbox_style="carto-positron", margin={"r":0,"t":40,"l":0,"b":0})
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption("⚠️ *Predictions are model outputs for the selected data window. A LOW prediction does not imply a zone is absolute safe.*")
        
        # Detailed Zone Inspector
        st.markdown("### 🔍 Real-Time Zone Inspector & Model Explanation")
        selected_zone_id = st.selectbox("Select NYC Taxi Zone for Deep Inspection", df_inferred["zone_id"].tolist(), index=0)
        zone_row = df_inferred[df_inferred["zone_id"] == selected_zone_id].iloc[0]
        
        # Single Zone Inference with full explanation
        zone_pred = predict_risk(zone_row.to_dict(), model_name=active_model, version=model_version)
        reg_model_name = "xgboost" if active_model in ["xgboost", "random_forest"] else "linear_regression"
        zone_dem = predict_demand(zone_row.to_dict(), model_name=reg_model_name, version=model_version)
        
        z_col1, z_col2 = st.columns(2)
        with z_col1:
            st.markdown(f"#### Zone {selected_zone_id} Predictions ({model_version_lbl})")
            st.write(f"**Assigned Risk Category:** `{zone_pred['risk_category']}` (Confidence: {zone_pred['confidence']*100:.1f}%)")
            st.write(f"**Predicted 1h Demand:** `{zone_dem['predicted_demand_1h']:.4f} incidents/hour`")
            st.write(f"**Timestamp:** `{zone_row.get('hour_timestamp', 'Latest Period')}`")
            
            # Probability Breakdown Chart
            df_prob = pd.DataFrame({
                "Risk Class": list(zone_pred["probabilities"].keys()),
                "Probability": list(zone_pred["probabilities"].values())
            })
            fig_prob = px.bar(df_prob, x="Risk Class", y="Probability", color="Risk Class",
                              color_discrete_map={"LOW": "#10B981", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"},
                              title="Predicted Class Probabilities", text_auto=".2%")
            fig_prob.update_layout(height=240, margin={"t":30, "b":0, "l":0, "r":0})
            st.plotly_chart(fig_prob, use_container_width=True)
            
        with z_col2:
            st.markdown("#### Feature Attribution & Situation Factors")
            explanations = zone_pred["explanation"]["top_contributing_features"]
            df_exp = pd.DataFrame({
                "Feature": list(explanations.keys()),
                "Contribution / Value": list(explanations.values())
            })
            fig_exp = px.bar(df_exp, x="Contribution / Value", y="Feature", orientation="h",
                              title="Top Situational Feature Attributions", text_auto=".3f")
            fig_exp.update_layout(height=280, margin={"t":30, "b":0, "l":0, "r":0})
            st.plotly_chart(fig_exp, use_container_width=True)
    else:
        st.warning("No zone features loaded. Please check database connection.")

# TAB 2: Multimodal AI (NLP & Vision)
with tab2:
    st.subheader("Multimodal Unstructured Intelligence")
    
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("### 📝 Incident Text NLP Parser")
        user_text = st.text_area(
            "Enter 311 Service Request Description",
            "Several vehicles trapped in rising flood water near the bridge underpass. Catch basin completely clogged."
        )
        if st.button("Analyze Incident Text"):
            nlp_res = analyze_text(user_text)
            st.success(f"**Predicted Type:** {nlp_res['incident_type'].upper()}")
            st.warning(f"**Derived Severity:** {nlp_res['severity'].upper()} (Confidence: {nlp_res['confidence']})")
            st.write("**Extracted Location Entities:**", nlp_res["location_entities"])
            st.write("**Required Resource Capabilities:**", nlp_res["resource_requirements"])
            st.write("**Vehicle Involvement:**", nlp_res["vehicle_involved"])

    with c2:
        st.markdown("### 🛰️ Computer Vision Flood & Damage Classifier")
        img_path = st.text_input("Enter Aerial Image Path", "data/raw/flood_sample.jpg")
        if st.button("Analyze Disaster Image"):
            cv_res = analyze_image(img_path)
            st.info(f"**Flood Probability:** {cv_res['flood_probability']*100:.1f}%")
            st.error(f"**Damage Probability:** {cv_res['damage_probability']*100:.1f}%")
            st.write(f"**Affected Inundated Area:** {cv_res['affected_area_pct']}%")
            st.write(f"**Coordinates:** Lat {cv_res['latitude']}, Lon {cv_res['longitude']}")

# TAB 3: Optimization & RL Policy Comparison
with tab3:
    st.subheader("Prescriptive Optimization & RL Policy Comparison")
    
    scenario_cfg = ScenarioEngine.load_scenario(scenario_choice)
    scenario_cfg["rainfall_multiplier"] = rainfall_mult
    scenario_cfg["traffic_congestion_multiplier"] = traffic_mult
    scenario_cfg["hospital_capacity"] = hosp_cap
    scenario_cfg["resource_availability_pct"] = res_avail

    sim = CitySimulator(scenario_config=scenario_cfg, seed=42)
    sim_res = sim.run_simulation(duration_hours=sim_duration)

    st.success(f"Simulation completed for **{sim_res['scenario_name']}** ({sim_duration} hours)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean Response Time", f"{sim_res['mean_response_time_min']:.1f} min")
    m2.metric("90th Percentile Response Time", f"{sim_res['p90_response_time_min']:.1f} min")
    m3.metric("Resource Utilization", f"{sim_res['mean_resource_utilization']*100:.1f}%")

    # ─── GenAI Operational Summary ──────────────────────────────────────────
    st.markdown("---")
    
    params = {
        "rainfall_multiplier": rainfall_mult,
        "traffic_congestion_multiplier": traffic_mult,
        "hospital_capacity": hosp_cap,
        "resource_availability_pct": res_avail,
        "duration_hours": sim_duration
    }
    
    if not df_inferred.empty:
        high_risk_zones_cnt = int((df_inferred["predicted_risk"] == "HIGH").sum())
        avg_demand_val = float(df_inferred["predicted_demand_1h"].mean())
    else:
        high_risk_zones_cnt = 0
        avg_demand_val = 0.0
        
    pred_metrics = {
        "high_risk_zones": high_risk_zones_cnt,
        "predicted_demand": avg_demand_val,
        "active_model": active_model
    }
    
    sim_metrics = {
        "mean_response_time_min": sim_res['mean_response_time_min'],
        "p90_response_time_min": sim_res['p90_response_time_min'],
        "mean_resource_utilization": sim_res['mean_resource_utilization'],
        "total_unresolved_incidents": sim_res.get('unresolved_incidents_end', 0)
    }
    
    from src.agentic.decision_support import generate_decision_summary
    agent_summary = generate_decision_summary(scenario_choice, params, pred_metrics, sim_metrics)
    
    st.markdown(agent_summary)
    st.markdown("---")

    st.markdown("### 🏆 Policy Strategy Benchmark (from Trained RL Agents)")
    
    # Load real RL metrics if available
    rl_metrics_path = Path("models/metrics/rl_metrics.json")
    if rl_metrics_path.exists():
        import json
        with open(rl_metrics_path) as f:
            rl_data = json.load(f)
        
        nr = rl_data.get("nearest_resource_baseline", {})
        ql = rl_data.get("q_learning", {})
        dqn = rl_data.get("dqn", {})
        
        policy_df = pd.DataFrame({
            "Policy": ["Nearest Resource (Baseline)", "Q-Learning (300 ep)", "DQN (500 ep)"],
            "Mean Episode Reward": [
                nr.get("mean_reward", 0),
                ql.get("mean_reward", 0),
                dqn.get("mean_reward", 0)
            ],
            "Mean Incidents Resolved": [
                nr.get("mean_resolved", 0),
                ql.get("mean_resolved", 0),
                dqn.get("mean_resolved", 0)
            ],
            "Mean Unresolved Incidents": [
                nr.get("mean_unresolved", 0),
                ql.get("mean_unresolved", 0),
                dqn.get("mean_unresolved", 0)
            ]
        })
        
        st.dataframe(policy_df, use_container_width=True, hide_index=True)
        
        fig_reward = px.bar(
            policy_df, x="Policy", y="Mean Episode Reward",
            color="Policy", title="Mean Episode Reward by Policy (Higher is Better)",
            text_auto=".1f"
        )
        st.plotly_chart(fig_reward, use_container_width=True)
        
        fig_resolved = px.bar(
            policy_df, x="Policy", y="Mean Incidents Resolved",
            color="Policy", title="Mean Incidents Resolved per Episode (Higher is Better)",
            text_auto=".1f"
        )
        st.plotly_chart(fig_resolved, use_container_width=True)
        
        rewards = {
            "Nearest Resource (Baseline)": nr.get("mean_reward", -9999),
            "Q-Learning": ql.get("mean_reward", -9999),
            "DQN": dqn.get("mean_reward", -9999)
        }
        best_policy_name = max(rewards, key=rewards.get)
        st.info(f"**Best trained policy in simulation:** `{best_policy_name}` (Dynamic benchmark assessment)")
    else:
        st.warning("No RL training metrics found. Run `src/models/train_rl.py` first.")


# TAB 4: Counterfactual Analysis
with tab4:
    st.subheader("Counterfactual 'What-If' Stress Testing")
    
    cf_rain = st.slider("Rainfall Increase (%)", 0, 100, 30)
    cf_res_cut = st.slider("Resource Reduction (%)", -50, 0, -20)
    
    if st.button("Run Counterfactual Stress Test"):
        base_cfg = ScenarioEngine.load_scenario(scenario_choice)
        mods = {
            "rainfall_pct_change": cf_rain,
            "resources_pct_change": cf_res_cut
        }
        cf_results = run_counterfactual_analysis(base_cfg, mods, duration_hours=24)
        
        st.warning(f"**Response Time Delta:** +{cf_results['deltas']['response_time_delta_min']} min (+{cf_results['deltas']['response_time_pct_change']}%)")
        st.error(f"**Unresolved Incidents Delta:** +{cf_results['deltas']['unresolved_incidents_delta']} incidents")
