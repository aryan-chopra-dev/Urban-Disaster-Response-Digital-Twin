# Urban Disaster Response Digital Twin
## PRD Part III — Prescriptive Intelligence, Reinforcement Learning & Digital Twin

**Version:** 2.0  
**Status:** Implementation-ready  
**Focus:** Optimization, reinforcement learning, simulation and decision support

## Scope

Part III turns predictions and multimodal intelligence into prescriptive decisions.

> Given what we know and what is likely to happen, what should we do?

All response outcomes are simulated unless supported by appropriate real-world operational data.

# 1. Inputs

From Part I:

- Risk predictions
- Demand forecasts
- Zone features
- Weather
- Mobility
- Historical patterns

From Part II:

- NLP outputs
- CV outputs
- GNN risk
- Resource recommendations
- Road graph

# 2. Digital Twin State

```text
state_t = {
    incidents,
    incident_severity,
    road_status,
    traffic,
    weather,
    resource_positions,
    resource_availability,
    facility_capacity,
    zone_risk
}
```

# 3. Simulation Engine

Model:

### Incidents
- New incidents
- Escalation
- Resolution

### Roads
- Open
- Congested
- Blocked
- Reopened

### Resources
- Available
- Dispatched
- Travelling
- On scene
- Returning

### Facilities
- Available capacity
- Occupied capacity
- Overload

# 4. Simulated Resource Model

Create:

```text
resource_id
resource_type
latitude
longitude
capacity
status
equipment
```

Possible simulated types:

- Ambulance
- Fire unit
- Rescue unit
- Police unit
- Maintenance unit

Do not imply these are live operational resources.

# 5. Optimization

Decision variable:

```text
x[i,j] = 1 if resource i is assigned to incident j
```

Initial objective:

```text
Minimize:
response time
+ unresolved incident cost
+ travel cost
+ risk cost
```

Constraints:

- Resource availability
- Resource capability
- Road accessibility
- Incident priority
- Resource capacity

Use OR-Tools.

# 6. Reinforcement Learning

Use Gymnasium to create a custom environment.

Repository structure:

```text
environment/
├── disaster_env.py
├── state.py
├── actions.py
├── rewards.py
└── simulator.py
```

Required methods:

```python
reset()
step(action)
render()
```

# 7. RL State

```text
incident_locations
incident_severity
road_status
traffic
weather
resource_positions
resource_availability
zone_risk
facility_capacity
```

# 8. RL Actions

Start small:

```text
dispatch resource
reposition resource
reroute resource
hold resource
```

# 9. Reward

Initial reward:

```text
Reward =
+ resolved_incidents
- response_time
- unresolved_incidents
- travel_cost
- risk_exposure
+ resource_utilization
```

Store each reward component separately for auditability.

# 10. RL Progression

Implement in this order:

```text
Nearest-resource baseline
        ↓
Rule-based policy
        ↓
Optimization policy
        ↓
Q-Learning
        ↓
DQN
```

The purpose is to prove whether RL adds value over simpler policies.

# 11. RL Evaluation

Compare:

- Nearest Resource
- Rule Based
- Optimization
- Q-Learning
- DQN

Metrics:

- Mean response time
- 90th percentile response time
- Incidents resolved
- Unresolved incidents
- Travel cost
- Resource utilization
- Risk exposure

Use multiple random seeds and multiple scenarios.

# 12. Scenario Engine

## Scenario A — Flash Flood

```text
rainfall
flood_probability
road_closures
traffic
incident_multiplier
```

## Scenario B — Major Fire

```text
fire_severity
traffic
available_fire_units
road_status
```

## Scenario C — Mass Casualty Event

```text
incident_volume
incident_severity
hospital_capacity
ambulance_capacity
```

## Scenario D — Multi-Disaster

Combine:

```text
flood
fire
traffic disruption
hospital overload
```

# 13. Counterfactual Analysis

Allow users to modify:

```text
rainfall +30%
resources -20%
hospital capacity -25%
road closed
incident volume +50%
```

Compare baseline vs counterfactual on:

- Response time
- Unresolved incidents
- Resource utilization
- Cost
- Risk

# 14. Hybrid Prescriptive Engine

```text
Incident
   ↓
Candidate Actions
   ↓
Recommendation Ranker
   ↓
Feasible Actions
   ↓
Optimization
   ↓
RL Policy
   ↓
Simulation
   ↓
Best Simulated Strategy
```

# 15. Dashboard

### Main Map
- Incidents
- Predicted hotspots
- Risk zones
- Roads
- Blocked roads
- Resources
- Facilities

### Simulation Controls
- Rainfall
- Traffic
- Road closures
- Resource availability
- Hospital capacity
- Incident multiplier

Button: **Run Simulation**

# 16. Decision Output

The final UI should report actual model/simulation outputs:

```text
Scenario
Risk level
High-risk zones
Predicted demand
Recommended strategy
Expected response time
Expected unresolved incidents
Resource utilization
Risk reduction
```

Never hard-code illustrative numbers as final results.

# 17. Explainability

Every recommended action must expose:

```text
recommended_action
confidence
reasons
alternative_actions
expected_effect
model_version
```

# 18. API

FastAPI endpoints:

```text
POST /optimize/dispatch
POST /simulate/scenario
POST /rl/evaluate
POST /recommend/strategy
GET /simulation/{id}
GET /simulation/{id}/metrics
```

# 19. Experiment Tracking

Track:

```text
environment_version
scenario_version
model_version
random_seed
hyperparameters
reward_function
evaluation_metrics
```

MLflow is recommended.

# 20. Reproducibility

Every simulation must be reproducible from:

- Scenario configuration
- Random seed
- Model version
- Environment version
- Data version

Example configuration:

```yaml
scenario:
  rainfall_multiplier: 1.3
  traffic_multiplier: 1.2
  resource_availability: 0.8
  hospital_capacity: 0.75

simulation:
  seed: 42
  duration_hours: 24
```

# 21. Human Oversight

The platform must:

- Clearly label predictions and simulations.
- Show confidence/uncertainty where available.
- Allow human override.
- Maintain an audit log.
- Never autonomously control emergency infrastructure.

# 22. Final Demonstration

Scenario: **Extreme Rainfall + Urban Flooding**

User selects:

```text
Rainfall: Extreme
Traffic: High
Road closures: 12
Resources available: 70%
Hospital capacity: 80%
Incident multiplier: 1.5x
```

The system:

1. Forecasts incident demand.
2. Identifies high-risk zones.
3. Processes incident text.
4. Processes disaster imagery.
5. Updates the road graph.
6. Recalculates GNN risk.
7. Generates resource recommendations.
8. Runs optimization.
9. Runs the RL policy.
10. Simulates competing strategies.
11. Compares outcomes.
12. Presents the recommended strategy with explanations.

# 23. Repository Integration

Part III consumes:

```text
Part I → features, models, forecasts, predictions
Part II → NLP, vision, graph, recommendation outputs
```

Part III adds:

```text
optimization/
rl/
simulation/
dashboard/
```

# 24. Final Repository Structure

```text
urban-disaster-digital-twin/
├── docs/
│   ├── 01_PRD_Data_Analytics_Predictive_Intelligence.md
│   ├── 02_PRD_Multimodal_AI_Intelligence.md
│   └── 03_PRD_Prescriptive_Intelligence_Digital_Twin.md
├── data/
├── notebooks/
├── src/
├── api/
├── dashboard/
├── models/
├── configs/
├── tests/
├── requirements.txt
├── docker-compose.yml
└── README.md
```

# 25. Definition of Done

- [ ] Digital-twin state is defined.
- [ ] City simulation is reproducible.
- [ ] Resource allocation is simulated.
- [ ] Optimization baseline works.
- [ ] Q-Learning works.
- [ ] DQN experiment works.
- [ ] Multiple scenarios are supported.
- [ ] Counterfactual analysis works.
- [ ] Strategies can be compared.
- [ ] API exposes simulation and optimization.
- [ ] Dashboard visualizes results.
- [ ] Human override is supported.
- [ ] Simulation is clearly distinguished from real-world outcomes.
- [ ] Environment/model versions are tracked.
- [ ] Final end-to-end scenario runs successfully.
