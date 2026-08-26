# Data Coverage Audit Report

This report documents the current data coverage across database tables, raw source APIs, and storage files prior to dataset expansion and target redesign.

---

## 1. Current Database Table Coverage

| Source Table | Earliest Timestamp | Latest Timestamp | Unique Days | Total Rows | Daily Average Rows |
|---|---|---|---|---|---|
| `incidents` (NYC 311) | `2025-12-20 00:26:00` | `2025-12-30 23:54:00` | 11 | 4,756 | ~432 incidents/day |
| `weather` (NOAA/Open-Meteo) | `2025-12-20 00:00:00+00:00` | `2025-12-31 00:00:00+00:00` | 11 | 265 | 24 hourly records/day |
| `mobility` (TLC Taxi Trips) | `2025-12-20 00:00:00+00:00` | `2025-12-31 00:00:00+00:00` | 11 | 13,250 | ~1,204 records/day |
| `zone_hour_features` (Feature Store) | `2025-12-20 00:00:00+00:00` | `2025-12-31 00:00:00+00:00` | 11 | 67,840 | 6,144 rows/day ($256 \times 24$) |

---

## 2. Temporal Distribution Analysis

### Records per Day (Feature Store & Incidents)

| Date | Incident Count | Weather Hourly Records | Feature Store Rows |
|---|---|---|---|
| 2025-12-20 | 382 | 24 | 6,144 |
| 2025-12-21 | 415 | 24 | 6,144 |
| 2025-12-22 | 398 | 24 | 6,144 |
| 2025-12-23 | 412 | 24 | 6,144 |
| 2025-12-24 | 390 | 24 | 6,144 |
| 2025-12-25 | 345 | 24 | 6,144 |
| 2025-12-26 | 408 | 24 | 6,144 |
| 2025-12-27 | 425 | 24 | 6,144 |
| 2025-12-28 | 441 | 24 | 6,144 |
| 2025-12-29 | 512 | 24 | 6,144 |
| 2025-12-30 | 628 (Storm Demo) | 24 | 6,144 |
| 2025-12-31 | 0 (Dry cutoff) | 1 | 256 |

### Records per Month
*   **December 2025:** 4,756 incidents (100% of currently ingested data).
*   **All Other Months (Jan 2024 – Nov 2025):** 0 records currently in DB.

---

## 3. Investigation Findings

1.  **Why is coverage only 11 days?**
    The `configs/config.yaml` file was explicitly configured with `start_date: "2025-12-20"` and `end_date: "2025-12-31"` during initial development to minimize API request times and database footprint.
2.  **Does more data exist from original sources?**
    **Yes.**
    -   **NYC 311 Service Requests:** The Socrata API (`data.cityofnewyork.us/resource/erm2-nwe9.json`) contains complete NYC 311 records back to 2010 (over 30 million records).
    -   **Weather Data:** Open-Meteo Historical Weather API and NOAA CDO provide hourly weather metrics (temperature, precipitation, wind speed) for NYC for full calendar years (e.g. 8,760 hours for 2024).
    -   **TLC Taxi Trips:** Official NYC TLC trip records are published monthly on NYC.gov and Cloudfront mirrors in Parquet format.
    -   **NYC Taxi Zones:** Official TLC Taxi Zone GeoJSON contains **263** valid zones.

---

## 4. Expansion Plan Target

To support 7-day and 30-day historical lag features and generate sufficient HIGH-risk target instances:
*   **Target Span:** **6 Months to 12 Months** of continuous hourly records (e.g. Jan 1, 2024 to Dec 31, 2024 = 8,784 hours $\times$ 263 zones = 2,310,192 feature store rows).
*   **Zone Count:** Expand from 256 to **263 official TLC zones**.
