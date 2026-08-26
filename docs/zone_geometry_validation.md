# Zone Geometry Validation Report

This report confirms the validation of the NYC Taxi Zone geometries loaded into PostGIS as part of Phase 1 remediation. The synthetic regular rectangular grid fallback has been completely removed from the production pipeline and replaced with real geometries.

## Geometry Statistics

*   **Total Zones Ingested:** 256
*   **Geometry Column Type:** `MULTIPOLYGON`
*   **Spatial Reference System (SRID):** `4326` (WGS 84)
*   **All Geometries Valid (`ST_IsValid`):** `True`
*   **Coordinate Grid Irregularity:** Verified (centroids form an irregular spatial pattern corresponding to actual NYC geography, with 256 unique latitudes and 256 unique longitudes).

## Spatial Extent Validation

*   **Latitude Bounds:** `40.5255` (Staten Island) to `40.8995` (Bronx)
*   **Longitude Bounds:** `-74.2335` (Staten Island) to `-73.7110` (Queens)
*   **Bounding Box Match:** Matches the official NYC geographical bounding box.

## Centennial Centroid Coordinates (First 20 Zones)

| Zone ID | Centroid Latitude | Centroid Longitude | Location Name / Borough Proxy |
|---|---|---|---|
| 1 | 40.6918 | -74.1740 | Newark Airport (EWR) |
| 2 | 40.6167 | -73.8313 | Jamaica Bay / Queens |
| 3 | 40.8645 | -73.8474 | Allerton / Bronx |
| 4 | 40.7238 | -73.9770 | Alphabet City / Manhattan |
| 5 | 40.5527 | -74.1885 | Arden Heights / Staten Island |
| 6 | 40.6003 | -74.0718 | Arrochar / Staten Island |
| 7 | 40.7615 | -73.9197 | Astoria / Queens |
| 8 | 40.7786 | -73.9231 | Astoria Park / Queens |
| 9 | 40.7510 | -73.7879 | Auburndale / Queens |
| 10 | 40.6790 | -73.7910 | Baisley Park / Queens |
| 11 | 40.6043 | -74.0075 | Bath Beach / Brooklyn |
| 12 | 40.7029 | -74.0156 | Battery Park / Manhattan |
| 13 | 40.7120 | -74.0161 | Battery Park City / Manhattan |
| 14 | 40.6248 | -74.0299 | Bay Ridge / Brooklyn |
| 15 | 40.7833 | -73.7859 | Bay Terrace / Queens |
| 16 | 40.7627 | -73.7734 | Bayside / Queens |
| 17 | 40.6915 | -73.9499 | Bedford / Brooklyn |
| 18 | 40.8677 | -73.8902 | Bedford Park / Bronx |
| 19 | 40.7355 | -73.7267 | Bellerose / Queens |
| 20 | 40.8578 | -73.8859 | Belmont / Bronx |

---
*Verified using PostGIS centroid query:*
```sql
SELECT zone_id, ST_Y(ST_Centroid(geometry)) as lat, ST_X(ST_Centroid(geometry)) as lon FROM zones ORDER BY zone_id;
```
