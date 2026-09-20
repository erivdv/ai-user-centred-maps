"""Fetch Overpass results as GeoJSON for map visualization."""

from __future__ import annotations

import json
import re
from typing import Any

import requests

from .overpass import prepare_query

DEFAULT_HEADERS = {
    "User-Agent": "ai-user-centred-maps-viz/0.1",
}


def ensure_out_geom(query: str) -> str:
    """Force geometry in the response for mapping."""
    q = query.strip().rstrip(";")
    # Drop trailing out statements; append out geom;
    q = re.sub(r"(;?\s*out\b[^;]*;?\s*)$", "", q, flags=re.I)
    if not q.endswith(";"):
        q += ";"
    return q + "\nout geom;"


def osm_json_to_geojson(payload: dict[str, Any]) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    for el in payload.get("elements") or []:
        etype = el.get("type")
        eid = el.get("id")
        tags = el.get("tags") or {}
        props = {"osm_type": etype, "osm_id": eid, **tags}

        geom = None
        if etype == "node" and "lat" in el and "lon" in el:
            geom = {"type": "Point", "coordinates": [el["lon"], el["lat"]]}
        elif "geometry" in el and el["geometry"]:
            coords = [[p["lon"], p["lat"]] for p in el["geometry"] if "lat" in p and "lon" in p]
            if len(coords) >= 2:
                # Closed rings → Polygon when first==last and area-like
                if coords[0] == coords[-1] and len(coords) >= 4 and etype == "way":
                    geom = {"type": "Polygon", "coordinates": [coords]}
                else:
                    geom = {"type": "LineString", "coordinates": coords}
            elif len(coords) == 1:
                geom = {"type": "Point", "coordinates": coords[0]}
        elif "center" in el and "lat" in el["center"]:
            geom = {
                "type": "Point",
                "coordinates": [el["center"]["lon"], el["center"]["lat"]],
            }

        if geom is None:
            continue
        features.append({"type": "Feature", "geometry": geom, "properties": props})

    return {"type": "FeatureCollection", "features": features}


def query_to_geojson(
    query: str,
    *,
    interpreter_url: str,
    nominatim: Any,
    bbox: str | None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Prepare turbo shortcuts, request geometry, return GeoJSON + meta."""
    prepared, error = prepare_query(query, nominatim, bbox=bbox, timeout=timeout)
    if error:
        return {
            "type": "FeatureCollection",
            "features": [],
            "error": error,
            "prepared_query": prepared,
        }

    geom_query = ensure_out_geom(prepared)
    try:
        r = requests.get(
            interpreter_url,
            params={"data": geom_query},
            timeout=timeout,
            headers=DEFAULT_HEADERS,
        )
        r.raise_for_status()
        text = r.text
        if "error:" in text[:500].lower() and "elements" not in text[:200]:
            return {
                "type": "FeatureCollection",
                "features": [],
                "error": {"type": "overpass", "message": text[:500]},
                "prepared_query": geom_query,
            }
        payload = json.loads(text)
    except Exception as exc:
        return {
            "type": "FeatureCollection",
            "features": [],
            "error": {"type": "request", "message": str(exc)},
            "prepared_query": geom_query,
        }

    fc = osm_json_to_geojson(payload)
    fc["count"] = len(fc["features"])
    fc["prepared_query"] = geom_query
    return fc
