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
    """Rewrite the query so the *current* selection is printed with geometry.

    Strips the whole trailing output/recursion tail (``out ...``, ``>;``, ``<;``),
    not only the last ``out``. Otherwise ``out body; >; out skel qt;`` leaves
    ``>;`` in place, ``out geom`` applies only to member nodes, and the map shows
    points with no LineStrings.
    """
    q = query.strip()
    q = re.sub(
        r"(?:\s*(?:out\b[^;]*;|>\s*;|<\s*;))+\s*$",
        "",
        q,
        flags=re.IGNORECASE,
    )
    q = q.rstrip().rstrip(";")
    return q + ";\nout geom;"


def _way_has_drawable_geom(el: dict[str, Any]) -> bool:
    """True when a way/relation can be drawn as a line or polygon (not a lone point)."""
    geom = el.get("geometry") or []
    coords = [p for p in geom if "lat" in p and "lon" in p]
    return len(coords) >= 2


def _vertex_node_ids(elements: list[dict[str, Any]]) -> set[int]:
    """Node ids that are only scaffolding for drawable ways/relations."""
    ids: set[int] = set()
    for el in elements:
        etype = el.get("type")
        if etype == "way" and _way_has_drawable_geom(el):
            for nid in el.get("nodes") or []:
                try:
                    ids.add(int(nid))
                except (TypeError, ValueError):
                    continue
        elif etype == "relation" and _way_has_drawable_geom(el):
            for member in el.get("members") or []:
                if member.get("type") != "node":
                    continue
                ref = member.get("ref")
                try:
                    ids.add(int(ref))
                except (TypeError, ValueError):
                    continue
    return ids


def osm_json_to_geojson(
    payload: dict[str, Any],
    *,
    prefer_ways: bool = True,
) -> dict[str, Any]:
    """Convert Overpass JSON to GeoJSON."""
    elements = list(payload.get("elements") or [])
    hide_nodes = _vertex_node_ids(elements) if prefer_ways else set()

    features: list[dict[str, Any]] = []
    for el in elements:
        etype = el.get("type")
        eid = el.get("id")
        tags = el.get("tags") or {}
        props = {"osm_type": etype, "osm_id": eid, **tags}

        if prefer_ways and etype == "node" and eid is not None:
            try:
                if int(eid) in hide_nodes:
                    continue
            except (TypeError, ValueError):
                pass

        geom = None
        if etype == "node" and "lat" in el and "lon" in el:
            geom = {"type": "Point", "coordinates": [el["lon"], el["lat"]]}
        elif "geometry" in el and el["geometry"]:
            coords = [[p["lon"], p["lat"]] for p in el["geometry"] if "lat" in p and "lon" in p]
            if len(coords) >= 2:
                # Closed ring on a way -> Polygon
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
