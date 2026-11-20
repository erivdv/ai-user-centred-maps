from __future__ import annotations

import html
import json
import os
import pickle
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import requests

DEFAULT_HEADERS = {"User-Agent": "OverpassNL-benchmark/1.0 (master-thesis)"}


class OverpassXMLConverter:
    def __init__(
        self,
        url: str,
        cache_dir: Path,
        save_frequency: int = 100,
        *,
        cache_only: bool = False,
    ):
        self.url = url
        self.cache_only = cache_only
        self.pre_pattern = re.compile(r"<pre>(.*?)</pre>", flags=re.DOTALL)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = cache_dir / "xml_converter_cache.json"
        self.cache: dict[str, str] = {}
        if self.cache_file.exists():
            with self.cache_file.open(encoding="utf-8") as handle:
                self.cache = json.load(handle)
        self.save_frequency = save_frequency
        self.api_calls = 0

    def save_cache(self) -> None:
        with self.cache_file.open("w", encoding="utf-8") as handle:
            json.dump(self.cache, handle, indent=2)

    def convert(self, query: str, timeout: int = 60) -> str:
        if query in self.cache:
            return self.cache[query]

        if self.cache_only:
            raise KeyError(
                "XML convert cache miss (cache_only=True; no network). "
                f"Query starts: {query[:80]!r}"
            )

        url = self.url + "?data=" + requests.utils.quote(query) + "&target=xml"
        response = requests.get(url, timeout=timeout, headers=DEFAULT_HEADERS)
        self.api_calls += 1
        response.raise_for_status()
        text = response.text
        match = self.pre_pattern.search(text)
        if match:
            xml_query = html.unescape(match.group(1).strip())
        else:
            stripped = text.strip()
            if stripped.startswith("<") and ("osm-script" in stripped or "osm" in stripped[:80].lower()):
                xml_query = stripped
            else:
                raise ValueError(f"No XML conversion output for query: {query[:120]}")
        self.cache[query] = xml_query
        if self.save_frequency > 0 and len(self.cache) % self.save_frequency == 0:
            self.save_cache()
        return xml_query


class Nominatim:
    def __init__(
        self,
        url: str,
        cache_dir: Path,
        save_frequency: int = 10,
        place_resolution: dict[str, Any] | None = None,
    ):
        self.url = url
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = cache_dir / "nominatim_cache.json"
        self.cache: dict[str, Any] = {}
        if self.cache_file.exists():
            with self.cache_file.open(encoding="utf-8") as handle:
                self.cache = json.load(handle)
        self.save_frequency = save_frequency
        self.place_resolution = dict(place_resolution or {})

    def save_cache(self) -> None:
        with self.cache_file.open("w", encoding="utf-8") as handle:
            json.dump(self.cache, handle, indent=2)

    def _alias_query(self, text: str) -> str:
        aliases = self.place_resolution.get("query_aliases") or {}
        if not isinstance(aliases, dict) or not aliases:
            return text
        key = text.casefold()
        for src, dst in aliases.items():
            if str(src).casefold() == key:
                return str(dst)
        return text

    def _city_intent(self, text: str) -> bool:
        patterns = list(self.place_resolution.get("city_intent_patterns") or [])
        if not patterns:
            return bool(self.place_resolution.get("apply_preference_always", True))
        return any(re.search(str(p), text) for p in patterns)

    def _rank_results(self, results: list[dict[str, Any]], *, text: str) -> list[dict[str, Any]]:
        """Reorder Nominatim hits using prefer/demote lists from settings."""
        if not self.place_resolution.get("enabled", True):
            return results
        if not self._city_intent(text):
            return results
        prefer = [str(x).casefold() for x in (self.place_resolution.get("prefer_addresstypes") or [])]
        demote = [str(x).casefold() for x in (self.place_resolution.get("demote_addresstypes") or [])]
        if not prefer and not demote:
            return results

        def score(row: dict[str, Any]) -> tuple[int, float, int]:
            addr = str(row.get("addresstype") or row.get("type") or "").casefold()
            pref_i = prefer.index(addr) if addr in prefer else len(prefer) + 1
            dem_i = demote.index(addr) if addr in demote else -1
            # lower pref_i better; demoted rows sorted after non-demoted
            dem_flag = 1 if dem_i >= 0 and any(
                str(r.get("addresstype") or r.get("type") or "").casefold() in prefer
                for r in results
            ) else 0
            importance = float(row.get("importance") or 0.0)
            return (dem_flag, pref_i, -importance)

        return sorted(results, key=score)

    def query(self, text: str, centre: bool = False, bbox: bool = False, timeout: int = 30) -> dict[str, Any] | None:
        assert sum([centre, bbox]) <= 1
        text = text.strip().strip('"')
        text = self._alias_query(text)
        cache_key = text
        if centre:
            cache_key += "_centre"
        if bbox:
            cache_key += "_bbox"
        # include resolution fingerprint so settings changes invalidate cache keys
        if self.place_resolution.get("enabled", True):
            cache_key += "_pr1"
        if cache_key in self.cache:
            return self.cache[cache_key]

        limit = str(int(self.place_resolution.get("search_limit") or 5))
        attempts: list[dict[str, str]] = [{"q": text}]
        m = re.match(r"^(\d{4,5})(?:\s+.+)?$", text)
        if m:
            plz = m.group(1)
            attempts.append({"q": plz, "countrycodes": "de"})
            if plz != text:
                attempts.append({"q": text, "countrycodes": "de"})
                attempts.append({"q": plz})

        output: dict[str, Any] | None = None
        for extra in attempts:
            results = self._nominatim_search(timeout=timeout, limit=limit, **extra)
            results = self._rank_results(results, text=text)
            output = self._nominatim_pick(results, centre=centre, bbox=bbox)
            if output is not None:
                break

        self.cache[cache_key] = output
        if self.save_frequency > 0 and len(self.cache) % self.save_frequency == 0:
            self.save_cache()
        return output

    def _nominatim_search(
        self, timeout: int = 30, limit: str = "5", **extra: str
    ) -> list[dict[str, Any]]:
        params = {"format": "jsonv2", "limit": limit, **extra}
        try:
            response = requests.get(self.url, params=params, timeout=timeout, headers=DEFAULT_HEADERS)
            response.raise_for_status()
            results = response.json()
        except (requests.RequestException, ValueError, TypeError) as exc:
            print(
                f"WARN: Nominatim request failed ({self.url}): {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return []
        return results if isinstance(results, list) else []

    @staticmethod
    def _nominatim_pick(
        results: list[dict[str, Any]],
        *,
        centre: bool = False,
        bbox: bool = False,
    ) -> dict[str, Any] | None:
        if not results:
            return None
        if centre:
            for row in results:
                if "lat" in row and "lon" in row:
                    return {"lat": row["lat"], "lon": row["lon"]}
            return None
        if bbox:
            for row in results:
                if "boundingbox" in row:
                    return {"bbox": row["boundingbox"]}
            return None
        for row in results:
            if row.get("type") == "postal_code" and "osm_id" in row and "osm_type" in row:
                return {"osm_id": row["osm_id"], "osm_type": row["osm_type"]}
        for row in results:
            if "osm_id" in row and "osm_type" in row:
                return {"osm_id": row["osm_id"], "osm_type": row["osm_type"]}
        return None


class Overpass:
    def __init__(self, url: str, cache_dir: Path, cache_filename: str = "overpass_cache", save_frequency: int = 10):
        self.url = url
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = cache_dir / f"{cache_filename}.pickle"
        self.cache: dict[str, tuple[Any, int]] = {}
        status = load_overpass_cache_file(self.cache_file, repair=True)
        if status.get("cache") is not None:
            self.cache = status["cache"]
        if status.get("repaired"):
            print(
                f"WARN: Overpass cache was corrupt ({status.get('error')}); "
                f"quarantined and starting empty -> {self.cache_file}",
                file=sys.stderr,
            )
        self.save_frequency = save_frequency
        self.cache_modified = 0
        self._approx_bytes = self.cache_file.stat().st_size if self.cache_file.exists() else 0
        self._leave_file = bool(status.get("leave_file"))
        self._cache_full_warned = self._leave_file

    def save_cache(self) -> None:
        if self._leave_file or self.cache_modified == 0:
            return
        # Atomic write: crash mid-dump must not leave a truncated pickle
        tmp = self.cache_file.with_suffix(".pickle.tmp")
        with tmp.open("wb") as handle:
            pickle.dump(self.cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(self.cache_file)
        backup = self.cache_file.with_name(self.cache_file.name + "_backup")
        shutil.copyfile(self.cache_file, backup)
        self.cache_modified = 0
        self._approx_bytes = self.cache_file.stat().st_size

    def add_cache(self, key: str, value: tuple[Any, int]) -> None:
        if self._leave_file:
            return
        if key in self.cache and self.cache[key] == value:
            return
        previous = self.cache.get(key)
        prev_bytes = _cache_entry_bytes(key, previous) if previous is not None else 0
        next_bytes = self._approx_bytes - prev_bytes + _cache_entry_bytes(key, value)
        max_bytes = overpass_cache_max_bytes()
        if next_bytes > max_bytes:
            if not self._cache_full_warned:
                print(
                    "WARN: Overpass cache is full "
                    f"({self._approx_bytes} bytes, limit={max_bytes}); "
                    "leaving it unchanged and not storing more gold results.",
                    file=sys.stderr,
                )
                self._cache_full_warned = True
            return
        if previous is not None:
            self._approx_bytes = max(0, self._approx_bytes - prev_bytes)
        self.cache[key] = value
        self._approx_bytes += _cache_entry_bytes(key, value)
        self.cache_modified += 1
        if self.save_frequency > 0 and self.cache_modified % self.save_frequency == 0:
            self.save_cache()

    def query(
        self,
        query: str,
        use_cache: bool = True,
        timeout: int = 300,
        *,
        store: bool = True,
    ) -> tuple[Any, int]:
        if use_cache and query in self.cache:
            return self.cache[query]

        try:
            result = self._query(query, timeout=timeout)
        except requests.Timeout:
            result = ("server_error_timeout", -1)
        except requests.RequestException:
            result = ("connection_error", -1)
        except Exception:
            result = ("unknown_error", -2)

        # Don't cache transport failures (would poison later runs)
        if store and not (isinstance(result[0], str) and result[0] in TRANSPORT_FAILURES):
            self.add_cache(query, result)
        return result

    def _query(self, query: str, timeout: int = 300) -> tuple[Any, int]:
        response = requests.get(self.url, params={"data": query}, timeout=timeout, headers=DEFAULT_HEADERS)
        text = response.text

        error = None
        if len(text) > 2_000_000_000:
            error = "memory_error"
        elif "parse error:" in text:
            error = "parse_error"
        elif "static error:" in text and "timestamp" in text:
            error = "static_error_timestamp"
        elif "static error:" in text and "Invalid regular expression" in text:
            error = "static_error_re"
        elif "static error:" in text and "in bounding boxes must be between" in text:
            error = "static_error_bbox"
        elif "static error:" in text:
            error = "static_error"

        timed_out = "runtime error:" in text and "Query timed out" in text
        if error is not None:
            return error, -1
        if timed_out:
            partial = _partial_timeout_elements(text)
            if partial is None:
                return "runtime_error_timeout", -1
            # Negative count: elements found before the timeout, set is incomplete.
            return partial, -len(partial)

        payload = json.loads(text)
        elements = payload.get("elements", [])
        if len(elements) in [1, 2] and elements[0]["type"] == "count":
            num = elements[0]["tags"].get("total", elements[0]["tags"].get("all"))
            return f"count_{num}", int(num)

        types_ids = sorted(f"{element['type']}_{element['id']}" for element in elements)
        return types_ids, len(types_ids)


def _cache_entry_bytes(key: str, value: tuple[Any, int]) -> int:
    result = value[0]
    size = len(key)
    if isinstance(result, list):
        size += sum(len(item) for item in result if isinstance(item, str))
    elif isinstance(result, str):
        size += len(result)
    return size


def _validate_cache_dict(cache: Any) -> None:
    if not isinstance(cache, dict):
        raise TypeError(f"cache root must be dict, got {type(cache).__name__}")
    for i, (key, value) in enumerate(cache.items()):
        if i >= 50:
            break
        if not isinstance(key, str):
            raise TypeError(f"cache key must be str, got {type(key).__name__}")
        if not (isinstance(value, tuple) and len(value) == 2):
            raise TypeError(f"cache value must be (result, int) tuple, got {type(value).__name__}")
        if not isinstance(value[1], int):
            raise TypeError(f"cache count must be int, got {type(value[1]).__name__}")


_DEFAULT_OVERPASS_CACHE_MAX_BYTES = 8192 * 1024 * 1024


def overpass_cache_max_bytes() -> int:
    raw_mb = os.environ.get("OVERPASS_CACHE_MAX_MB")
    if raw_mb is not None and str(raw_mb).strip() != "":
        return max(1, int(raw_mb)) * 1024 * 1024
    raw = os.environ.get("OVERPASS_CACHE_MAX_BYTES")
    if raw is not None and str(raw).strip() != "":
        return max(1, int(raw))
    return _DEFAULT_OVERPASS_CACHE_MAX_BYTES


def load_overpass_cache_file(cache_file: Path, *, repair: bool = False) -> dict[str, Any]:
    max_bytes = overpass_cache_max_bytes()
    out: dict[str, Any] = {
        "ok": True,
        "path": str(cache_file),
        "entries": 0,
        "size_bytes": 0,
        "error": None,
        "repaired": False,
        "cache": {},
    }
    if not cache_file.exists():
        out["error"] = "missing"
        return out

    out["size_bytes"] = cache_file.stat().st_size
    if out["size_bytes"] == 0:
        out["ok"] = False
        out["error"] = "empty_file"
    elif out["size_bytes"] > max_bytes:
        out["ok"] = False
        out["error"] = (
            f"cache_too_large ({out['size_bytes']} bytes > {max_bytes}); "
            "refusing to load into RAM"
        )
        out["cache"] = None
        if repair:
            out["leave_file"] = True
            out["cache"] = {}
            print(
                f"WARN: Overpass cache is over the RAM limit "
                f"({out['size_bytes']} bytes > {max_bytes}); "
                f"left on disk and not loaded -> {cache_file}",
                file=sys.stderr,
            )
            return out
    else:
        try:
            with cache_file.open("rb") as handle:
                cache = pickle.load(handle)
            _validate_cache_dict(cache)
            out["cache"] = cache
            out["entries"] = len(cache)
        except Exception as exc:  # noqa: BLE001 — any load failure means corrupt
            out["ok"] = False
            out["error"] = f"{type(exc).__name__}: {exc}"
            out["cache"] = None

    if out["ok"]:
        return out

    if repair:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        quarantine = cache_file.with_name(f"{cache_file.name}.corrupt.{stamp}")
        try:
            cache_file.replace(quarantine)
        except OSError as exc:
            print(
                f"WARN: could not quarantine {cache_file} ({exc}); starting with empty cache",
                file=sys.stderr,
            )
            quarantine = None
        backup = cache_file.with_name(cache_file.name + "_backup")
        if backup.exists():
            try:
                backup.replace(backup.with_name(f"{backup.name}.corrupt.{stamp}"))
            except OSError:
                pass
        out["repaired"] = True
        out["quarantine"] = str(quarantine) if quarantine else None
        out["cache"] = {}
    return out


def check_overpass_cache(cache_dir: Path, *, repair: bool = False) -> dict[str, Any]:
    return load_overpass_cache_file(cache_dir / "overpass_cache.pickle", repair=repair)


def replace_variables(query: str) -> str:
    for key, value in re.findall(r"{{([^}]+?)=(.*?)}}", query):
        query = query.replace("{{" + key + "}}", value)
        query = query.replace("{{ " + key + " }}", value)
        query = query.replace("{{" + key + "=" + value + "}}", " ")
    return query


def replace_bbox(query: str, bbox: str | None) -> tuple[str, dict[str, str] | None]:
    """Substitute map viewport shortcuts. Dataset value ``none`` means no bbox."""
    if bbox and bbox.strip().lower() != "none":
        query = query.replace("{{bbox}}", bbox)
        query = query.replace("{{ bbox }}", bbox)
        query = query.replace("{{center}}", bbox)
        query = query.replace("{{ center }}", bbox)
    if re.search(r"\{\{\s*(bbox|center)\s*\}\}", query):
        return query, {
            "type": "bbox",
            "message": "query needs {{bbox}} but dataset bbox is missing",
            "value": bbox or "",
        }
    return query, None


def replace_date(query: str) -> tuple[str, dict[str, str] | None]:
    if "{{date" not in query:
        return query, None

    current_date = date(year=2022, month=7, day=4)
    interval_map = {
        "second": 1,
        "minute": 60,
        "hour": 3600,
        "day": 86400,
        "week": 604800,
        "month": 2628000,
        "year": 31536000,
        "seconds": 1,
        "minutes": 60,
        "hours": 3600,
        "days": 86400,
        "weeks": 604800,
        "months": 2628000,
        "years": 31536000,
    }

    for relative_date in re.findall(r"{{date:(.*?)}}", query):
        try:
            datetime.strptime(relative_date, "%Y-%m-%dT%H:%M:%SZ")
            query = query.replace("{{date:" + relative_date + "}}", relative_date)
            continue
        except ValueError:
            pass

        num_unit = re.match(r"(\d+)\s*(\w+)", relative_date.strip().lower())
        if num_unit is None:
            return query, {"type": "relative_date", "message": "Wrong relative date format"}
        num = int(num_unit.group(1))
        unit = num_unit.group(2)
        if unit not in interval_map:
            return query, {"type": "relative_date", "message": "Unknown relative date unit"}
        new_date = current_date - timedelta(seconds=num * interval_map[unit])
        query = query.replace("{{date:" + relative_date + "}}", new_date.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
    return query, None


def replace_nominatim(query: str, nominatim: Nominatim) -> tuple[str, dict[str, str] | None]:
    def replacement(output: dict[str, Any]) -> str:
        if output["osm_type"] == "node":
            return f"node(id:{output['osm_id']})"
        add_number = {"way": 2400000000, "relation": 3600000000}
        return f"area(id:{output['osm_id'] + add_number[output['osm_type']]})"

    for geocode_area in re.findall(r"{{geocodeArea:(.*?)}}", query):
        output = nominatim.query(geocode_area)
        if output is None:
            return query, {"type": "nominatim", "message": "geocodeArea not found", "value": geocode_area}
        query = query.replace("{{geocodeArea:" + geocode_area + "}}", replacement(output))

    for nominatim_area in re.findall(r"{{nominatimArea:(.*?)}}", query):
        output = nominatim.query(nominatim_area)
        if output is None:
            return query, {"type": "nominatim", "message": "nominatimArea not found", "value": nominatim_area}
        query = query.replace("{{nominatimArea:" + nominatim_area + "}}", replacement(output))

    for geocode_id in re.findall(r"{{geocodeId:(.*?)}}", query):
        output = nominatim.query(geocode_id)
        if output is None:
            return query, {"type": "nominatim", "message": "geocodeId not found", "value": geocode_id}
        query = query.replace(
            "{{geocodeId:" + geocode_id + "}}",
            f"{output['osm_type']}(id:{output['osm_id']})",
        )

    for geocode_coord in re.findall(r"{{geocodeCoords:(.*?)}}", query):
        output = nominatim.query(geocode_coord, centre=True)
        if output is None:
            return query, {"type": "nominatim", "message": "geocodeCoords not found", "value": geocode_coord}
        query = query.replace(
            "{{geocodeCoords:" + geocode_coord + "}}",
            f"{output['lat']},{output['lon']}",
        )

    for geocode_bbox in re.findall(r"{{geocodeBbox:(.*?)}}", query):
        output = nominatim.query(geocode_bbox, bbox=True)
        if output is None:
            return query, {"type": "nominatim", "message": "geocodeBbox not found", "value": geocode_bbox}
        query = query.replace("{{geocodeBbox:" + geocode_bbox + "}}", ",".join(output["bbox"]))

    return query, None


def replace_overpass_turbo_shortcuts(query: str, nominatim: Nominatim, bbox: str | None = None) -> tuple[str, dict[str, str] | None]:
    # replace_nominatim matches {{geocodeArea:…}} case-sensitively
    query = (
        query.replace("{{GeocodeArea:", "{{geocodeArea:")
        .replace("{{NominatimArea:", "{{nominatimArea:")
        .replace("{{ geocodeArea:", "{{geocodeArea:")
        .replace("{{GeocodeArea :", "{{geocodeArea:")
    )
    query, error = replace_nominatim(query, nominatim)
    if error is not None:
        return query, error
    query = replace_variables(query)
    query, error = replace_date(query)
    if error is not None:
        return query, error
    query, error = replace_bbox(query, bbox=bbox)
    if error is not None:
        return query, error
    return query, None


def adjust_maxsize(query: str, maxsize: int = 1073741824) -> str:
    match = re.search(r"maxsize:(\d+)", query)
    if match:
        current = int(match.group(1))
        query = query.replace(f"maxsize:{current}", f"maxsize:{min(current, maxsize)}")
    return query


# around: radii above this are noise (planet-scale); shared with formalize strip policy
_MAX_AROUND_METERS = 500_000.0
_MAX_QL_TIMEOUT = 1000


def adjust_timeout(query: str, timeout: int = 300) -> str:
    timeout = min(max(int(timeout), 1), _MAX_QL_TIMEOUT)
    match = re.search(r"timeout:(\d+)", query)
    if match:
        current = match.group(1)
        query = query.replace(f"timeout:{current}", f"timeout:{timeout}")
    else:
        if not query.startswith("["):
            query = ";" + query
        query = f"[timeout:{timeout}]" + query
    return query


# Bare area["tag"=…] is not a bound (planet area scan); need (area.set) / bbox / around / id.
_BBOX_RE = re.compile(
    r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)"
)
_AREA_FILTER_RE = re.compile(r"\(\s*area\s*\.", re.I)
_AROUND_RE = re.compile(
    r"\(\s*around\s*:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*(?:,[^)]*)?(?:\)|(?=[;\n]|$))",
    re.I,
)
_ELEMENT_ID_RE = re.compile(r"\b(?:node|way|relation|nw|nr|wr|nwr)\s*\(\s*\d+", re.I)
_ID_LIST_RE = re.compile(r"\(\s*id\s*:\s*\d+", re.I)
_UID_CHANGED_RE = re.compile(r"\(\s*(?:uid|user)\s*:", re.I)
_POLY_RE = re.compile(r"\bpoly\s*:", re.I)
_BBOX_SHORTCUT_RE = re.compile(r"\{\{\s*bbox\s*\}\}", re.I)
_BBOX_SETTING_RE = re.compile(r"\[\s*bbox\s*:", re.I)
_MAX_PRED_QUERY_CHARS = 4000


def _has_reasonable_around(query: str) -> bool:
    for m in _AROUND_RE.finditer(query):
        if not m.group(0).rstrip().endswith(")"):
            continue  # truncated → not a real bound
        radius_s = m.group(1)
        if re.fullmatch(r"[0-9]+", radius_s) and len(radius_s) > 6:
            continue
        try:
            radius = float(radius_s)
        except ValueError:
            continue
        if 0 < radius <= _MAX_AROUND_METERS and radius != float("inf"):
            return True
    return False


def is_geographically_bounded(query: str) -> bool:
    """True if unlikely to scan the whole DB. geocodeArea alone (no (area.set)) does not count."""
    if not query or not query.strip():
        return False
    if len(query) > _MAX_PRED_QUERY_CHARS:
        return False
    return bool(
        _BBOX_RE.search(query)
        or _BBOX_SHORTCUT_RE.search(query)
        or _AREA_FILTER_RE.search(query)
        or _has_reasonable_around(query)
        or _ELEMENT_ID_RE.search(query)
        or _ID_LIST_RE.search(query)
        or _UID_CHANGED_RE.search(query)
        or _POLY_RE.search(query)
        or _BBOX_SETTING_RE.search(query)
    )


_QL_REGEX_RE = re.compile(r'(!~|~)\s*"((?:\\.|[^"\\])*)"')


def _safe_ascii_range(prev: str | None, nxt: str | None) -> bool:
    """Keep A-Z, a-z, and 0-9. Any other '-' is a literal, not a range."""
    if prev is None or nxt is None or len(prev) != 1 or len(nxt) != 1:
        return False
    if not (prev.isascii() and nxt.isascii() and prev <= nxt):
        return False
    if prev.isdigit() and nxt.isdigit():
        return True
    return prev.isalpha() and nxt.isalpha() and prev.isupper() == nxt.isupper()


def _repair_char_class(body: str) -> str:
    """POSIX regcomp rejects a '-' range that ends on a multibyte character."""
    tokens: list[str] = []
    i = 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            tokens.append(body[i : i + 2])
            i += 2
        else:
            tokens.append(body[i])
            i += 1
    rebuilt: list[str] = []
    literal_hyphen = False
    for idx, tok in enumerate(tokens):
        if tok != "-":
            rebuilt.append(tok)
            continue
        prev = tokens[idx - 1] if idx else None
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
        if _safe_ascii_range(prev, nxt):
            rebuilt.append("-")
        else:
            literal_hyphen = True
    if literal_hyphen and (not rebuilt or rebuilt[-1] != "-"):
        rebuilt.append("-")
    return "".join(rebuilt)


def _repair_regex_pattern(pattern: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern[i] == "\\" and i + 1 < len(pattern):
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if pattern[i] != "[":
            out.append(pattern[i])
            i += 1
            continue
        j = i + 1
        while j < len(pattern):
            if pattern[j] == "\\" and j + 1 < len(pattern):
                j += 2
                continue
            if pattern[j] == "]":
                break
            j += 1
        out.append("[")
        out.append(_repair_char_class(pattern[i + 1 : j]))
        if j < len(pattern) and pattern[j] == "]":
            out.append("]")
            i = j + 1
        else:
            i = j
    return "".join(out)


def repair_overpass_regexes(query: str) -> str:
    """Move a non-ASCII-range hyphen to the end of its character class."""

    def repl(match: re.Match[str]) -> str:
        return match.group(1) + '"' + _repair_regex_pattern(match.group(2)) + '"'

    return _QL_REGEX_RE.sub(repl, query)


def prepare_query(
    query: str,
    nominatim: Nominatim,
    bbox: str | None = None,
    timeout: int = 300,
    replace_shortcuts: bool = True,
) -> tuple[str, dict[str, str] | None]:
    query = repair_overpass_regexes(query)
    if replace_shortcuts:
        query, error = replace_overpass_turbo_shortcuts(query, nominatim, bbox=bbox)
        if error is not None:
            return query, error

    query = adjust_maxsize(query)
    query = adjust_timeout(query, timeout=timeout)
    query = re.sub(r"\[out:[^\]]+\]", "[out:json]", query)
    if "[out:json]" not in query:
        query = "[out:json]" + query
    return query, None


def replace_overpass_turbo_vars(query: str) -> str:
    query = query.replace("{{GeocodeArea:", "{{geocodeArea:")
    query = query.replace("{{bbox}}", "44.99,-0.99,44.99,-0.99")
    query = query.replace("{{ bbox }}", "44.99,-0.99,44.99,-0.99")
    query = query.replace("{{center}}", "44.88,-0.88,44.88,-0.88")
    query = query.replace("{{ center }}", "44.88,-0.88,44.88,-0.88")

    patterns = [
        (r"{{geocodeArea:(.*?)}}", "area({id})"),
        (r"{{nominatimArea:(.*?)}}", "area({id})"),
        (r"{{geocodeId:(.*?)}}", "relation({id})"),
        (r"{{geocodeBbox:(.*?)}}", "44.88,-0.88,44.88,-0.88"),
        (r"{{geocodeCoords:(.*?)}}", "44.66,-0.88"),
        (r"{{date:(.*?)}}", "2000-00-00T00:00:00Z"),
    ]
    replace_id = 3600069990
    for pattern, replacement in patterns:
        while True:
            match = re.search(pattern, query)
            if not match:
                break
            query = re.sub(pattern, replacement.format(id=replace_id), query, count=1)
            replace_id += 1

    for match in re.findall(r"{{data:(.+?)}}", query):
        query = query.replace("{{data:" + match + "}}", " ")

    for key, value in re.findall(r"{{([^}]+?)=(.*?)}}", query):
        if key == "bbox":
            query = query.replace("{{" + key + "=" + value + "}}", " ")
            continue
        query = query.replace("{{" + key + "}}", value)
        query = query.replace("{{ " + key + " }}", value)
        query = query.replace("{{" + key + "=" + value + "}}", " ")

    return query.strip()


def get_overpass_xml(query: str, converter: OverpassXMLConverter) -> ET.Element:
    try:
        query = replace_overpass_turbo_vars(query)
    except Exception:
        pass
    xml_query = converter.convert(query)
    try:
        return ET.fromstring(xml_query)
    except ET.ParseError:
        return ET.fromstring("<query/>")


def elements_equal(left: ET.Element, right: ET.Element) -> bool:
    if left.tag != right.tag or left.attrib != right.attrib or len(left) != len(right):
        return False
    return all(elements_equal(a, b) for a, b in zip(left, right))


def get_key_values(xml_tree: ET.Element) -> set[Any]:
    keys_values: set[Any] = set()
    stack = [xml_tree]
    while stack:
        node = stack.pop()
        key = node.attrib.get("k") or node.attrib.get("regk")
        value = node.attrib.get("v") or node.attrib.get("regv")
        if key:
            keys_values.add(key)
        if value:
            keys_values.add(value)
        if key and value:
            keys_values.add((key, value))
        stack.extend(list(node))
    return keys_values


def get_key_value_overlap_score(ref_xml: ET.Element, out_xml: ET.Element) -> float:
    ref_keys_values = get_key_values(ref_xml)
    out_keys_values = get_key_values(out_xml)
    if max(len(ref_keys_values), len(out_keys_values)) == 0:
        return 1.0
    overlap = len(ref_keys_values & out_keys_values)
    if overlap == 0:
        return 0.0
    return overlap / max(len(ref_keys_values), len(out_keys_values))


def get_xml_overlap_score(ref_xml: ET.Element, out_xml: ET.Element) -> float:
    remove_attrib = ["into", "from", "timeout", "k", "v", "regk", "regv"]
    ref_node_map: dict[str, list[ET.Element]] = defaultdict(list)
    num_ref_subtrees = 0
    stack = [ref_xml]
    while stack:
        node = stack.pop()
        for attrib_name in remove_attrib:
            node.attrib.pop(attrib_name, None)
        num_ref_subtrees += 1
        ref_node_map[str(node.tag) + str(node.attrib) + str(node.text)].append(node)
        stack.extend(list(node))

    stack = [out_xml]
    while stack:
        node = stack.pop()
        for attrib_name in remove_attrib:
            node.attrib.pop(attrib_name, None)
        stack.extend(list(node))

    num_equal_subtrees = 0
    stack = [out_xml]
    while stack:
        node = stack.pop()
        node_key = str(node.tag) + str(node.attrib) + str(node.text)
        for ref_subtree in ref_node_map[node_key][:]:
            if elements_equal(node, ref_subtree):
                num_equal_subtrees += 1
                ref_node_map[node_key].remove(ref_subtree)
        stack.extend(list(node))

    if num_ref_subtrees == 0:
        return 0.0
    return num_equal_subtrees / num_ref_subtrees


TRANSPORT_FAILURES = frozenset(
    {
        "connection_error",
        "server_error_timeout",
        "unknown_error",
    }
)


def is_transport_failure(value: Any) -> bool:
    return isinstance(value, str) and value in TRANSPORT_FAILURES


def ping_overpass(interpreter_url: str, timeout: float = 10.0) -> tuple[bool, str]:
    try:
        response = requests.get(
            interpreter_url,
            params={"data": "[out:json];node(1);out;"},
            timeout=timeout,
            headers=DEFAULT_HEADERS,
        )
        if response.status_code != 200:
            return False, f"HTTP {response.status_code}"
        if "elements" not in response.text:
            return False, "response missing elements"
        return True, "ok"
    except requests.Timeout:
        return False, "timeout"
    except requests.RequestException as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _partial_timeout_elements(text: str) -> list[str] | None:
    """Element ids already written when Overpass timed out. None if the body has none."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    elements = payload.get("elements")
    if not isinstance(elements, list) or not elements:
        return None
    ids: list[str] = []
    for element in elements:
        if not isinstance(element, dict) or element.get("type") in (None, "count"):
            continue
        if "id" not in element:
            continue
        ids.append(f"{element['type']}_{element['id']}")
    if not ids:
        return None
    return sorted(ids)


def _unwrap_partial(results: Any, num: int) -> tuple[Any, int, bool]:
    """A negative count is a timeout that still returned element ids."""
    if isinstance(results, list) and num < 0:
        return results, -num, True
    return results, num, False


def _is_count(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("count_")


def compute_execution_scores(
    ref_results: Any,
    ref_num: int,
    out_results: Any,
    out_num: int,
) -> tuple[int, float]:
    # Identical count queries, including a count of zero.
    if _is_count(ref_results) and _is_count(out_results):
        same = ref_results == out_results
        return int(same), float(same)
    if isinstance(ref_results, str) or isinstance(out_results, str):
        return 0, 0.0
    # Identical element sets, including both empty.
    if ref_results == out_results:
        return 1, 1.0
    if ref_num == 0 or out_num == 0:
        return 0, 0.0
    if ref_num > 0 and out_num > 0:
        overlap = len(set(ref_results) & set(out_results))
        soft = overlap / max(len(set(ref_results)), len(set(out_results)))
        return 0, soft
    return 0, 0.0


class OverpassServices:
    def __init__(self, protocol: dict[str, Any]):
        cache_dir = Path(protocol["cache_path"])
        overpass_cfg = protocol["overpass"]
        self.converter = OverpassXMLConverter(overpass_cfg["convert_url"], cache_dir)
        self.nominatim = Nominatim(
            overpass_cfg["nominatim_url"],
            cache_dir,
            place_resolution=dict(protocol.get("place_resolution") or {}),
        )
        self.overpass = Overpass(overpass_cfg["interpreter_url"], cache_dir)
        self.timeout = int(overpass_cfg.get("timeout_seconds", 60))
        self.pred_timeout = int(overpass_cfg.get("pred_timeout_seconds", self.timeout))
        self.http_timeout = int(overpass_cfg.get("http_timeout_seconds", max(self.timeout, self.pred_timeout) + 15))
        self.request_delay = float(overpass_cfg.get("request_delay_seconds", 0.05))
        self.skip_unbounded_preds = bool(overpass_cfg.get("skip_unbounded_preds", False))

    def save_caches(self) -> None:
        self.converter.save_cache()
        self.nominatim.save_cache()
        self.overpass.save_cache()

    def execute_pair(
        self,
        ref_query: str,
        out_query: str,
        bbox: str,
        *,
        skip_unbounded: bool | None = None,
    ) -> dict[str, Any]:
        ref_prepared, ref_error = prepare_query(ref_query, self.nominatim, bbox=bbox, timeout=self.timeout)
        out_prepared, out_error = prepare_query(
            out_query, self.nominatim, bbox=bbox, timeout=self.pred_timeout
        )

        result: dict[str, Any] = {
            "ref_error": ref_error,
            "out_error": out_error,
            "ref_num": None,
            "out_num": None,
            "ref_results": None,
            "out_results": None,
            "EX": 0,
            "EXSOFT": 0.0,
            "error": False,
            "transport_error": False,
            "ref_partial": False,
            "out_partial": False,
        }

        if ref_error or out_error:
            result["error"] = True
            return result

        skip = self.skip_unbounded_preds if skip_unbounded is None else skip_unbounded
        if skip and not is_geographically_bounded(out_prepared):
            result["out_error"] = {"unbounded": "skipped_unbounded_pred"}
            # EX/EXSOFT stay 0; do not count as #Errors
            return result

        time.sleep(self.request_delay)
        ref_results, ref_num = self.overpass.query(ref_prepared, timeout=self.http_timeout, store=True)
        time.sleep(self.request_delay)
        out_results, out_num = self.overpass.query(out_prepared, timeout=self.http_timeout, store=False)

        if is_transport_failure(ref_results) or is_transport_failure(out_results):
            result["ref_results"] = ref_results
            result["out_results"] = out_results
            result["ref_num"] = ref_num
            result["out_num"] = out_num
            result["error"] = True
            result["transport_error"] = True
            return result

        result["ref_results"] = ref_results
        result["out_results"] = out_results
        result["ref_num"] = ref_num
        result["out_num"] = out_num

        if isinstance(ref_results, str) and (
            ref_results.endswith("_error")
            or ref_results.startswith(("parse_", "static_", "runtime_", "server_", "connection_", "unknown_", "memory_"))
        ):
            result["error"] = True
            return result
        if isinstance(out_results, str) and (
            out_results.endswith("_error")
            or out_results.startswith(("parse_", "static_", "runtime_", "server_", "connection_", "unknown_", "memory_"))
        ):
            result["error"] = True
            return result

        ref_results, ref_num, ref_partial = _unwrap_partial(ref_results, int(ref_num))
        out_results, out_num, out_partial = _unwrap_partial(out_results, int(out_num))
        result["ref_results"] = ref_results
        result["out_results"] = out_results
        result["ref_num"] = ref_num
        result["out_num"] = out_num
        result["ref_partial"] = ref_partial
        result["out_partial"] = out_partial

        ex, exsoft = compute_execution_scores(ref_results, ref_num, out_results, out_num)
        if ref_partial or out_partial:
            # Incomplete set: keep the overlap, do not treat it as an exact match.
            result["error"] = True
            ex = 0
        result["EX"] = ex
        result["EXSOFT"] = exsoft
        return result
