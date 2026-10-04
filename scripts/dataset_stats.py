#!/usr/bin/env python3
"""Descriptive statistics for the OverpassNL dataset (train/dev/test)."""
from __future__ import annotations

import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
SPLITS = ("train", "dev", "test")

# Tag filters inside [...]  (exclude settings like [out:json], [timeout:N], [bbox:...])
SETTINGS_KEYS = {
    "out",
    "timeout",
    "maxsize",
    "date",
    "diff",
    "bbox",
    "maxsize",
}

# ["k"="v"], ["k"!="v"], ["k"~"v"], ["k"!~"v"], [k=v], [k], [!"k"], [~"k"~"v"]
TAG_EQ = re.compile(
    r'\[\s*(?P<bang>!)?\s*(?P<qk>["\'])?(?P<key>[^"\'=\]~]+)(?P=qk)?'
    r'\s*(?P<op>=|!=|~|!~)\s*'
    r'(?P<qv>["\'])?(?P<val>[^"\']*)(?P=qv)?\s*\]',
    re.I,
)
TAG_KEY_ONLY = re.compile(
    r'\[\s*(?P<bang>!)?\s*(?P<qk>["\'])(?P<key>[^"\']+)(?P=qk)\s*\]'
)
TAG_BARE_KEY = re.compile(r"\[\s*(?P<bang>!)?\s*(?P<key>[A-Za-z0-9:_:-]+)\s*\]")
TAG_REGEX_KEY = re.compile(
    r'\[\s*~\s*(?P<qk>["\'])(?P<key>[^"\']+)(?P=qk)\s*~\s*(?P=qk)(?P<val>[^"\']*)(?P=qk)\s*\]'
)

GEOCODE = re.compile(
    r'\{\{\s*geocodeArea\s*:\s*(?P<q>["\'])?(?P<name>.*?)(?P=q)?\s*\}\}',
    re.I | re.S,
)
NOMINATIM_AREA = re.compile(
    r'\{\{\s*nominatimArea\s*:\s*(?P<q>["\'])?(?P<name>.*?)(?P=q)?\s*\}\}',
    re.I | re.S,
)

# selector tokens (word boundaries; avoid matching inside strings poorly — good enough for counts)
RE_NODE = re.compile(r"(?<![A-Za-z0-9_])node(?![A-Za-z0-9_])", re.I)
RE_WAY = re.compile(r"(?<![A-Za-z0-9_])way(?![A-Za-z0-9_])", re.I)
RE_REL = re.compile(r"(?<![A-Za-z0-9_])relation(?![A-Za-z0-9_])", re.I)
RE_NWR = re.compile(r"(?<![A-Za-z0-9_])nwr(?![A-Za-z0-9_])", re.I)
RE_BBOX = re.compile(r"\{\{\s*bbox\s*\}\}", re.I)
RE_GEOCODE_ANY = re.compile(r"\{\{\s*geocodeArea\s*:", re.I)
RE_UNION = re.compile(r"\(\s*(?:node|way|relation|nwr|area|\.)", re.I)
RE_RECURSE = re.compile(r">\s*;")
RE_AROUND = re.compile(r"\(\s*around\s*:", re.I)
RE_POLY = re.compile(r"\(\s*poly\s*:", re.I)


def load_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def summarize(nums: list[float | int]) -> dict:
    if not nums:
        return {"n": 0}
    return {
        "n": len(nums),
        "mean": statistics.mean(nums),
        "median": statistics.median(nums),
        "min": min(nums),
        "max": max(nums),
        "stdev": statistics.pstdev(nums) if len(nums) > 1 else 0.0,
    }


def extract_tags(query: str) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    keys: list[str] = []
    values: list[str] = []
    pairs: list[tuple[str, str]] = []
    # strip settings headers roughly: [out:...], [timeout:...], [bbox:...]
    q = re.sub(r"\[\s*out\s*:[^\]]*\]", " ", query, flags=re.I)
    q = re.sub(r"\[\s*timeout\s*:\s*\d+\s*\]", " ", q, flags=re.I)
    q = re.sub(r"\[\s*maxsize\s*:\s*\d+\s*\]", " ", q, flags=re.I)
    q = re.sub(r"\[\s*bbox\s*:[^\]]*\]", " ", q, flags=re.I)
    q = re.sub(r"\[\s*date\s*:[^\]]*\]", " ", q, flags=re.I)
    q = re.sub(r"\[\s*diff\s*:[^\]]*\]", " ", q, flags=re.I)

    for m in TAG_EQ.finditer(q):
        key = m.group("key").strip()
        val = m.group("val").strip()
        if key.lower() in SETTINGS_KEYS:
            continue
        keys.append(key)
        if val != "":
            values.append(val)
            pairs.append((key, val))

    for m in TAG_KEY_ONLY.finditer(q):
        key = m.group("key").strip()
        if key.lower() in SETTINGS_KEYS:
            continue
        keys.append(key)

    for m in TAG_BARE_KEY.finditer(q):
        key = m.group("key").strip()
        if key.lower() in SETTINGS_KEYS:
            continue
        if key.lower() in {"out", "timeout", "maxsize"}:
            continue
        keys.append(key)

    for m in TAG_REGEX_KEY.finditer(q):
        key = m.group("key").strip()
        val = m.group("val").strip()
        keys.append(key)
        if val:
            values.append(val)
            pairs.append((key, val))

    return keys, values, pairs


def is_noise_value(val: str) -> bool:
    """Values that are real Overpass syntax but uninformative in a thesis top-20."""
    v = val.strip()
    if v in {".*", ".", ".+", "^", "$", ".*?", ".?"}:
        return True
    # lone regex character classes / anchors
    if re.fullmatch(r"[.\\^$*+?()|\[\]{}]+", v):
        return True
    return False


def is_poi_like_value(val: str) -> bool:
    """Keep alphabetic OSM-style values; drop yes/no, bare integers, regex noise."""
    if is_noise_value(val):
        return False
    v = val.strip()
    if v.lower() in {"yes", "no", "true", "false"}:
        return False
    if re.fullmatch(r"\d+", v):
        return False  # mostly admin_level / ref numerals
    # require at least one letter (restaurant, cycleway, administrative, …)
    return bool(re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", v))


def normalize_place(name: str) -> str:
    """Case-fold for aggregation; keep a readable display form (title-ish)."""
    n = " ".join(name.strip().split())
    return n.casefold()


def display_place(name: str) -> str:
    return " ".join(name.strip().split())


def extract_places(query: str) -> list[str]:
    places = []
    for rx in (GEOCODE, NOMINATIM_AREA):
        for m in rx.finditer(query):
            name = (m.group("name") or "").strip().strip("\"'")
            if name:
                places.append(display_place(name))
    return places


def has_union(query: str) -> bool:
    # A union is a parenthesized group with multiple statements separated by ;
    # Heuristic: "(...;...;)" containing at least two selector-like statements
    for m in re.finditer(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)", query):
        body = m.group(1)
        stmts = [s.strip() for s in body.split(";") if s.strip()]
        sel = sum(
            1
            for s in stmts
            if re.match(r"^(node|way|relation|nwr|area|\.)", s, re.I)
            or re.match(r"^(node|way|relation|nwr)\b", s, re.I)
        )
        if sel >= 2:
            return True
    return False


def analyze_split(split: str) -> dict:
    nls = load_lines(DATASET / f"dataset.{split}.nl")
    queries = load_lines(DATASET / f"dataset.{split}.query")
    bboxes = load_lines(DATASET / f"dataset.{split}.bbox")
    assert len(nls) == len(queries) == len(bboxes), split

    nl_words = [word_count(x) for x in nls]
    nl_chars = [len(x) for x in nls]
    q_chars = [len(x) for x in queries]
    q_lines = [x.count("\n") + 1 for x in queries]

    key_c: Counter[str] = Counter()
    val_c: Counter[str] = Counter()
    pair_c: Counter[tuple[str, str]] = Counter()
    place_c: Counter[str] = Counter()

    syn = Counter()
    n = len(nls)
    for q in queries:
        keys, vals, pairs = extract_tags(q)
        key_c.update(keys)
        val_c.update(vals)
        pair_c.update(pairs)
        place_c.update(extract_places(q))

        if RE_NODE.search(q):
            syn["node"] += 1
        if RE_WAY.search(q):
            syn["way"] += 1
        if RE_REL.search(q):
            syn["relation"] += 1
        if RE_NWR.search(q):
            syn["nwr"] += 1
        if RE_BBOX.search(q):
            syn["bbox"] += 1
        if RE_GEOCODE_ANY.search(q):
            syn["geocodeArea"] += 1
        if has_union(q):
            syn["union"] += 1
        if RE_RECURSE.search(q):
            syn["recurse"] += 1
        if RE_AROUND.search(q):
            syn["around"] += 1
        if RE_POLY.search(q):
            syn["poly"] += 1

    return {
        "split": split,
        "n": n,
        "nl_words": summarize(nl_words),
        "nl_chars": summarize(nl_chars),
        "q_chars": summarize(q_chars),
        "q_lines": summarize(q_lines),
        "keys": key_c,
        "values": val_c,
        "pairs": pair_c,
        "places": place_c,
        "syntax": syn,
        "unique_keys": len(key_c),
        "unique_values": len(val_c),
        "unique_places": len(place_c),
        "tag_occurrences": sum(key_c.values()),
        "value_occurrences": sum(val_c.values()),
    }


def pct(x: int, n: int) -> str:
    return f"{100.0 * x / n:.1f}%" if n else "n/a"


def print_summary_block(title: str, s: dict) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    nw, nc, qc = s["nl_words"], s["nl_chars"], s["q_chars"]
    print(f"Examples: {s['n']}")
    print(
        f"NL word count     mean={nw['mean']:.2f}  median={nw['median']:.1f}  "
        f"min={nw['min']}  max={nw['max']}  stdev={nw['stdev']:.2f}"
    )
    print(
        f"NL char length    mean={nc['mean']:.2f}  median={nc['median']:.1f}  "
        f"min={nc['min']}  max={nc['max']}"
    )
    print(
        f"Query char length mean={qc['mean']:.2f}  median={qc['median']:.1f}  "
        f"min={qc['min']}  max={qc['max']}  stdev={qc['stdev']:.2f}"
    )
    print(
        f"Unique keys={s['unique_keys']}  Unique values={s['unique_values']}  "
        f"Tag occurrences={s['tag_occurrences']}  Place names (geocode)={s['unique_places']}"
    )


def print_top(counter: Counter, k: int = 20, label: str = "") -> None:
    print(f"\nTop {k} {label}:")
    total = sum(counter.values()) or 1
    for i, (item, cnt) in enumerate(counter.most_common(k), 1):
        if isinstance(item, tuple):
            text = f'{item[0]}="{item[1]}"'
        else:
            text = str(item)
        print(f"  {i:2d}. {text:42s}  {cnt:6d}  ({100.0 * cnt / total:5.2f}%)")


def print_place_top(places: Counter[str], k: int = 20) -> None:
    """Aggregate case variants; show UTF-8 names (not \\u escapes)."""
    # canonical display = most frequent original spelling per casefold key
    by_fold: dict[str, Counter[str]] = {}
    for name, cnt in places.items():
        by_fold.setdefault(normalize_place(name), Counter())[name] += cnt
    merged: list[tuple[str, int, list[str]]] = []
    for fold, spellings in by_fold.items():
        total = sum(spellings.values())
        canon = spellings.most_common(1)[0][0]
        variants = [s for s, _ in spellings.most_common() if s != canon]
        merged.append((canon, total, variants))
    merged.sort(key=lambda t: -t[1])
    grand = sum(c for _, c, _ in merged) or 1
    print(f"\nTop {k} geocode places (case-normalized; UTF-8):")
    for i, (canon, cnt, variants) in enumerate(merged[:k], 1):
        extra = f"  [also: {', '.join(variants[:3])}]" if variants else ""
        print(f"  {i:2d}. {canon:42s}  {cnt:6d}  ({100.0 * cnt / grand:5.2f}%){extra}")


def main() -> None:
    out_path = ROOT / "dataset_stats_report.txt"
    # Write UTF-8 report directly so accents/Cyrillic are readable in the file.
    report = open(out_path, "w", encoding="utf-8", newline="\n")

    class Tee:
        def write(self, s: str) -> int:
            sys.__stdout__.write(s)
            report.write(s)
            return len(s)

        def flush(self) -> None:
            sys.__stdout__.flush()
            report.flush()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.stdout = Tee()  # type: ignore

    print("OverpassNL descriptive statistics")
    print(f"Dataset dir: {DATASET}")
    print(f"Report file: {out_path}")

    results = [analyze_split(sp) for sp in SPLITS]

    # Combined corpus
    all_keys: Counter[str] = Counter()
    all_vals: Counter[str] = Counter()
    all_pairs: Counter[tuple[str, str]] = Counter()
    all_places: Counter[str] = Counter()
    all_syn: Counter[str] = Counter()
    total_n = 0
    all_nl_words: list[int] = []
    all_nl_chars: list[int] = []
    all_q_chars: list[int] = []

    for sp in SPLITS:
        nls = load_lines(DATASET / f"dataset.{sp}.nl")
        queries = load_lines(DATASET / f"dataset.{sp}.query")
        all_nl_words.extend(word_count(x) for x in nls)
        all_nl_chars.extend(len(x) for x in nls)
        all_q_chars.extend(len(x) for x in queries)

    for r in results:
        all_keys.update(r["keys"])
        all_vals.update(r["values"])
        all_pairs.update(r["pairs"])
        all_places.update(r["places"])
        all_syn.update(r["syntax"])
        total_n += r["n"]

    print("\n" + "#" * 72)
    print("SIZE PER SPLIT")
    print("#" * 72)
    for r in results:
        print(f"  {r['split']:5s}: {r['n']:5d} examples")
    print(f"  {'ALL':5s}: {total_n:5d} examples")

    for r in results:
        print_summary_block(f"Split: {r['split'].upper()}", r)
        syn = r["syntax"]
        n = r["n"]
        print("\nSyntax frequencies (queries containing …):")
        for name in (
            "node",
            "way",
            "relation",
            "nwr",
            "bbox",
            "geocodeArea",
            "union",
            "recurse",
            "around",
            "poly",
        ):
            print(f"  {name:12s}: {syn[name]:5d} / {n}  ({pct(syn[name], n)})")

    print_summary_block(
        "CORPUS (train+dev+test)",
        {
            "n": total_n,
            "nl_words": summarize(all_nl_words),
            "nl_chars": summarize(all_nl_chars),
            "q_chars": summarize(all_q_chars),
            "unique_keys": len(all_keys),
            "unique_values": len(all_vals),
            "unique_places": len(all_places),
            "tag_occurrences": sum(all_keys.values()),
            "value_occurrences": sum(all_vals.values()),
        },
    )
    print("\nSyntax frequencies (corpus; a query counted once per split membership):")
    # Recompute syntax on full corpus properly
    syn_all: Counter[str] = Counter()
    for sp in SPLITS:
        for q in load_lines(DATASET / f"dataset.{sp}.query"):
            if RE_NODE.search(q):
                syn_all["node"] += 1
            if RE_WAY.search(q):
                syn_all["way"] += 1
            if RE_REL.search(q):
                syn_all["relation"] += 1
            if RE_NWR.search(q):
                syn_all["nwr"] += 1
            if RE_BBOX.search(q):
                syn_all["bbox"] += 1
            if RE_GEOCODE_ANY.search(q):
                syn_all["geocodeArea"] += 1
            if has_union(q):
                syn_all["union"] += 1
            if RE_RECURSE.search(q):
                syn_all["recurse"] += 1
            if RE_AROUND.search(q):
                syn_all["around"] += 1
            if RE_POLY.search(q):
                syn_all["poly"] += 1
    for name in (
        "node",
        "way",
        "relation",
        "nwr",
        "bbox",
        "geocodeArea",
        "union",
        "recurse",
        "around",
        "poly",
    ):
        print(f"  {name:12s}: {syn_all[name]:5d} / {total_n}  ({pct(syn_all[name], total_n)})")

    # Both / either geography
    both = either = neither = bbox_only = geo_only = 0
    for sp in SPLITS:
        for q in load_lines(DATASET / f"dataset.{sp}.query"):
            b = bool(RE_BBOX.search(q))
            g = bool(RE_GEOCODE_ANY.search(q))
            if b and g:
                both += 1
            elif b:
                bbox_only += 1
            elif g:
                geo_only += 1
            else:
                neither += 1
            if b or g:
                either += 1
    print("\nGeography binding:")
    print(f"  {{bbox}} only:        {bbox_only:5d} ({pct(bbox_only, total_n)})")
    print(f"  geocodeArea only:   {geo_only:5d} ({pct(geo_only, total_n)})")
    print(f"  both:               {both:5d} ({pct(both, total_n)})")
    print(f"  neither:            {neither:5d} ({pct(neither, total_n)})")
    print(f"  either bbox|geo:    {either:5d} ({pct(either, total_n)})")

    print_top(all_keys, 20, "OSM keys (all tag filters)")

    print(
        "\nNote on raw value lists: tokens like .*, ., yes, no, and digits (8, 6, 4)\n"
        "are frequent but mostly regex wildcards, boolean flags, or admin_level\n"
        "numerals — not POI types. Prefer the filtered / pair tables below for thesis text."
    )

    noise = Counter({k: v for k, v in all_vals.items() if is_noise_value(k)})
    bools = Counter({k: v for k, v in all_vals.items() if k.lower() in {"yes", "no"}})
    nums = Counter({k: v for k, v in all_vals.items() if re.fullmatch(r"\d+", k)})
    print("\nNoise / structural value buckets (for interpretation, not ranking):")
    print(f"  regex wildcards (.*, ., …): {sum(noise.values())} occurrences, {len(noise)} distinct")
    print(f"  yes/no booleans:            {sum(bools.values())} occurrences")
    print(f"  pure integers:              {sum(nums.values())} occurrences "
          f"(mostly admin_level / refs); top ints: {nums.most_common(5)}")

    poi_vals = Counter({k: v for k, v in all_vals.items() if is_poi_like_value(k)})
    print_top(
        poi_vals,
        20,
        "OSM values — thesis list (letters required; drop regex/yes-no/integers)",
    )

    print_top(all_pairs, 20, 'OSM key="value" pairs (most informative)')

    # Highlight amenity=* and highway=* specifically
    amenity_pairs = Counter({kv: c for kv, c in all_pairs.items() if kv[0] == "amenity" and is_poi_like_value(kv[1])})
    highway_pairs = Counter({kv: c for kv, c in all_pairs.items() if kv[0] == "highway" and is_poi_like_value(kv[1])})
    print_top(amenity_pairs, 15, 'amenity="…" pairs')
    print_top(highway_pairs, 15, 'highway="…" pairs')

    print_place_top(all_places, 20)

    # Heavy-tail sketch: how many keys account for 50% / 80% of mass
    cum = 0
    total_occ = sum(all_keys.values()) or 1
    for thr_label, thr in (("50%", 0.5), ("80%", 0.8), ("90%", 0.9)):
        cum = 0
        k = 0
        for _, c in all_keys.most_common():
            cum += c
            k += 1
            if cum / total_occ >= thr:
                print(f"\nHeavy tail: top {k} keys cover {thr_label} of key occurrences "
                      f"({cum}/{total_occ})")
                break

    cum = 0
    total_v = sum(all_vals.values()) or 1
    for thr_label, thr in (("50%", 0.5), ("80%", 0.8)):
        cum = 0
        k = 0
        for _, c in all_vals.most_common():
            cum += c
            k += 1
            if cum / total_v >= thr:
                print(f"Heavy tail: top {k} values cover {thr_label} of value occurrences "
                      f"({cum}/{total_v})")
                break

    print(f"\nDone. Unique keys={len(all_keys)}, unique values={len(all_vals)}, "
          f"unique geocode places={len(all_places)}")
    print(f"UTF-8 report written to {out_path}")
    sys.stdout = sys.__stdout__
    report.close()


if __name__ == "__main__":
    main()
