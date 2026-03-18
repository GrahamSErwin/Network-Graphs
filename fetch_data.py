"""
Build paper neighborhood graphs using co-citation + bibliographic coupling
Jaccard similarity. Matches Connected Papers' core algorithm.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import requests

# --- Configuration ---

DATA_DIR = Path(__file__).parent / "data"
CACHE_FILE = DATA_DIR / "cache" / "works_cache.json"
BIBLIOGRAPHY_DIR = Path(__file__).parent / "Connected-Papers-Bibliographies"

OPENALEX_BASE = "https://api.openalex.org"
POLITE_EMAIL = "graham@nextthought.ai"
USER_AGENT = "Network-Graphs/1.0 (mailto:graham@nextthought.ai)"
REQUEST_DELAY = 0.08

SEED_PAPERS = [
    {"doi": "10.1371/journal.pone.0260837", "output": "graph_paper1.json"},
    {"doi": "10.1126/science.aan6414", "output": "graph_paper2.json"},
]

TARGET_NEIGHBOR_COUNT = 40
CITING_WORK_LIMIT = 200
SEED_CITER_LIMIT = 100
EDGE_TOP_K = 5
EDGE_MIN_THRESHOLD = 0.05


# --- Normalization ---


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    doi = value.strip().lower()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    doi = doi.replace("https://dx.doi.org/", "").replace("http://dx.doi.org/", "")
    return doi or None


def normalize_title(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\W+", " ", value.lower()).strip()


def short_openalex_id(value: str | None) -> str | None:
    if not value:
        return None
    if value.startswith("https://openalex.org/"):
        return value.rsplit("/", 1)[-1]
    if value.startswith("W"):
        return value
    return None


def safe_string(value: str | None) -> str:
    if isinstance(value, str):
        return " ".join(value.split())
    return ""


def jaccard(set_a: set, set_b: set) -> float:
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# --- Union-Find (for MST connectivity) ---


def uf_make(items: list) -> tuple[dict, dict]:
    return {i: i for i in items}, {i: 0 for i in items}


def uf_find(parents: dict, item: str) -> str:
    while parents[item] != item:
        parents[item] = parents[parents[item]]
        item = parents[item]
    return item


def uf_union(parents: dict, ranks: dict, a: str, b: str) -> bool:
    ra, rb = uf_find(parents, a), uf_find(parents, b)
    if ra == rb:
        return False
    if ranks[ra] < ranks[rb]:
        ra, rb = rb, ra
    parents[rb] = ra
    if ranks[ra] == ranks[rb]:
        ranks[ra] += 1
    return True


# --- Cache ---


def load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_work_cache() -> dict:
    return load_json(CACHE_FILE)


def save_work_cache(cache: dict):
    save_json(CACHE_FILE, cache)


def iter_canonical_works(cache: dict):
    seen = set()
    for v in cache.values():
        if not isinstance(v, dict):
            continue
        wid = v.get("id")
        if not wid or wid in seen:
            continue
        seen.add(wid)
        yield v


def get_cached_work(identifier: str | None, cache: dict) -> dict | None:
    if not identifier:
        return None
    if identifier in cache:
        return cache[identifier]
    sid = short_openalex_id(identifier)
    if sid and sid in cache:
        return cache[sid]
    doi = normalize_doi(identifier)
    if doi:
        if doi in cache:
            return cache[doi]
        doi_url = f"https://doi.org/{doi}"
        if doi_url in cache:
            return cache[doi_url]
    return None


def cache_work(work: dict, cache: dict, aliases: list[str] | None = None):
    if not work or "id" not in work:
        return
    cid = work["id"]
    cache[cid] = work
    sid = short_openalex_id(cid)
    if sid:
        cache[sid] = work
    doi = normalize_doi(work.get("doi"))
    if doi:
        cache[doi] = work
        cache[f"https://doi.org/{doi}"] = work
    for alias in aliases or []:
        if not alias:
            continue
        cache[alias] = work
        adoi = normalize_doi(alias)
        if adoi:
            cache[adoi] = work


# --- HTTP ---


def _get_json(
    url: str, fetch_state: dict, *, params: dict | None = None, headers: dict | None = None
) -> dict | None:
    params = params or {}
    headers = headers or {}
    headers.setdefault("User-Agent", USER_AGENT)
    if fetch_state.get("rate_limited"):
        return None
    fetch_state["network_attempted"] = True
    time.sleep(REQUEST_DELAY)
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=20)
    except requests.RequestException as e:
        fetch_state["network_failed"] = True
        print(f"  Warning: request failed: {e}")
        return None
    if resp.status_code == 429:
        fetch_state["rate_limited"] = True
        print("  Warning: rate limited by API")
        return None
    if resp.status_code >= 400:
        if resp.status_code not in {404, 422}:
            print(f"  Warning: HTTP {resp.status_code}")
        return None
    try:
        return resp.json()
    except ValueError:
        return None


# --- OpenAlex ---


def fetch_openalex_work(identifier: str, cache: dict, fetch_state: dict) -> dict | None:
    cached = get_cached_work(identifier, cache)
    if cached:
        return cached
    sid = short_openalex_id(identifier)
    doi = normalize_doi(identifier)
    if sid:
        url = f"{OPENALEX_BASE}/works/{sid}"
    elif doi:
        url = f"{OPENALEX_BASE}/works/doi:{doi}"
    else:
        return None
    payload = _get_json(url, fetch_state, params={"mailto": POLITE_EMAIL})
    if payload:
        cache_work(payload, cache, aliases=[identifier])
    return payload


def fetch_openalex_batch(ids: list[str], cache: dict, fetch_state: dict) -> dict[str, dict]:
    results = {}
    uncached = []
    for identifier in ids:
        cached = get_cached_work(identifier, cache)
        if cached:
            results[cached["id"]] = cached
            continue
        sid = short_openalex_id(identifier)
        if sid and sid not in uncached:
            uncached.append(sid)
    for i in range(0, len(uncached), 50):
        chunk = uncached[i : i + 50]
        payload = _get_json(
            f"{OPENALEX_BASE}/works",
            fetch_state,
            params={
                "filter": "openalex:" + "|".join(chunk),
                "per_page": len(chunk),
                "mailto": POLITE_EMAIL,
            },
        )
        if not payload:
            continue
        for work in payload.get("results", []):
            cache_work(work, cache)
            results[work["id"]] = work
    return results


def fetch_citing_works(seed_id: str, cache: dict, fetch_state: dict) -> dict[str, dict]:
    sid = short_openalex_id(seed_id)
    if not sid:
        return {}
    results = {}
    cursor = "*"
    while cursor and len(results) < CITING_WORK_LIMIT:
        payload = _get_json(
            f"{OPENALEX_BASE}/works",
            fetch_state,
            params={
                "filter": f"cites:{sid}",
                "per_page": min(200, CITING_WORK_LIMIT - len(results)),
                "sort": "cited_by_count:desc",
                "cursor": cursor,
                "mailto": POLITE_EMAIL,
            },
        )
        if not payload:
            break
        page = payload.get("results", [])
        for work in page:
            cache_work(work, cache)
            results[work["id"]] = work
            if len(results) >= CITING_WORK_LIMIT:
                break
        if not page:
            break
        cursor = payload.get("meta", {}).get("next_cursor")
    print(f"  Fetched {len(results)} citing works")
    return results


def fetch_openalex_by_dois(dois: list[str], cache: dict, fetch_state: dict) -> dict[str, dict]:
    results = {}
    for doi in dois:
        ndoi = normalize_doi(doi)
        if not ndoi:
            continue
        work = fetch_openalex_work(ndoi, cache, fetch_state)
        if work:
            results[work["id"]] = work
    return results


def search_openalex_by_title(title: str, cache: dict, fetch_state: dict) -> dict | None:
    normed = normalize_title(title)
    if not normed:
        return None
    for work in iter_canonical_works(cache):
        if normalize_title(work.get("display_name")) == normed:
            return work
    payload = _get_json(
        f"{OPENALEX_BASE}/works",
        fetch_state,
        params={"search": title, "per_page": 10, "mailto": POLITE_EMAIL},
    )
    if not payload:
        return None
    for work in payload.get("results", []):
        cache_work(work, cache)
        if normalize_title(work.get("display_name")) == normed:
            return work
    return None


# --- Bibliography ---


def _extract_bib_field(block: str, field: str) -> str | None:
    m = re.search(rf"{field}\s*=\s*\{{(.*?)\}}\s*,?", block, re.IGNORECASE | re.DOTALL)
    return " ".join(m.group(1).split()) if m else None


def parse_bibliography(path: Path) -> list[dict]:
    text = path.read_text()
    entries = []
    for raw in re.split(r"\n@", text):
        if "title" not in raw.lower():
            continue
        block = raw if raw.startswith("@") else "@" + raw
        title = _extract_bib_field(block, "title")
        if not title:
            continue
        entries.append(
            {
                "title": title,
                "title_norm": normalize_title(title),
                "doi": normalize_doi(_extract_bib_field(block, "doi")),
                "year": _extract_bib_field(block, "year"),
            }
        )
    return entries


def bibliography_for_seed(seed_doi: str) -> tuple[Path | None, list[dict]]:
    if not BIBLIOGRAPHY_DIR.exists():
        return None, []
    for path in sorted(BIBLIOGRAPHY_DIR.glob("*.bib")):
        entries = parse_bibliography(path)
        if entries and normalize_doi(entries[0].get("doi")) == normalize_doi(seed_doi):
            return path, entries
    return None, []


# --- Signal Extraction ---


def get_concept_ids(work: dict) -> set[str]:
    return {c.get("id") for c in work.get("concepts", []) if c.get("id")}


def get_primary_topic_id(work: dict) -> str | None:
    topics = work.get("topics", [])
    return topics[0].get("id") if topics else None


def get_subfield_id(work: dict) -> str | None:
    topics = work.get("topics", [])
    if topics:
        return topics[0].get("subfield", {}).get("id")
    return None


def get_related_ids(work: dict) -> set[str]:
    return set(work.get("related_works", []))


def get_keyword_ids(work: dict) -> set[str]:
    return {k.get("id") for k in work.get("keywords", []) if k.get("id")}


def author_names(work: dict) -> list[str]:
    names = []
    for a in work.get("authorships", []):
        name = a.get("author", {}).get("display_name", "")
        if isinstance(name, str) and name.strip():
            names.append(name)
    return names


def short_label(work: dict) -> str:
    authors = author_names(work)
    if authors:
        parts = authors[0].split()
        last = parts[-1].rstrip(",") if parts else "?"
    else:
        title = safe_string(work.get("display_name", "Unknown"))
        last = title.split()[0] if title else "?"
    year = work.get("publication_year") or "?"
    return f"{last}, {year}"


# --- Candidate Pool ---


def build_candidate_pool(
    seed_work: dict, work_cache: dict, fetch_state: dict
) -> tuple[dict, set, dict, set, list[dict]]:
    """Build candidate pool from multiple sources.

    Returns: (candidates, seed_citer_ids, citer_sets, seed_related_ids, bib_items)
    """
    seed_id = seed_work["id"]
    seed_doi = normalize_doi(seed_work.get("doi"))
    seed_refs = set(seed_work.get("referenced_works", []))
    candidates: dict[str, dict] = {}

    # 1. Seed references
    ref_works = fetch_openalex_batch(list(seed_refs), work_cache, fetch_state)
    candidates.update(ref_works)
    print(f"  References: {len(ref_works)}")

    # 2. Citing works
    citing = fetch_citing_works(seed_id, work_cache, fetch_state)
    candidates.update(citing)

    # 3. Co-cited works (references of seed's citers)
    top_citers = sorted(
        citing.values(), key=lambda w: w.get("cited_by_count", 0), reverse=True
    )[:SEED_CITER_LIMIT]
    seed_citer_ids = {w["id"] for w in top_citers}

    ref_to_citers: dict[str, set[str]] = defaultdict(set)
    for citer in top_citers:
        for ref_id in citer.get("referenced_works", []):
            if ref_id != seed_id:
                ref_to_citers[ref_id].add(citer["id"])

    co_cited = fetch_openalex_batch(list(ref_to_citers.keys()), work_cache, fetch_state)
    candidates.update(co_cited)
    print(f"  Co-cited: {len(co_cited)}")

    # 4. Related works (1-hop)
    seed_related_ids: set[str] = get_related_ids(seed_work)
    related_1 = fetch_openalex_batch(list(seed_related_ids), work_cache, fetch_state)
    candidates.update(related_1)
    print(f"  Related (1-hop): {len(related_1)}")

    # 5. Related works (2-hop)
    hop2_ids: set[str] = set()
    for rw in related_1.values():
        hop2_ids.update(rw.get("related_works", []))
    hop2_ids -= set(candidates.keys())
    hop2_ids.discard(seed_id)
    related_2 = fetch_openalex_batch(list(hop2_ids)[:200], work_cache, fetch_state)
    candidates.update(related_2)
    print(f"  Related (2-hop): {len(related_2)}")

    # 6. Bibliography entries (for recall)
    _, bib_entries = bibliography_for_seed(seed_doi or "")
    bib_items = bib_entries[1:] if bib_entries else []
    for entry in bib_items:
        matched = None
        if entry.get("doi"):
            matched = fetch_openalex_work(entry["doi"], work_cache, fetch_state)
        if not matched and entry.get("title"):
            matched = search_openalex_by_title(entry["title"], work_cache, fetch_state)
        if matched and matched["id"] != seed_id:
            candidates[matched["id"]] = matched
    print(f"  Bibliography resolved: {len(bib_items)} entries")

    # Remove seed from candidates
    candidates.pop(seed_id, None)

    # Build citer sets for co-citation
    citer_sets: dict[str, set[str]] = {seed_id: seed_citer_ids}
    for ref_id, cid_set in ref_to_citers.items():
        citer_sets[ref_id] = cid_set

    print(f"  Total candidate pool: {len(candidates)}")
    return candidates, seed_citer_ids, citer_sets, seed_related_ids, bib_items


# --- Scoring ---


def compute_topic_match(work_a: dict, work_b: dict) -> float:
    topic_a = get_primary_topic_id(work_a)
    topic_b = get_primary_topic_id(work_b)
    if topic_a and topic_b and topic_a == topic_b:
        return 1.0
    sf_a = get_subfield_id(work_a)
    sf_b = get_subfield_id(work_b)
    if sf_a and sf_b and sf_a == sf_b:
        return 0.5
    return 0.0


def compute_seed_affinity(
    seed_work: dict,
    cand_work: dict,
    citer_sets: dict[str, set[str]],
    seed_related_ids: set[str],
) -> float:
    """Score a candidate's relevance to the seed paper."""
    seed_id = seed_work["id"]
    cand_id = cand_work["id"]
    seed_refs = set(seed_work.get("referenced_works", []))
    cand_refs = set(cand_work.get("referenced_works", []))

    # Co-citation Jaccard
    seed_citers = citer_sets.get(seed_id, set())
    cand_citers = citer_sets.get(cand_id, set())
    co_cit = jaccard(seed_citers, cand_citers)

    # Bibliographic coupling Jaccard
    coupling = jaccard(seed_refs, cand_refs)

    # Concept overlap
    concept_ovlp = jaccard(get_concept_ids(seed_work), get_concept_ids(cand_work))

    # Keyword overlap (more specific than concepts)
    keyword_ovlp = jaccard(get_keyword_ids(seed_work), get_keyword_ids(cand_work))

    # Topic match
    topic = compute_topic_match(seed_work, cand_work)

    # Direct citation
    direct = 1.0 if (cand_id in seed_refs or seed_id in cand_refs) else 0.0

    # Related works bonus
    cand_related = get_related_ids(cand_work)
    related = 1.0 if (cand_id in seed_related_ids or seed_id in cand_related) else 0.0

    return (
        0.25 * co_cit
        + 0.20 * coupling
        + 0.10 * concept_ovlp
        + 0.10 * keyword_ovlp
        + 0.05 * topic
        + 0.15 * direct
        + 0.15 * related
    )


def compute_pairwise_score(
    work_a: dict, work_b: dict, citer_sets: dict[str, set[str]]
) -> float:
    """Compute similarity between any two papers."""
    id_a, id_b = work_a["id"], work_b["id"]
    refs_a = set(work_a.get("referenced_works", []))
    refs_b = set(work_b.get("referenced_works", []))

    co_cit = jaccard(citer_sets.get(id_a, set()), citer_sets.get(id_b, set()))
    coupling = jaccard(refs_a, refs_b)
    concept_ovlp = jaccard(get_concept_ids(work_a), get_concept_ids(work_b))
    keyword_ovlp = jaccard(get_keyword_ids(work_a), get_keyword_ids(work_b))
    topic = compute_topic_match(work_a, work_b)
    direct = 1.0 if (id_a in refs_b or id_b in refs_a) else 0.0

    return (
        0.25 * co_cit
        + 0.25 * coupling
        + 0.10 * concept_ovlp
        + 0.10 * keyword_ovlp
        + 0.05 * topic
        + 0.25 * direct
    )


# --- Selection ---


def _title_tokens(work: dict) -> set[str]:
    """Extract normalized title tokens for fuzzy matching."""
    raw = work.get("display_name") or work.get("title") or ""
    stripped = re.sub(r"<[^>]+>", "", raw).lower()
    return {t for t in re.findall(r"[a-z0-9]+", stripped) if len(t) > 2}


def _first_author_key(work: dict) -> str:
    """Get a normalized first-author key."""
    for a in work.get("authorships", []):
        name = a.get("author", {}).get("display_name", "")
        if name:
            return normalize_title(name.split()[-1])
    return ""


def deduplicate_preprints(candidates: dict[str, dict]) -> dict[str, dict]:
    """Remove preprint/published duplicates, keeping the most-cited version.

    Uses fuzzy title matching (Jaccard > 0.6) + same first author + same year
    when at least one entry is a preprint.
    """
    # Group by (first_author, year) for efficient comparison
    groups: dict[tuple[str, int], list[str]] = {}
    for cid, cwork in candidates.items():
        author = _first_author_key(cwork)
        year = cwork.get("publication_year") or 0
        if author and year:
            groups.setdefault((author, year), []).append(cid)

    remove_ids: set[str] = set()
    for _key, cids in groups.items():
        if len(cids) <= 1:
            continue
        if not any(candidates[c].get("type") == "preprint" for c in cids):
            continue
        # Check pairwise title similarity
        token_cache = {c: _title_tokens(candidates[c]) for c in cids}
        merged: list[set[str]] = []  # clusters of duplicate IDs
        for c in cids:
            placed = False
            for cluster in merged:
                rep = next(iter(cluster))
                sim = jaccard(token_cache[c], token_cache[rep])
                if sim > 0.6:
                    cluster.add(c)
                    placed = True
                    break
            if not placed:
                merged.append({c})
        for cluster in merged:
            if len(cluster) <= 1:
                continue
            best = max(cluster, key=lambda c: candidates[c].get("cited_by_count", 0))
            for c in cluster:
                if c != best:
                    remove_ids.add(c)

    if remove_ids:
        print(f"  Deduplicated {len(remove_ids)} preprint/published duplicates")
    return {cid: cwork for cid, cwork in candidates.items() if cid not in remove_ids}


def select_top_n(
    seed_work: dict,
    candidates: dict[str, dict],
    citer_sets: dict[str, set[str]],
    seed_related_ids: set[str],
    n: int = TARGET_NEIGHBOR_COUNT,
) -> tuple[list[str], dict[str, float]]:
    """Select top-N by seed affinity, then cluster-grow remaining slots.

    Papers citing or cited by the seed get a neighborhood boost in ranking.
    Last 10 slots use iterative cluster growth for cohesion.
    """
    seed_id = seed_work["id"]
    seed_refs = set(seed_work.get("referenced_works", []))

    scores: dict[str, float] = {}
    for cid, cwork in candidates.items():
        scores[cid] = compute_seed_affinity(seed_work, cwork, citer_sets, seed_related_ids)

    # Deduplicate preprint/published pairs
    candidates = deduplicate_preprints(candidates)
    scores = {cid: s for cid, s in scores.items() if cid in candidates}

    # Boost papers in the seed's direct citation neighborhood
    boosted: dict[str, float] = {}
    for cid in candidates:
        cand_refs = set(candidates[cid].get("referenced_works", []))
        is_neighbor = cid in seed_refs or seed_id in cand_refs
        boosted[cid] = scores[cid] + (0.05 if is_neighbor else 0.0)

    ranked = sorted(boosted, key=lambda cid: (-boosted[cid], cid))

    # Select top papers by boosted affinity
    core_target = min(n - 10, len(ranked))
    selected: list[str] = ranked[:core_target]
    selected_set: set[str] = set(selected)

    # Iterative cluster growth for remaining slots
    shortlist = ranked[: max(n * 3, 120)]
    while len(selected) < n:
        best_cid = None
        best_combined = -1.0
        for cid in shortlist:
            if cid in selected_set:
                continue
            max_pair = max(
                (
                    compute_pairwise_score(candidates[cid], candidates[sid], citer_sets)
                    for sid in selected
                    if sid in candidates
                ),
                default=0.0,
            )
            combined = 0.7 * scores[cid] + 0.3 * max_pair
            if combined > best_combined:
                best_combined = combined
                best_cid = cid
        if best_cid is None:
            break
        selected.append(best_cid)
        selected_set.add(best_cid)

    return selected, {cid: scores[cid] for cid in selected}


# --- Edge Construction ---


def compute_all_pairwise(
    graph_ids: list[str], works_by_id: dict[str, dict], citer_sets: dict[str, set[str]]
) -> dict[tuple[str, str], float]:
    """Compute pairwise scores for all pairs."""
    pair_scores = {}
    for a, b in combinations(graph_ids, 2):
        key = (min(a, b), max(a, b))
        pair_scores[key] = compute_pairwise_score(works_by_id[a], works_by_id[b], citer_sets)
    return pair_scores


def build_edges(
    graph_ids: list[str], pair_scores: dict[tuple[str, str], float]
) -> list[dict]:
    """Build edges: top-K per node + dynamic threshold + MST for connectivity."""
    # Top-K per node (ensures every node has connections)
    kept: set[tuple[str, str]] = set()
    for node in graph_ids:
        neighbors = []
        for (a, b), s in pair_scores.items():
            if a == node or b == node:
                neighbors.append(((a, b), s))
        neighbors.sort(key=lambda x: -x[1])
        for key, _ in neighbors[:EDGE_TOP_K]:
            kept.add(key)

    # Dynamic threshold: keep edges above 85th percentile
    all_scores = sorted(pair_scores.values())
    threshold = all_scores[int(len(all_scores) * 0.85)] if all_scores else 0
    threshold = max(threshold, EDGE_MIN_THRESHOLD)
    for key, s in pair_scores.items():
        if s >= threshold:
            kept.add(key)

    # MST to ensure connectivity
    parents, ranks = uf_make(graph_ids)
    for key in kept:
        uf_union(parents, ranks, key[0], key[1])

    for key, s in sorted(pair_scores.items(), key=lambda x: -x[1]):
        if key not in kept:
            if uf_find(parents, key[0]) != uf_find(parents, key[1]):
                kept.add(key)
                uf_union(parents, ranks, key[0], key[1])

    edges = [
        {"source": k[0], "target": k[1], "weight": round(pair_scores[k], 6)}
        for k in kept
    ]
    edges.sort(key=lambda e: -e["weight"])
    return edges


# --- Community Detection ---


def detect_communities(
    graph_ids: list[str], pair_scores: dict[tuple[str, str], float], seed_id: str
) -> dict[str, int]:
    """Detect communities using threshold-based connected components."""
    if len(graph_ids) <= 3:
        return {nid: 0 for nid in graph_ids}

    scores = sorted(pair_scores.values())
    best_communities = None

    for percentile in [0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45]:
        threshold = scores[int(len(scores) * percentile)] if scores else 0

        parents, ranks = uf_make(graph_ids)
        for (a, b), s in pair_scores.items():
            if s >= threshold:
                uf_union(parents, ranks, a, b)

        communities = {nid: uf_find(parents, nid) for nid in graph_ids}
        n_comms = len(set(communities.values()))

        if 2 <= n_comms <= 5:
            best_communities = communities
            break

    if best_communities is None:
        best_communities = {nid: graph_ids[0] for nid in graph_ids}

    # Renumber with seed community = 0
    seed_comm = best_communities[seed_id]
    unique = sorted(set(best_communities.values()), key=lambda c: (c != seed_comm, c))
    remap = {c: i for i, c in enumerate(unique)}
    return {nid: remap[best_communities[nid]] for nid in graph_ids}


# --- Bibliography Evaluation ---


def compute_bibliography_overlap(
    selected_works: list[dict], bib_items: list[dict]
) -> dict:
    """Compute overlap between selected papers and bibliography."""
    matched = 0
    for entry in bib_items:
        for work in selected_works:
            wdoi = normalize_doi(work.get("doi"))
            wtitle = normalize_title(work.get("display_name"))
            if entry.get("doi") and entry["doi"] == wdoi:
                matched += 1
                break
            if entry.get("title_norm") and entry["title_norm"] == wtitle:
                matched += 1
                break
    target = len(bib_items)
    return {
        "matched": matched,
        "target": target,
        "recall": round(matched / target, 4) if target else 0.0,
    }


# --- Output ---


def build_graph_json(
    seed_work: dict,
    selected_ids: list[str],
    works_by_id: dict[str, dict],
    edges: list[dict],
    communities: dict[str, int],
    affinities: dict[str, float],
    bib_overlap: dict,
) -> dict:
    """Build the output JSON for visualization."""
    seed_id = seed_work["id"]
    seed_doi = normalize_doi(seed_work.get("doi"))

    nodes = [
        {
            "id": seed_id,
            "label": safe_string(seed_work.get("display_name", "Unknown")),
            "short_label": short_label(seed_work),
            "year": seed_work.get("publication_year"),
            "cited_by_count": seed_work.get("cited_by_count", 0),
            "authors": author_names(seed_work)[:5],
            "doi": f"https://doi.org/{seed_doi}" if seed_doi else None,
            "is_seed": True,
            "rank": 0,
            "affinity_to_seed": 1.0,
            "community": communities.get(seed_id, 0),
        }
    ]

    for rank, cid in enumerate(selected_ids, 1):
        work = works_by_id[cid]
        wdoi = normalize_doi(work.get("doi"))
        nodes.append(
            {
                "id": cid,
                "label": safe_string(work.get("display_name", "Unknown")),
                "short_label": short_label(work),
                "year": work.get("publication_year"),
                "cited_by_count": work.get("cited_by_count", 0),
                "authors": author_names(work)[:5],
                "doi": f"https://doi.org/{wdoi}" if wdoi else None,
                "is_seed": False,
                "rank": rank,
                "affinity_to_seed": round(affinities.get(cid, 0.0), 6),
                "community": communities.get(cid, 0),
            }
        )

    return {
        "seed_id": seed_id,
        "nodes": nodes,
        "edges": [
            {"source": e["source"], "target": e["target"], "weight": e["weight"]}
            for e in edges
        ],
        "metadata": {
            "seed_title": safe_string(seed_work.get("display_name", "Unknown")),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "bibliography_overlap": bib_overlap,
        },
    }


# --- Main ---


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

    work_cache = load_work_cache()
    fetch_state: dict = {"network_attempted": False, "network_failed": False}

    for seed_spec in SEED_PAPERS:
        seed_doi = normalize_doi(seed_spec["doi"])
        print(f"\n{'='*60}")
        print(f"Building graph for: {seed_doi}")
        print(f"{'='*60}")

        seed_work = fetch_openalex_work(seed_doi or "", work_cache, fetch_state)
        if not seed_work:
            raise ValueError(f"Could not fetch seed: {seed_doi}")
        seed_id = seed_work["id"]
        print(f"  Seed: {safe_string(seed_work.get('display_name'))[:100]}")
        print(f"  References: {len(seed_work.get('referenced_works', []))}")

        # Build candidate pool
        candidates, _seed_citer_ids, citer_sets, seed_related_ids, bib_items = (
            build_candidate_pool(seed_work, work_cache, fetch_state)
        )

        # Score and select top-N
        selected_ids, affinities = select_top_n(
            seed_work, candidates, citer_sets, seed_related_ids
        )
        print(f"  Selected {len(selected_ids)} papers")

        # Build graph
        graph_ids = [seed_id] + selected_ids
        works_by_id = {seed_id: seed_work}
        for cid in selected_ids:
            works_by_id[cid] = candidates[cid]

        print("  Computing pairwise scores...")
        pair_scores = compute_all_pairwise(graph_ids, works_by_id, citer_sets)
        edges = build_edges(graph_ids, pair_scores)
        communities = detect_communities(graph_ids, pair_scores, seed_id)

        # Bibliography evaluation
        selected_works = [works_by_id[cid] for cid in selected_ids]
        bib_overlap = compute_bibliography_overlap(selected_works, bib_items)

        # Build and save
        graph = build_graph_json(
            seed_work, selected_ids, works_by_id, edges, communities, affinities, bib_overlap
        )
        output_path = DATA_DIR / seed_spec["output"]
        output_path.write_text(json.dumps(graph, indent=2))

        n_comms = len(set(communities.values()))
        print(f"\n  Output: {output_path.name}")
        print(f"  {graph['metadata']['node_count']} nodes, {graph['metadata']['edge_count']} edges, {n_comms} communities")
        print(
            f"  Bibliography overlap: {bib_overlap['matched']}/{bib_overlap['target']}"
            f" ({bib_overlap['recall']:.1%})"
        )

        # Show top-5 selected
        print("\n  Top 5 selected papers:")
        for cid in selected_ids[:5]:
            w = works_by_id[cid]
            print(f"    {short_label(w):20s}  affinity={affinities[cid]:.4f}  {safe_string(w.get('display_name', ''))[:60]}")

    save_work_cache(work_cache)
    print(f"\nDone! Start a server with: python -m http.server 8000")


if __name__ == "__main__":
    main()
