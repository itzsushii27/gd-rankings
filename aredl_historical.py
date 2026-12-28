
#!/usr/bin/env python3
"""Add AREDL completions to the historical leaderboard dataset.

Current AREDL placements are fetched on every run. Per-level records and
verifications are cached for seven days to avoid repeatedly crawling the API.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.aredl.net/v2/api/classic"
CACHE_PATH = Path(os.environ.get("OUT_DIR", ".")) / "aredl_cache.json"
CACHE_DAYS = int(os.environ.get("AREDL_CACHE_DAYS", "7"))
REQUEST_DELAY = float(os.environ.get("AREDL_REQUEST_DELAY", "0.15"))
HEADERS = {"User-Agent": "gd-rankings-historical/1.0"}


def _request_json(url: str, params: dict | None = None):
    last_error = None
    for attempt in range(7):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=45)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else min(5 * (attempt + 1), 60)
                time.sleep(delay)
                continue
            if response.status_code >= 500:
                time.sleep(min(2 ** attempt, 30))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt == 6:
                break
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"AREDL request failed: {url}: {last_error}")


def _load_cache() -> dict:
    try:
        with CACHE_PATH.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict) and isinstance(data.get("levels"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"version": 1, "levels": {}}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_PATH.with_suffix(CACHE_PATH.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, ensure_ascii=False, separators=(",", ":"))
    os.replace(temporary, CACHE_PATH)


def _user_data(user: dict) -> dict | None:
    if not isinstance(user, dict) or not user.get("id"):
        return None
    username = user.get("username")
    if not isinstance(username, str) or not username:
        return None
    return {
        "id": str(user["id"]),
        "username": username,
        "global_name": user.get("global_name") or username,
    }


def _fetch_level_activity(level: dict) -> dict:
    level_id = str(level["id"])
    detail = _request_json(f"{API}/levels/{level_id}")
    verifications = []
    for verification in detail.get("verifications", []):
        user = _user_data(verification.get("submitted_by"))
        if user:
            verifications.append(user)

    records = []
    page = 1
    while True:
        payload = _request_json(
            f"{API}/levels/{level_id}/records",
            params={"page": page, "per_page": 100},
        )
        # Paginated<T> flattens LevelResolvedRecordPage, so records normally
        # appear in the top-level data array. Accept the nested form defensively.
        page_records = payload.get("data", []) if isinstance(payload, dict) else []
        if isinstance(page_records, dict):
            page_records = page_records.get("data", [])
        if not isinstance(page_records, list):
            raise RuntimeError(f"Unexpected AREDL records response for level {level_id}")
        for record in page_records:
            user = _user_data(record.get("submitted_by"))
            if user:
                records.append(user)
        pages = int(payload.get("pages", 1)) if isinstance(payload, dict) else 1
        if page >= max(pages, 1):
            break
        page += 1
        time.sleep(REQUEST_DELAY)

    return {"fetched_at": time.time(), "records": records, "verifications": verifications}


def _get_activity(level: dict, cache: dict) -> dict:
    key = str(level["id"])
    saved = cache["levels"].get(key)
    age = (time.time() - float(saved.get("fetched_at", 0))) if isinstance(saved, dict) else float("inf")
    if isinstance(saved, dict) and age < CACHE_DAYS * 86400 and isinstance(saved.get("records"), list):
        return saved
    activity = _fetch_level_activity(level)
    cache["levels"][key] = activity
    # Persist each completed level so an interrupted first crawl can resume.
    _save_cache(cache)
    time.sleep(REQUEST_DELAY)
    return activity


def _normalized_username(value: str) -> str:
    """Normalize names for matching, ignoring one leading bracketed clan tag."""
    value = re.sub(r"^\[[^\]]+\]\s*", "", value, count=1)
    return value.casefold()


def build_historical_dataset(pointercrate_players: dict, pointercrate_levels: dict):
    """Return expanded players/levels without mutating Pointercrate inputs."""
    print("Fetching current AREDL level placements...", flush=True)
    aredl_levels = _request_json(f"{API}/levels", params={
        "exclude_legacy": "false",
        "exclude_pending": "true",
        "exclude_removed": "true",
    })
    if not isinstance(aredl_levels, list):
        raise RuntimeError("Unexpected AREDL levels response; refusing to build partial history")

    ranked_levels = [
        level for level in aredl_levels
        if isinstance(level, dict)
        and level.get("position") is not None
        and level.get("status") in ("MainList", "Legacy")
        and level.get("id") is not None
    ]
    ranked_levels.sort(key=lambda level: (int(level["position"]), str(level["id"])))
    if not ranked_levels:
        raise RuntimeError("AREDL returned no ranked classic levels; refusing to overwrite leaderboard")

    cache = _load_cache()
    cache["levels"] = cache.get("levels", {})

    now = time.time()
    cached_count = sum(
        1
        for saved in cache["levels"].values()
        if isinstance(saved, dict)
        and now - float(saved.get("fetched_at", 0)) < CACHE_DAYS * 86400
        and isinstance(saved.get("records"), list)
    )
    cached_count = min(cached_count, len(ranked_levels))
    print(
        f"AREDL cache: {cached_count}/{len(ranked_levels)} levels already cached; "
        f"fetching up to {len(ranked_levels) - cached_count} levels.",
        flush=True,
    )

    # AREDL uses UUIDs internally; its positions are refreshed above every run.
    activity_by_level = {}
    aredl_user_names = defaultdict(set)
    for index, level in enumerate(ranked_levels, 1):
        activity = _get_activity(level, cache)
        activity_by_level[str(level["id"])] = activity
        for user in activity["records"] + activity["verifications"]:
            aredl_user_names[_normalized_username(user["username"])].add(user["id"])
        if index % 25 == 0 or index == len(ranked_levels):
            print(
                f"AREDL activity loaded: {index}/{len(ranked_levels)} levels",
                flush=True,
            )

    # Only a unique normalized username match on both sides may merge accounts.
    pointercrate_names = defaultdict(list)
    for player_id, player in pointercrate_players.items():
        name = player.get("name")
        if isinstance(name, str) and name:
            pointercrate_names[_normalized_username(name)].append(str(player_id))

    aredl_to_pointercrate = {}
    for normalized, aredl_ids in aredl_user_names.items():
        pc_ids = pointercrate_names.get(normalized, [])
        if len(aredl_ids) == 1 and len(pc_ids) == 1:
            aredl_to_pointercrate[next(iter(aredl_ids))] = pc_ids[0]

    print(
        f"Account matching: {len(aredl_to_pointercrate)} unique AREDL accounts "
        "matched to Pointercrate accounts.",
        flush=True,
    )

    expanded_players = {
        str(player_id): {"name": player["name"], "levels": {}}
        for player_id, player in pointercrate_players.items()
    }

    # Map each Pointercrate demon to its current AREDL placement by GD level ID.
    aredl_by_gd_id = defaultdict(list)
    for level in ranked_levels:
        if level.get("level_id") is not None:
            aredl_by_gd_id[int(level["level_id"])].append(level)

    historical_levels = {}
    pc_position_map = {}
    max_aredl_position = max(int(level["position"]) for level in ranked_levels)
    for level in ranked_levels:
        position = int(level["position"])
        if position in historical_levels:
            raise RuntimeError(f"Duplicate AREDL placement {position}; cannot build a valid matrix")
        historical_levels[position] = {
            "id": f"aredl:{level['id']}",
            "name": level.get("name") or "Unknown level",
        }

    fallback = []
    for pc_position, pc_level in sorted(pointercrate_levels.items(), key=lambda item: int(item[0])):
        gd_id = pc_level.get("level_id")
        candidates = aredl_by_gd_id.get(int(gd_id), []) if gd_id is not None else []
        # Pointercrate's demon entries refer to the standard level, not its 2P copy.
        candidates = [candidate for candidate in candidates if not candidate.get("two_player", False)]
        if len(candidates) == 1:
            pc_position_map[int(pc_position)] = int(candidates[0]["position"])
        else:
            # Keep unmatched/ambiguous Pointercrate legacy levels rather than dropping clears.
            fallback.append((int(pc_position), pc_level))

    next_position = max_aredl_position
    for pc_position, pc_level in fallback:
        next_position += 1
        historical_levels[next_position] = {
            "id": f"pointercrate:{pc_level.get('id', pc_position)}",
            "name": pc_level.get("name") or "Unknown level",
        }
        pc_position_map[pc_position] = next_position

    for player_id, player in pointercrate_players.items():
        target = expanded_players[str(player_id)]["levels"]
        for pc_position in player.get("levels", {}):
            mapped = pc_position_map.get(int(pc_position))
            if mapped is not None:
                target[mapped] = str(pointercrate_levels[int(pc_position)].get("id", pc_position))

    # Add AREDL records and verifiers. Set semantics deduplicate a user's clear per level.
    for level in ranked_levels:
        position = int(level["position"])
        activity = activity_by_level[str(level["id"])]
        users = activity["records"] + activity["verifications"]
        for user in users:
            aredl_id = user["id"]
            player_id = aredl_to_pointercrate.get(aredl_id, f"aredl:{aredl_id}")
            if player_id not in expanded_players:
                expanded_players[player_id] = {
                    "name": user.get("global_name") or user["username"],
                    "levels": {},
                }
            expanded_players[player_id]["levels"].setdefault(position, f"aredl:{level['id']}")

    # Remove players with no surviving historical clears, but retain every recorded player.
    expanded_players = {
        player_id: player for player_id, player in expanded_players.items()
        if player["levels"]
    }
    print(
        f"Historical expansion: {len(expanded_players)} players, "
        f"{len(historical_levels)} levels ({len(ranked_levels)} AREDL + {len(fallback)} Pointercrate-only)",
        flush=True,
    )
    return expanded_players, historical_levels
