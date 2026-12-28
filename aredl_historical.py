
#!/usr/bin/env python3
"""Build the expanded Historical leaderboard.

Level priority:
1. Pointercrate Rated+
2. Regular Pointercrate levels not already in Rated+
3. AREDL levels not already in either Pointercrate list

Overlapping levels are merged by Geometry Dash level ID.
Player clears are deduplicated per level.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

import requests


AREDL_API = "https://api.aredl.net/v2/api/classic"
POINTERCRATE_API = "https://pointercrate.com/api"
RATEDPLUS_URL = "https://pointercrate.com/ratedplus/"

CACHE_PATH = Path(os.environ.get("OUT_DIR", ".")) / "aredl_cache.json"
CACHE_DAYS = int(os.environ.get("AREDL_CACHE_DAYS", "7"))
CACHE_SECONDS = CACHE_DAYS * 86400
REQUEST_DELAY = float(os.environ.get("AREDL_REQUEST_DELAY", "0.15"))

HEADERS = {"User-Agent": "gd-rankings-historical/2.0"}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def request_json(url, params=None):
    last_error = None

    for attempt in range(7):
        try:
            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=45,
            )

            if response.status_code == 429:
                retry = response.headers.get("Retry-After")
                time.sleep(
                    float(retry)
                    if retry and retry.isdigit()
                    else min(5 * (attempt + 1), 60)
                )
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

    raise RuntimeError(f"Request failed: {url}: {last_error}")


def request_text(url):
    last_error = None

    for attempt in range(7):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                timeout=60,
            )

            if response.status_code == 429:
                retry = response.headers.get("Retry-After")
                time.sleep(
                    float(retry)
                    if retry and retry.isdigit()
                    else min(5 * (attempt + 1), 60)
                )
                continue

            if response.status_code >= 500:
                time.sleep(min(2 ** attempt, 30))
                continue

            response.raise_for_status()
            return response.text

        except requests.RequestException as exc:
            last_error = exc
            if attempt == 6:
                break
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(f"Page request failed: {url}: {last_error}")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def load_cache():
    try:
        with CACHE_PATH.open(encoding="utf-8") as file:
            cache = json.load(file)

        if isinstance(cache, dict) and isinstance(cache.get("levels"), dict):
            cache.setdefault("pointercrate_ratedplus", {})
            return cache

    except (OSError, ValueError):
        pass

    return {
        "version": 2,
        "levels": {},
        "pointercrate_ratedplus": {},
    }


def save_cache(cache):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_PATH.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            cache,
            file,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    os.replace(temporary, CACHE_PATH)


def cache_is_fresh(entry):
    return (
        isinstance(entry, dict)
        and time.time() - float(entry.get("fetched_at", 0)) < CACHE_SECONDS
    )


# ---------------------------------------------------------------------------
# Username normalization
# ---------------------------------------------------------------------------

def normalized_username(value):
    """Remove complete bracketed tags before matching account names."""
    value = re.sub(r"\[[^\]]*\]", "", str(value))
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


def user_data(user):
    if not isinstance(user, dict) or user.get("id") is None:
        return None

    username = user.get("username") or user.get("name")

    if not isinstance(username, str) or not username.strip():
        return None

    username = username.strip()

    return {
        "id": str(user["id"]),
        "username": username,
        "global_name": (
            user.get("global_name")
            or user.get("name")
            or username
        ),
    }


# ---------------------------------------------------------------------------
# Rated+ roster
# ---------------------------------------------------------------------------

class RatedPlusParser(HTMLParser):
    """Read demon IDs and displayed placements from the Rated+ page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.anchor = None
        self.seen = set()

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return

        attrs = dict(attrs)
        href = attrs.get("href", "")

        match = re.search(
            r"/ratedplus/permalink/(\d+)/?",
            href,
        )

        if match:
            self.anchor = {
                "id": match.group(1),
                "text": [],
            }

    def handle_data(self, data):
        if self.anchor is not None:
            self.anchor["text"].append(data)

    def handle_endtag(self, tag):
        if tag != "a" or self.anchor is None:
            return

        item = self.anchor
        self.anchor = None

        demon_id = item["id"]

        if demon_id in self.seen:
            return

        self.seen.add(demon_id)

        text = re.sub(
            r"\s+",
            " ",
            " ".join(item["text"]),
        ).strip()

        match = re.match(r"^#\s*(\d+)\s*-\s*(.*)$", text)

        if match:
            self.items.append({
                "id": demon_id,
                "position": int(match.group(1)),
                "section": "ranked",
            })
        else:
            self.items.append({
                "id": demon_id,
                "position": None,
                "section": "legacy",
            })


def fetch_ratedplus_roster():
    print("Fetching Pointercrate Rated+ roster...", flush=True)

    parser = RatedPlusParser()
    parser.feed(request_text(RATEDPLUS_URL))

    ranked = [
        item for item in parser.items
        if item["section"] == "ranked"
    ]

    legacy = [
        item for item in parser.items
        if item["section"] == "legacy"
    ]

    ranked.sort(key=lambda item: item["position"])

    positions = [item["position"] for item in ranked]

    if not positions or positions != list(range(1, len(positions) + 1)):
        raise RuntimeError(
            "Rated+ roster parsing failed or returned incomplete placements. "
            "Historical scores were not built."
        )

    # Legacy has no official numerical placement. Keep it after the
    # numbered Rated+ roster, preserving the page's order.
    next_position = len(ranked) + 1

    for item in legacy:
        item["position"] = next_position
        next_position += 1

    print(
        f"Rated+: {len(ranked)} ranked levels, "
        f"{len(legacy)} Legacy levels.",
        flush=True,
    )

    return ranked + legacy


def fetch_pointercrate_demon(demon_id):
    demon = request_json(
        f"{POINTERCRATE_API}/v2/demons/{demon_id}/"
    )

    if isinstance(demon, dict) and isinstance(demon.get("data"), dict):
        demon = demon["data"]

    if not isinstance(demon, dict):
        raise RuntimeError(f"Invalid demon response: {demon_id}")

    if demon.get("id") is None or demon.get("level_id") is None:
        raise RuntimeError(
            f"Demon {demon_id} did not return its ID and GD level ID."
        )

    return demon


def fetch_pointercrate_records(demon_id, demon):
    users = {}

    verifier = user_data(demon.get("verifier"))

    if verifier and not demon.get("verifier", {}).get("banned", False):
        users[verifier["id"]] = verifier

    after = None

    while True:
        params = {
            "demon_id": demon_id,
            "progress": 100,
            "status": "APPROVED",
            "limit": 100,
        }

        if after is not None:
            params["after"] = after

        page = request_json(
            f"{POINTERCRATE_API}/v1/records/",
            params=params,
        )

        if not isinstance(page, list):
            raise RuntimeError(
                f"Invalid records response for demon {demon_id}"
            )

        for record in page:
            player = record.get("player")

            if not isinstance(player, dict) or player.get("banned"):
                continue

            user = user_data(player)

            if user:
                users[user["id"]] = user

        if len(page) < 100:
            break

        last_id = page[-1].get("id")

        if last_id is None or last_id == after:
            raise RuntimeError(
                f"Pointercrate record pagination stalled for {demon_id}"
            )

        after = last_id
        time.sleep(REQUEST_DELAY)

    return list(users.values())


def get_ratedplus_activity(demon, cache):
    demon_id = str(demon["id"])
    saved = cache["pointercrate_ratedplus"].get(demon_id)

    if (
        cache_is_fresh(saved)
        and isinstance(saved.get("records"), list)
    ):
        return saved

    records = fetch_pointercrate_records(demon_id, demon)

    activity = {
        "fetched_at": time.time(),
        "records": records,
    }

    cache["pointercrate_ratedplus"][demon_id] = activity
    save_cache(cache)
    time.sleep(REQUEST_DELAY)

    return activity


def load_ratedplus_data(roster, cache):
    players = {}
    levels = {}

    for index, item in enumerate(roster, 1):
        demon_id = str(item["id"])
        demon = fetch_pointercrate_demon(demon_id)

        position = int(item["position"])

        levels[position] = {
            "id": demon_id,
            "name": demon.get("name") or "Unknown level",
            "level_id": int(demon["level_id"]),
        }

        activity = get_ratedplus_activity(demon, cache)

        for user in activity["records"]:
            player = players.setdefault(
                str(user["id"]),
                {
                    "name": user.get("global_name") or user["username"],
                    "levels": {},
                },
            )

            player["levels"][position] = demon_id

        if index % 25 == 0 or index == len(roster):
            print(
                f"Rated+ records: {index}/{len(roster)}",
                flush=True,
            )

    return players, levels


# ---------------------------------------------------------------------------
# AREDL activity
# ---------------------------------------------------------------------------

def fetch_aredl_activity(level):
    level_id = str(level["id"])

    detail = request_json(
        f"{AREDL_API}/levels/{level_id}"
    )

    verifications = []

    for verification in detail.get("verifications", []):
        user = user_data(verification.get("submitted_by"))
        if user:
            verifications.append(user)

    records = []
    page_number = 1

    while True:
        payload = request_json(
            f"{AREDL_API}/levels/{level_id}/records",
            params={
                "page": page_number,
                "per_page": 100,
            },
        )

        page_records = (
            payload.get("data", [])
            if isinstance(payload, dict)
            else []
        )

        if isinstance(page_records, dict):
            page_records = page_records.get("data", [])

        if not isinstance(page_records, list):
            raise RuntimeError(
                f"Invalid AREDL records response for {level_id}"
            )

        for record in page_records:
            user = user_data(record.get("submitted_by"))
            if user:
                records.append(user)

        pages = (
            int(payload.get("pages", 1))
            if isinstance(payload, dict)
            else 1
        )

        if page_number >= max(pages, 1):
            break

        page_number += 1
        time.sleep(REQUEST_DELAY)

    return {
        "fetched_at": time.time(),
        "records": records,
        "verifications": verifications,
    }


def get_aredl_activity(level, cache):
    key = str(level["id"])
    saved = cache["levels"].get(key)

    if (
        cache_is_fresh(saved)
        and isinstance(saved.get("records"), list)
    ):
        return saved

    activity = fetch_aredl_activity(level)

    cache["levels"][key] = activity
    save_cache(cache)
    time.sleep(REQUEST_DELAY)

    return activity


# ---------------------------------------------------------------------------
# Historical leaderboard
# ---------------------------------------------------------------------------

def build_historical_dataset(pointercrate_players, pointercrate_levels):
    cache = load_cache()

    # 1. Fetch Rated+ placements and records.
    roster = fetch_ratedplus_roster()
    ratedplus_players, ratedplus_levels = load_ratedplus_data(
        roster,
        cache,
    )

    # 2. Fetch current AREDL placements.
    print("Fetching AREDL levels...", flush=True)

    aredl_levels = request_json(
        f"{AREDL_API}/levels",
        params={
            "exclude_legacy": "false",
            "exclude_pending": "true",
            "exclude_removed": "true",
        },
    )

    if not isinstance(aredl_levels, list):
        raise RuntimeError("Invalid AREDL level response.")

    aredl_levels = [
        level for level in aredl_levels
        if isinstance(level, dict)
        and level.get("id") is not None
        and level.get("position") is not None
        and level.get("status") in ("MainList", "Legacy")
    ]

    aredl_levels.sort(
        key=lambda level: (
            int(level["position"]),
            str(level["id"]),
        )
    )

    if not aredl_levels:
        raise RuntimeError("No AREDL levels returned.")

    aredl_activity = {}

    for index, level in enumerate(aredl_levels, 1):
        aredl_activity[str(level["id"])] = get_aredl_activity(
            level,
            cache,
        )

        if index % 25 == 0 or index == len(aredl_levels):
            print(
                f"AREDL records: {index}/{len(aredl_levels)}",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # Account matching
    # -----------------------------------------------------------------------

    all_pc_players = {}

    for source in (pointercrate_players, ratedplus_players):
        for player_id, player in source.items():
            player_id = str(player_id)

            existing = all_pc_players.setdefault(
                player_id,
                {
                    "name": player.get("name", ""),
                    "levels": {},
                },
            )

            if not existing["name"] and player.get("name"):
                existing["name"] = player["name"]

    pc_names = defaultdict(set)

    for player_id, player in all_pc_players.items():
        name = player.get("name", "")
        normalized = normalized_username(name)

        if normalized:
            pc_names[normalized].add(player_id)

    aredl_names = defaultdict(set)

    for activity in aredl_activity.values():
        for user in activity["records"] + activity["verifications"]:
            normalized = normalized_username(user["global_name"])

            if normalized:
                aredl_names[normalized].add(str(user["id"]))

    aredl_to_pc = {}

    for normalized, aredl_ids in aredl_names.items():
        pc_ids = pc_names.get(normalized, set())

        # Ambiguous matches are deliberately not merged.
        if len(aredl_ids) == 1 and len(pc_ids) == 1:
            aredl_to_pc[next(iter(aredl_ids))] = next(iter(pc_ids))

    print(
        f"Matched {len(aredl_to_pc)} AREDL accounts to Pointercrate accounts.",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Build unified level order
    # -----------------------------------------------------------------------

    historical_levels = {}

    # Map GD level ID to its existing unified position.
    gd_to_position = defaultdict(list)

    # Priority 1: Rated+.
    for position, level in sorted(ratedplus_levels.items()):
        historical_levels[int(position)] = {
            "id": f"pointercrate:{level['id']}",
            "name": level["name"],
            "gd_id": int(level["level_id"]),
        }

        gd_to_position[int(level["level_id"])].append(int(position))

    next_position = max(historical_levels)

    # Priority 2: regular Pointercrate-only levels.
    pc_position_map = {}
    pointercrate_only = []

    for pc_position, pc_level in sorted(
        pointercrate_levels.items(),
        key=lambda item: int(item[0]),
    ):
        pc_position = int(pc_position)
        gd_id = pc_level.get("level_id")

        candidates = (
            gd_to_position.get(int(gd_id), [])
            if gd_id is not None
            else []
        )

        candidates = sorted(set(candidates))

        if len(candidates) == 1:
            pc_position_map[pc_position] = candidates[0]
        else:
            pointercrate_only.append((pc_position, pc_level))

    for pc_position, pc_level in pointercrate_only:
        next_position += 1

        historical_levels[next_position] = {
            "id": f"pointercrate:{pc_level.get('id', pc_position)}",
            "name": pc_level.get("name") or "Unknown level",
            "gd_id": pc_level.get("level_id"),
        }

        pc_position_map[pc_position] = next_position

        gd_id = pc_level.get("level_id")

        if gd_id is not None:
            gd_to_position[int(gd_id)].append(next_position)

    # Priority 3: AREDL-only levels.
    aredl_position_map = {}
    aredl_only = []

    for level in aredl_levels:
        aredl_position = int(level["position"])
        gd_id = level.get("level_id")

        candidates = (
            sorted(set(gd_to_position.get(int(gd_id), [])))
            if gd_id is not None
            else []
        )

        if len(candidates) == 1 and not level.get("two_player", False):
            aredl_position_map[aredl_position] = candidates[0]
        else:
            aredl_only.append(level)

    for level in aredl_only:
        next_position += 1

        aredl_position_map[int(level["position"])] = next_position

        historical_levels[next_position] = {
            "id": f"aredl:{level['id']}",
            "name": level.get("name") or "Unknown level",
            "gd_id": level.get("level_id"),
        }

    # AREDL order, used to place levels added after the scoring freeze.
    for level in aredl_levels:
        position = int(level["position"])
        historical_levels[aredl_position_map[position]].setdefault(
            "aredl_pos", position)

    # -----------------------------------------------------------------------
    # Combine all player clears
    # -----------------------------------------------------------------------

    expanded_players = {
        player_id: {
            "name": player.get("name") or "Unknown player",
            "levels": {},
        }
        for player_id, player in all_pc_players.items()
    }

    # Rated+ clears.
    for player_id, player in ratedplus_players.items():
        target = expanded_players[str(player_id)]["levels"]

        for position, demon_id in player["levels"].items():
            target[int(position)] = str(demon_id)

    # Regular Pointercrate clears.
    for player_id, player in pointercrate_players.items():
        target = expanded_players[str(player_id)]["levels"]

        for pc_position in player.get("levels", {}):
            pc_position = int(pc_position)
            mapped = pc_position_map.get(pc_position)

            if mapped is not None:
                pc_level = pointercrate_levels[pc_position]

                target.setdefault(
                    mapped,
                    str(pc_level.get("id", pc_position)),
                )

    # AREDL records and verifications.
    for level in aredl_levels:
        aredl_position = int(level["position"])
        historical_position = aredl_position_map[aredl_position]

        activity = aredl_activity[str(level["id"])]

        for user in activity["records"] + activity["verifications"]:
            aredl_id = str(user["id"])

            player_id = aredl_to_pc.get(
                aredl_id,
                f"aredl:{aredl_id}",
            )

            if player_id not in expanded_players:
                expanded_players[player_id] = {
                    "name": user.get("global_name") or user["username"],
                    "levels": {},
                }

            # One clear per player per unified level.
            expanded_players[player_id]["levels"].setdefault(
                historical_position,
                f"aredl:{level['id']}",
            )

    expanded_players = {
        player_id: player
        for player_id, player in expanded_players.items()
        if player["levels"]
    }

    print(
        f"Historical leaderboard: {len(expanded_players)} players, "
        f"{len(historical_levels)} levels.",
        flush=True,
    )

    print(
        f"Level sources: {len(ratedplus_levels)} Rated+, "
        f"{len(pointercrate_only)} Pointercrate-only, "
        f"{len(aredl_only)} AREDL-only.",
        flush=True,
    )

    return expanded_players, historical_levels
