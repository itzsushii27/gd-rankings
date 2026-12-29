#!/usr/bin/env python3
"""Build the expanded Historical leaderboard.

Level priority:
1. Pointercrate Rated+
2. Regular Pointercrate levels not already in Rated+
3. AREDL levels not already in either Pointercrate list

Overlapping levels are merged by Geometry Dash level ID.
Player clears are deduplicated per level.

Cross-platform account matching:
- 80% smaller-account clear coverage
- 20% username similarity
- Minimum combined match score: 85%
- Maximum historical skill gap: 20 points
- Only mutual best matches are merged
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

# Account matching settings.
CLEAR_WEIGHT = 0.80
USERNAME_WEIGHT = 0.20
MINIMUM_MATCH_SCORE = 85.0
MAXIMUM_SKILL_GAP = 20.0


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
# Username normalization and similarity
# ---------------------------------------------------------------------------

def normalized_username(value):
    """Remove complete bracketed tags before matching account names."""
    value = re.sub(r"\[[^\]]*\]", "", str(value))
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


def username_variants(value):
    """Generate username variants for comparison."""
    raw = str(value).casefold()

    clean = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", raw)
    clean = re.sub(r"[^a-z0-9]", "", clean)

    leet = clean.translate(str.maketrans({
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "8": "b",
    }))

    trailing_numbers_removed = re.sub(r"\d+$", "", leet)

    return {
        variant
        for variant in (
            raw,
            clean,
            leet,
            trailing_numbers_removed,
        )
        if variant
    }


def username_similarity(a, b):
    """Return Levenshtein similarity as a percentage."""
    a = str(a).casefold()
    b = str(b).casefold()

    if not a or not b:
        return 0.0

    previous = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):
        current = [i]

        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))

        previous = current

    distance = previous[-1]

    return 100.0 * (
        1.0 - distance / max(len(a), len(b))
    )


def best_username_similarity(a, b):
    """Use the best similarity across the generated variants."""
    variants_a = username_variants(a)
    variants_b = username_variants(b)

    if not variants_a or not variants_b:
        return 0.0

    return max(
        username_similarity(x, y)
        for x in variants_a
        for y in variants_b
    )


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
# Account matching
# ---------------------------------------------------------------------------

def calculate_account_skill_scores(players, levels, player_ids=None):
    """Score selected accounts against one shared temporary player pool.

    The full player pool is retained so estimates remain comparable.
    Only the requested accounts are individually scored.
    The temporary state is discarded; it does not freeze the real leaderboard.
    """
    from historical_score import _freeze, _match_levels, _scorer

    temporary_state = _freeze(players, levels)
    position_map = _match_levels(temporary_state, levels)
    score = _scorer(temporary_state)

    if player_ids is None:
        player_ids = players.keys()

    scores = {}

    for player_id in player_ids:
        player = players.get(player_id)

        if player is None:
            continue

        clears = sorted({
            position_map[int(position)]
            for position in player["levels"]
            if int(position) in position_map
        })

        if clears:
            scores[player_id] = score(clears)

    return scores


def automatically_match_accounts(players, levels):
    """Find and merge high-confidence AREDL/Pointercrate account pairs.

    Candidate pruning:
    - Only compare accounts sharing at least one cleared level.
    - Apply the mathematically safe minimum-coverage bound first.
    - Calculate username similarity only for candidates that can pass.
    - Calculate skill estimates only for accounts in viable pairs.

    A final candidate must:
    - Have at least 85% combined match score.
    - Have no more than a 20-point historical skill gap.
    - Be the best candidate for BOTH accounts.

    The combined match score is:
        0.80 * smaller-account clear coverage
        + 0.20 * username similarity
    """
    pc_ids = sorted(
        player_id
        for player_id in players
        if not str(player_id).startswith("aredl:")
    )

    aredl_ids = sorted(
        player_id
        for player_id in players
        if str(player_id).startswith("aredl:")
    )

    if not pc_ids or not aredl_ids:
        print("No cross-platform accounts available to match.", flush=True)
        return []

    clear_sets = {
        player_id: {
            int(position)
            for position in player["levels"]
        }
        for player_id, player in players.items()
    }

    # Index Pointercrate accounts by the levels they have cleared.
    pc_by_level = defaultdict(set)

    for player_id in pc_ids:
        for position in clear_sets.get(player_id, set()):
            pc_by_level[position].add(player_id)

    # Even a 100% username match cannot compensate for coverage below
    # this threshold. With the current weights, that bound is 81.25%.
    minimum_coverage = (
        MINIMUM_MATCH_SCORE - USERNAME_WEIGHT * 100.0
    ) / CLEAR_WEIGHT

    candidates = []
    candidate_account_ids = set()

    print(
        "Pruning cross-platform account candidates...",
        flush=True,
    )

    for index, aredl_id in enumerate(aredl_ids, 1):
        aredl_clears = clear_sets.get(aredl_id, set())

        if not aredl_clears:
            continue

        # Only consider PC accounts sharing at least one clear.
        possible_pc = set()

        for position in aredl_clears:
            possible_pc.update(pc_by_level[position])

        for pc_id in sorted(possible_pc):
            pc_clears = clear_sets.get(pc_id, set())

            if not pc_clears:
                continue

            shared = len(aredl_clears & pc_clears)
            smaller_count = min(
                len(aredl_clears),
                len(pc_clears),
            )

            coverage = 100.0 * shared / smaller_count

            # Safe early rejection: even perfect username similarity
            # would not make this pair reach the required combined score.
            if coverage < minimum_coverage:
                continue

            username_score = best_username_similarity(
                players[aredl_id]["name"],
                players[pc_id]["name"],
            )

            combined_score = (
                CLEAR_WEIGHT * coverage
                + USERNAME_WEIGHT * username_score
            )

            if combined_score < MINIMUM_MATCH_SCORE:
                continue

            candidates.append({
                "aredl_id": aredl_id,
                "pc_id": pc_id,
                "aredl_name": players[aredl_id]["name"],
                "pc_name": players[pc_id]["name"],
                "coverage": coverage,
                "username": username_score,
                "score": combined_score,
            })

            candidate_account_ids.add(aredl_id)
            candidate_account_ids.add(pc_id)

        if index % 100 == 0 or index == len(aredl_ids):
            print(
                f"Candidate pruning: {index}/{len(aredl_ids)} "
                f"AREDL accounts checked; "
                f"{len(candidates)} possible pairs.",
                flush=True,
            )

    if not candidates:
        print("No account pairs passed the clear and username filters.", flush=True)
        return []

    # Only now calculate historical skill estimates, and only for accounts
    # that survived the cheap candidate filters.
    print(
        f"Calculating skill estimates for "
        f"{len(candidate_account_ids)} candidate accounts...",
        flush=True,
    )

    skill_scores = calculate_account_skill_scores(
        players,
        levels,
        candidate_account_ids,
    )

    # Apply the existing historical skill-gap requirement.
    qualified_candidates = []

    for candidate in candidates:
        aredl_id = candidate["aredl_id"]
        pc_id = candidate["pc_id"]

        if (
            aredl_id not in skill_scores
            or pc_id not in skill_scores
        ):
            continue

        skill_gap = abs(
            skill_scores[aredl_id] - skill_scores[pc_id]
        )

        if skill_gap > MAXIMUM_SKILL_GAP:
            continue

        candidate["skill_gap"] = skill_gap
        candidate["strength"] = max(
            skill_scores[aredl_id],
            skill_scores[pc_id],
        )

        qualified_candidates.append(candidate)

    if not qualified_candidates:
        print(
            "No account pairs passed the historical skill-gap filter.",
            flush=True,
        )
        return []

    # Find the single best candidate for each account.
    best_for_account = {}

    for candidate in qualified_candidates:
        aredl_id = candidate["aredl_id"]
        pc_id = candidate["pc_id"]

        for account_id in (aredl_id, pc_id):
            previous = best_for_account.get(account_id)

            if (
                previous is None
                or candidate["score"] > previous["score"]
            ):
                best_for_account[account_id] = candidate

    # Strongest accounts first; ties go to the higher match score.
    qualified_candidates.sort(
        key=lambda candidate: (
            -candidate["strength"],
            -candidate["score"],
            candidate["aredl_id"],
            candidate["pc_id"],
        )
    )

    merged = []
    used_accounts = set()

    for candidate in qualified_candidates:
        aredl_id = candidate["aredl_id"]
        pc_id = candidate["pc_id"]

        if aredl_id in used_accounts or pc_id in used_accounts:
            continue

        # Both accounts must independently choose this exact pair.
        if best_for_account.get(aredl_id) is not candidate:
            continue

        if best_for_account.get(pc_id) is not candidate:
            continue

        # Preserve every clear from both accounts.
        pc_levels = players[pc_id]["levels"]
        aredl_levels = players[aredl_id]["levels"]

        for position, level_id in aredl_levels.items():
            pc_levels.setdefault(position, level_id)

        used_accounts.add(aredl_id)
        used_accounts.add(pc_id)

        merged.append(candidate)

    # Remove the now-merged AREDL identities.
    for candidate in merged:
        del players[candidate["aredl_id"]]

    print(
        f"Automatically merged {len(merged)} account pairs.",
        flush=True,
    )

    for candidate in merged:
        print(
            f"  {candidate['pc_name']} <-> "
            f"{candidate['aredl_name']} | "
            f"coverage {candidate['coverage']:.2f}% | "
            f"username {candidate['username']:.2f}% | "
            f"combined {candidate['score']:.2f}% | "
            f"skill gap {candidate['skill_gap']:.2f}",
            flush=True,
        )

    return merged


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
    # Build the unified level order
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
            "aredl_pos",
            position,
        )

    # -----------------------------------------------------------------------
    # Combine all player clears, keeping source accounts separate
    # -----------------------------------------------------------------------

    expanded_players = {
        player_id: {
            "name": player.get("name") or "Unknown player",
            "levels": {},
        }
        for player_id, player in {
            **{
                str(player_id): player
                for player_id, player in pointercrate_players.items()
            },
            **{
                str(player_id): player
                for player_id, player in ratedplus_players.items()
            },
        }.items()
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
            player_id = f"aredl:{aredl_id}"

            if player_id not in expanded_players:
                expanded_players[player_id] = {
                    "name": user.get("global_name") or user["username"],
                    "levels": {},
                }

            # One clear per account per unified level.
            expanded_players[player_id]["levels"].setdefault(
                historical_position,
                f"aredl:{level['id']}",
            )

    # -----------------------------------------------------------------------
    # Automatically match accounts using their complete clear portfolios
    # -----------------------------------------------------------------------

    expanded_players = {
        player_id: player
        for player_id, player in expanded_players.items()
        if player["levels"]
    }

    automatically_match_accounts(
        expanded_players,
        historical_levels,
    )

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
