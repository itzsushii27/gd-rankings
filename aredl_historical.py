#!/usr/bin/env python3
"""Build the expanded Historical leaderboard.

Level priority:
1. Pointercrate Rated+
2. Regular Pointercrate levels not already in Rated+
3. AREDL levels not already in either Pointercrate list

Overlapping levels are merged by Geometry Dash level ID.
Player clears are deduplicated per level.

Cross-platform account matching:
- Clear overlap is the primary match signal
- A clear-count ratio above 90% bypasses username similarity
- Otherwise, username similarity contributes to the match score
- Maximum historical skill gap: 20 points
- Top 3 candidates per account before skill calculation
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

CLEAR_WEIGHT = 0.80
USERNAME_WEIGHT = 0.20
MINIMUM_MATCH_SCORE = 85.0
MAXIMUM_SKILL_GAP = 20.0
TOP_CANDIDATES_PER_ACCOUNT = 3


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def request_json(url, params=None):
    last_error = None

    for attempt in range(7):
        try:
            response = requests.get(
                url, params=params, headers=HEADERS, timeout=45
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
                url, headers=HEADERS, timeout=60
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
    value = re.sub(r"\[[^\]]*\]", "", str(value))
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


def username_variants(value):
    raw = str(value).casefold()
    clean = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", raw)
    clean = re.sub(r"[^a-z0-9]", "", clean)

    leet = clean.translate(str.maketrans({
        "0": "o", "1": "i", "3": "e", "4": "a",
        "5": "s", "7": "t", "8": "b",
    }))

    trailing_numbers_removed = re.sub(r"\d+$", "", leet)

    return {
        variant for variant in (
            raw, clean, leet, trailing_numbers_removed
        ) if variant
    }


def username_similarity(a, b):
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
    return 100.0 * (1.0 - distance / max(len(a), len(b)))


def best_username_similarity(a, b):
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
        "global_name": user.get("global_name") or user.get("name") or username,
    }


# ---------------------------------------------------------------------------
# Account matching
# ---------------------------------------------------------------------------

def merge_exact_remaining_accounts(players):
    """Merge exact cross-platform username pairs left unmatched by fuzzy matching."""
    by_name = defaultdict(list)

    for player_id, player in players.items():
        name = normalized_username(player.get("name", ""))
        if name:
            by_name[name].append(player_id)

    merged = []

    for account_ids in by_name.values():
        if len(account_ids) != 2:
            continue

        aredl_ids = [
            account_id for account_id in account_ids
            if str(account_id).startswith("aredl:")
        ]
        pc_ids = [
            account_id for account_id in account_ids
            if not str(account_id).startswith("aredl:")
        ]

        if len(aredl_ids) != 1 or len(pc_ids) != 1:
            continue

        aredl_id = aredl_ids[0]
        pc_id = pc_ids[0]
        aredl_name = players[aredl_id]["name"]
        pc_name = players[pc_id]["name"]

        for position, level_id in players[aredl_id]["levels"].items():
            players[pc_id]["levels"].setdefault(position, level_id)

        del players[aredl_id]
        merged.append({
            "pc_id": pc_id,
            "aredl_id": aredl_id,
            "pc_name": pc_name,
            "aredl_name": aredl_name,
        })

    print(
        f"Exact-name final pass: merged {len(merged)} remaining account pairs.",
        flush=True,
    )
    for pair in merged:
        print(
            f"  {pair['pc_name']} <-> {pair['aredl_name']} "
            f"| exact normalized name",
            flush=True,
        )

    return merged


def calculate_account_skill_scores(players, levels, account_ids):
    """Score candidate accounts with the same frozen model as the leaderboard."""
    from historical_score import _freeze, _scorer

    normalized_levels = {int(position): level for position, level in levels.items()}
    position_to_index = {
        position: index
        for index, position in enumerate(sorted(normalized_levels))
    }

    # Freeze the complete, unmerged player pool so both platforms are scored
    # against the same baseline.
    state = _freeze(players, normalized_levels)
    score_player = _scorer(state)

    scores = {}
    score_cache = {}

    for account_id in account_ids:
        player = players.get(account_id)
        if not player:
            continue

        clear_indices = tuple(sorted({
            position_to_index[int(position)]
            for position in player.get("levels", {})
            if int(position) in position_to_index
        }))

        if not clear_indices:
            continue

        if clear_indices not in score_cache:
            score_cache[clear_indices] = score_player(clear_indices)

        scores[account_id] = score_cache[clear_indices]

    return scores


def _candidate_rank(candidate):
    return (
        -candidate["score"],
        -candidate["coverage"],
        -candidate["count_ratio"],
        candidate["aredl_id"],
        candidate["pc_id"],
    )


def _retain_top_candidate(candidate, by_account, limit):
    """Keep a candidate if it ranks in the top N for either endpoint."""
    key = (candidate["aredl_id"], candidate["pc_id"])

    for account_id in key:
        ranked = by_account[account_id]
        ranked.append(candidate)
        ranked.sort(key=_candidate_rank)

        if len(ranked) > limit:
            del ranked[limit:]


def automatically_match_accounts(players, levels):
    """Find and merge high-confidence AREDL/Pointercrate account pairs."""
    pc_ids = sorted(
        player_id for player_id in players
        if not str(player_id).startswith("aredl:")
    )

    aredl_ids = sorted(
        player_id for player_id in players
        if str(player_id).startswith("aredl:")
    )

    if not pc_ids or not aredl_ids:
        print("No cross-platform accounts available to match.", flush=True)
        return merge_exact_remaining_accounts(players)

    clear_sets = {
        player_id: {int(position) for position in player["levels"]}
        for player_id, player in players.items()
    }

    # Represent each Pointercrate account as a bit in a shared integer.
    # Each level maps to a bitset of Pointercrate accounts that cleared it.
    pc_index = {player_id: index for index, player_id in enumerate(pc_ids)}
    pc_ids_by_index = pc_ids
    pc_by_level = defaultdict(int)

    for player_id in pc_ids:
        account_bit = 1 << pc_index[player_id]
        for position in clear_sets.get(player_id, ()):
            pc_by_level[position] |= account_bit

    # Also represent each account's clears as a bitset, making overlap
    # calculations a single integer AND + bit_count().
    all_positions = sorted({
        position
        for clears in clear_sets.values()
        for position in clears
    })
    position_bits = {
        position: 1 << index
        for index, position in enumerate(all_positions)
    }
    account_masks = {}

    for player_id, clears in clear_sets.items():
        mask = 0
        for position in clears:
            mask |= position_bits[position]
        account_masks[player_id] = mask

    username_variants_by_account = {
        player_id: username_variants(players[player_id].get("name", ""))
        for player_id in pc_ids + aredl_ids
    }

    minimum_coverage = (
        MINIMUM_MATCH_SCORE - USERNAME_WEIGHT * 100.0
    ) / CLEAR_WEIGHT

    # Retain only each endpoint's top N candidates while scanning. This avoids
    # building a potentially enormous list of all passing pairs in memory.
    top_candidates_by_account = defaultdict(list)
    pair_checks = 0
    passing_pairs = 0

    print("Pruning cross-platform account candidates...", flush=True)

    for index, aredl_id in enumerate(aredl_ids, 1):
        aredl_clears = clear_sets.get(aredl_id, set())
        aredl_mask = account_masks.get(aredl_id, 0)

        if not aredl_clears:
            continue

        # Union the Pointercrate account bitsets for every level this AREDL
        # account cleared. This produces only accounts with >=1 shared clear.
        possible_pc_mask = 0
        for position in aredl_clears:
            possible_pc_mask |= pc_by_level.get(position, 0)

        while possible_pc_mask:
            lowest_bit = possible_pc_mask & -possible_pc_mask
            pc_index_value = lowest_bit.bit_length() - 1
            pc_id = pc_ids_by_index[pc_index_value]
            possible_pc_mask ^= lowest_bit
            pair_checks += 1

            pc_clears = clear_sets.get(pc_id, set())
            if not pc_clears:
                continue

            smaller_count = min(len(aredl_clears), len(pc_clears))
            larger_count = max(len(aredl_clears), len(pc_clears))
            count_ratio = 100.0 * smaller_count / larger_count

            shared = (aredl_mask & account_masks[pc_id]).bit_count()
            coverage = 100.0 * shared / smaller_count

            # Even a perfect username match cannot qualify below this coverage.
            if coverage < minimum_coverage:
                continue

            if count_ratio > 90.0:
                # Strongly similar clear counts override username similarity.
                username_score = 100.0
            else:
                variants_a = username_variants_by_account[aredl_id]
                variants_b = username_variants_by_account[pc_id]

                if not variants_a or not variants_b:
                    username_score = 0.0
                elif variants_a.intersection(variants_b):
                    username_score = 100.0
                else:
                    username_score = max(
                        username_similarity(a, b)
                        for a in variants_a
                        for b in variants_b
                    )

            combined_score = (
                CLEAR_WEIGHT * coverage
                + USERNAME_WEIGHT * username_score
            )

            if combined_score < MINIMUM_MATCH_SCORE:
                continue

            passing_pairs += 1
            candidate = {
                "aredl_id": aredl_id,
                "pc_id": pc_id,
                "aredl_name": players[aredl_id]["name"],
                "pc_name": players[pc_id]["name"],
                "coverage": coverage,
                "count_ratio": count_ratio,
                "username": username_score,
                "username_bypassed": count_ratio > 90.0,
                "score": combined_score,
            }
            _retain_top_candidate(
                candidate,
                top_candidates_by_account,
                TOP_CANDIDATES_PER_ACCOUNT,
            )

        if index % 100 == 0 or index == len(aredl_ids):
            retained_keys = {
                (candidate["aredl_id"], candidate["pc_id"])
                for ranked in top_candidates_by_account.values()
                for candidate in ranked
            }
            print(
                f"Candidate pruning: {index}/{len(aredl_ids)} AREDL accounts "
                f"checked; {pair_checks:,} shared-clear pairs checked; "
                f"{passing_pairs:,} passed filters; "
                f"{len(retained_keys):,} top candidates retained.",
                flush=True,
            )

    candidate_map = {}

    for ranked in top_candidates_by_account.values():
        for candidate in ranked:
            candidate_map[(candidate["aredl_id"], candidate["pc_id"])] = candidate

    candidates = list(candidate_map.values())

    if not candidates:
        print(
            "No account pairs passed the clear and username filters.",
            flush=True,
        )
        return merge_exact_remaining_accounts(players)

    candidate_account_ids = {
        account_id
        for candidate in candidates
        for account_id in (candidate["aredl_id"], candidate["pc_id"])
    }

    print(
        f"Streaming top-{TOP_CANDIDATES_PER_ACCOUNT} pruning retained "
        f"{len(candidates):,} pairs across "
        f"{len(candidate_account_ids):,} accounts "
        f"(from {passing_pairs:,} passing pairs).",
        flush=True,
    )

    print(
        f"Calculating skill estimates for {len(candidate_account_ids):,} "
        f"candidate accounts...",
        flush=True,
    )

    skill_scores = calculate_account_skill_scores(
        players, levels, candidate_account_ids
    )

    qualified_candidates = []

    for candidate in candidates:
        aredl_id = candidate["aredl_id"]
        pc_id = candidate["pc_id"]

        if aredl_id not in skill_scores or pc_id not in skill_scores:
            continue

        skill_gap = abs(skill_scores[aredl_id] - skill_scores[pc_id])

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
        return merge_exact_remaining_accounts(players)

    best_for_account = {}

    for candidate in qualified_candidates:
        for account_id in (candidate["aredl_id"], candidate["pc_id"]):
            previous = best_for_account.get(account_id)

            if previous is None or candidate["score"] > previous["score"]:
                best_for_account[account_id] = candidate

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

        if best_for_account.get(aredl_id) is not candidate:
            continue

        if best_for_account.get(pc_id) is not candidate:
            continue

        pc_levels = players[pc_id]["levels"]
        aredl_levels = players[aredl_id]["levels"]

        for position, level_id in aredl_levels.items():
            pc_levels.setdefault(position, level_id)

        used_accounts.add(aredl_id)
        used_accounts.add(pc_id)
        merged.append(candidate)

    for candidate in merged:
        del players[candidate["aredl_id"]]

    print(f"Automatically merged {len(merged)} account pairs.", flush=True)

    for candidate in merged:
        username_text = (
            "BYPASSED"
            if candidate.get("username_bypassed")
            else f"{candidate['username']:.2f}%"
        )

        print(
            f"  {candidate['pc_name']} <-> {candidate['aredl_name']} | "
            f"coverage {candidate['coverage']:.2f}% | "
            f"count ratio {candidate['count_ratio']:.2f}% | "
            f"username {username_text} | "
            f"combined {candidate['score']:.2f}% | "
            f"skill gap {candidate['skill_gap']:.2f}",
            flush=True,
        )

    # Final fallback: exact names among accounts still unmatched after fuzzy matching.
    exact_merged = merge_exact_remaining_accounts(players)
    return merged + exact_merged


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

        match = re.search(r"/ratedplus/permalink/(\d+)/?", href)

        if match:
            self.anchor = {"id": match.group(1), "text": []}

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

        text = re.sub(r"\s+", " ", " ".join(item["text"])).strip()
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
        item for item in parser.items if item["section"] == "ranked"
    ]

    legacy = [
        item for item in parser.items if item["section"] == "legacy"
    ]

    ranked.sort(key=lambda item: item["position"])
    positions = [item["position"] for item in ranked]

    if not positions or positions != list(range(1, len(positions) + 1)):
        raise RuntimeError(
            "Rated+ roster parsing failed or returned incomplete placements. "
            "Historical scores were not built."
        )

    next_position = len(ranked) + 1

    for item in legacy:
        item["position"] = next_position
        next_position += 1

    print(
        f"Rated+: {len(ranked)} ranked levels, {len(legacy)} Legacy levels.",
        flush=True,
    )

    return ranked + legacy


def fetch_pointercrate_demon(demon_id):
    demon = request_json(f"{POINTERCRATE_API}/v2/demons/{demon_id}/")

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

    if cache_is_fresh(saved) and isinstance(saved.get("records"), list):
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
    detail = request_json(f"{AREDL_API}/levels/{level_id}")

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
            params={"page": page_number, "per_page": 100},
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

    if cache_is_fresh(saved) and isinstance(saved.get("records"), list):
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
    ratedplus_players, ratedplus_levels = load_ratedplus_data(roster, cache)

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
        aredl_activity[str(level["id"])] = get_aredl_activity(level, cache)

        if index % 25 == 0 or index == len(aredl_levels):
            print(
                f"AREDL records: {index}/{len(aredl_levels)}",
                flush=True,
            )

    # Build the unified level order.
    historical_levels = {}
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

    for level in aredl_levels:
        position = int(level["position"])
        historical_levels[aredl_position_map[position]].setdefault(
            "aredl_pos", position
        )

    # Combine all player clears, keeping source accounts separate.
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

            expanded_players[player_id]["levels"].setdefault(
                historical_position,
                f"aredl:{level['id']}",
            )

    expanded_players = {
        player_id: player
        for player_id, player in expanded_players.items()
        if player["levels"]
    }

    automatically_match_accounts(expanded_players, historical_levels)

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
