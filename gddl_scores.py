
#!/usr/bin/env python3
"""Randomized, resumable GDDL account scanner."""

import json
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://gdladder.com/api"
OUT_DIR = Path(os.environ.get("OUT_DIR", "."))

OUTPUT = OUT_DIR / "gddl_scores.json"
STATE_FILE = OUT_DIR / "gddl_state.json"
AREDL_CACHE = OUT_DIR / "aredl_cache.json"

USER_PAGE_SIZE = 25
RUN_SECONDS = 200

REQUEST_DELAY_SECONDS = 1.0
MAX_RATE_LIMIT_RETRIES = 3

HEADERS = {
    "User-Agent": "gd-rankings-gddl/1.0"
}


class RateLimitReached(Exception):
    pass


def normalize_name(value):
    value = re.sub(r"\[[^\]]*\]", "", str(value or ""))
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


def load_aredl_names():
    if not AREDL_CACHE.exists():
        raise RuntimeError(
            "aredl_cache.json is missing. Run update_scores.py first."
        )

    with AREDL_CACHE.open(encoding="utf-8") as file:
        cache = json.load(file)

    names = set()

    for activity in cache.get("levels", {}).values():
        if not isinstance(activity, dict):
            continue

        users = (
            activity.get("records", [])
            + activity.get("verifications", [])
        )

        for user in users:
            if not isinstance(user, dict):
                continue

            for field in ("username", "global_name"):
                name = normalize_name(user.get(field))
                if name:
                    names.add(name)

    if not names:
        raise RuntimeError(
            "No AREDL account names were found in aredl_cache.json."
        )

    return names


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            obj,
            file,
            ensure_ascii=False,
            separators=(",", ":")
        )

    os.replace(temporary, path)


def load_state():
    try:
        with STATE_FILE.open(encoding="utf-8") as file:
            state = json.load(file)

        if not isinstance(state, dict):
            raise ValueError("Invalid state")

    except (OSError, ValueError):
        state = {}

    # Migrate the previous sequential scanner's state.
    old_accounts = state.get("accounts", [])
    old_index = int(state.get("account_index", 0) or 0)

    accounts_by_id = state.get("accounts_by_id", {})

    if not isinstance(accounts_by_id, dict):
        accounts_by_id = {}

    for account in old_accounts:
        if isinstance(account, dict) and account.get("id") is not None:
            account_id = str(account["id"])
            accounts_by_id[account_id] = {
                "id": account_id,
                "name": account.get("name", account_id),
            }

    scanned_ids = set(
        str(value) for value in state.get("scanned_ids", [])
    )

    # The old scanner had finished these accounts before its cursor.
    for account in old_accounts[:old_index]:
        if isinstance(account, dict) and account.get("id") is not None:
            scanned_ids.add(str(account["id"]))

    pages_seen = set(
        int(value)
        for value in state.get("directory_pages_seen", [])
    )

    # The old scanner had already fetched directory page zero.
    if state.get("directory_page", 0) > 0 and old_accounts:
        pages_seen.add(0)

    pending_scans = state.get("pending_scans", {})

    if not isinstance(pending_scans, dict):
        pending_scans = {}

    # Discard the old single-account pending scan. It will be
    # restarted normally when that account is randomly selected.
    players = state.get("players", {})

    if not isinstance(players, dict):
        players = {}

    return {
        "generation": int(state.get("generation", 1)),
        "total_accounts": int(state.get("total_accounts", 0)),
        "total_directory_pages": int(
            state.get("total_directory_pages", 0)
        ),
        "directory_pages_seen": sorted(pages_seen),
        "accounts_by_id": accounts_by_id,
        "scanned_ids": sorted(scanned_ids),
        "pending_scans": pending_scans,
        "scanned_accounts": len(scanned_ids),
        "complete": bool(state.get("complete", False)),
        "players": players,
    }


def save_state(state):
    state["scanned_accounts"] = len(state["scanned_ids"])
    state["directory_pages_seen"] = sorted(
        set(state["directory_pages_seen"])
    )

    write_json(STATE_FILE, state)


def save_scores(state):
    players = sorted(
        state["players"].values(),
        key=lambda player: (
            str(player["name"]).casefold(),
            str(player["id"]),
        ),
    )

    output = {
        "updated": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "complete": state["complete"],
        "generation": state["generation"],
        "scanned_accounts": len(state["scanned_ids"]),
        "total_accounts": state["total_accounts"],
        "player_count": len(players),
        "players": players,
    }

    write_json(OUTPUT, output)


class GDDLClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.last_request_at = 0.0

    def get(self, path, params=None):
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            elapsed = time.monotonic() - self.last_request_at

            if elapsed < REQUEST_DELAY_SECONDS:
                time.sleep(REQUEST_DELAY_SECONDS - elapsed)

            response = self.session.get(
                API + path,
                params=params,
                timeout=35,
            )

            self.last_request_at = time.monotonic()

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")

                try:
                    wait_seconds = max(1.0, float(retry_after))
                except (TypeError, ValueError):
                    wait_seconds = min(
                        60.0,
                        5.0 * (attempt + 1)
                    )

                if attempt < MAX_RATE_LIMIT_RETRIES:
                    print(
                        f"Rate limited on {path}; waiting "
                        f"{wait_seconds:g}s "
                        f"({attempt + 1}/{MAX_RATE_LIMIT_RETRIES}).",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                    continue

                raise RateLimitReached(
                    f"GDDL HTTP 429 on {path}; "
                    f"Retry-After={retry_after!r}"
                )

            break

        if not response.ok:
            raise RuntimeError(
                f"GDDL API error {response.status_code} on {path}: "
                f"{response.text[:1000]}"
            )

        payload = response.json()

        if not isinstance(payload, dict):
            raise RuntimeError(
                "Unexpected GDDL response from " + path
            )

        return payload


def fetch_account_page(client, page):
    payload = client.get(
        "/user",
        params={
            "limit": USER_PAGE_SIZE,
            "page": page,
            "excludeBots": "true",
        },
    )

    root = payload.get("data", payload)

    if isinstance(root, dict):
        accounts = root.get("data", [])
        total = root.get("total", payload.get("total", 0))
    elif isinstance(root, list):
        accounts = root
        total = payload.get("total", len(accounts))
    else:
        raise RuntimeError("Invalid GDDL account directory response.")

    if not isinstance(accounts, list):
        raise RuntimeError("GDDL account list was not a list.")

    result = []

    for account in accounts:
        if not isinstance(account, dict):
            continue

        account_id = account.get("id")
        name = (
            account.get("username")
            or account.get("name")
            or account.get("global_name")
        )

        if account_id is None or not isinstance(name, str):
            continue

        if not name.strip():
            continue

        result.append({
            "id": str(account_id),
            "name": name.strip(),
        })

    return result, int(total or 0)


def discover_random_directory_page(client, state):
    total_pages = state["total_directory_pages"]
    seen = set(state["directory_pages_seen"])

    unseen = [
        page for page in range(total_pages)
        if page not in seen
    ]

    if not unseen:
        return False

    page = random.choice(unseen)

    accounts, total = fetch_account_page(client, page)

    if total:
        state["total_accounts"] = total
        state["total_directory_pages"] = math.ceil(
            total / USER_PAGE_SIZE
        )

    state["directory_pages_seen"].append(page)

    for account in accounts:
        state["accounts_by_id"][account["id"]] = account

    save_state(state)

    print(
        f"Discovered directory page {page + 1}/"
        f"{state['total_directory_pages']} "
        f"({len(accounts)} accounts).",
        flush=True,
    )

    return True


def begin_scan(account):
    return {
        "id": account["id"],
        "name": account["name"],
        "page": 0,
        "total_pages": None,
        "submission_limit": 16,
        "best_rating": None,
        "hardest": None,
        "completed_levels": 0,
        "has_extreme": False,
    }


def process_submission_page(client, scan):
    if scan["page"] == 0:
        payload = client.get(
            f"/user/{scan['id']}/submissions"
        )
    else:
        payload = client.get(
            f"/user/{scan['id']}/submissions",
            params={
                "limit": scan["submission_limit"],
                "page": scan["page"],
            },
        )

    submissions = payload.get("submissions")

    if not isinstance(submissions, list):
        raise RuntimeError(
            f"Invalid submissions response for account {scan['id']}."
        )

    limit = int(payload.get("limit") or 16)
    total = int(payload.get("total") or 0)

    if scan["page"] == 0:
        scan["submission_limit"] = limit
        scan["total_pages"] = max(
            1,
            math.ceil(total / limit)
        )

    for submission in submissions:
        if not isinstance(submission, dict):
            continue

        if submission.get("progress") != 100:
            continue

        level = submission.get("Level") or {}

        if not isinstance(level, dict):
            continue

        meta = level.get("Meta") or {}

        if not isinstance(meta, dict):
            meta = {}

        if str(meta.get("levelType", "")).casefold() == "platformer":
            continue

        try:
            rating = float(level.get("rating", 0))
        except (TypeError, ValueError):
            continue

        difficulty = str(
            meta.get("difficulty", "")
        ).casefold()

        if "extreme" in difficulty:
            scan["has_extreme"] = True

        scan["completed_levels"] += 1

        if (
            scan["best_rating"] is None
            or rating > scan["best_rating"]
        ):
            scan["best_rating"] = rating
            scan["hardest"] = (
                meta.get("name") or "Unknown level"
            )

    scan["page"] += 1

    return scan["page"] >= scan["total_pages"]


def finish_scan(state, scan, aredl_names):
    account_id = scan["id"]

    # Replace the previous result completely. This also removes
    # a player's old result if they no longer have eligible clears.
    state["players"].pop(account_id, None)

    if (
        scan["completed_levels"] > 0
        and scan["best_rating"] is not None
    ):
        name = scan["name"]

        state["players"][account_id] = {
            "id": account_id,
            "name": name,
            "score": round(scan["best_rating"], 2),
            "hardest": scan["hardest"] or "Unknown level",
            "completed_levels": scan["completed_levels"],
            "has_extreme": scan["has_extreme"],
            "aredl_name_match": (
                normalize_name(name) in aredl_names
            ),
        }

    state["scanned_ids"].append(account_id)
    state["pending_scans"].pop(account_id, None)

    state["scanned_ids"] = list(
        dict.fromkeys(state["scanned_ids"])
    )

    state["scanned_accounts"] = len(state["scanned_ids"])


def choose_account(state):
    accounts = state["accounts_by_id"]
    scanned = set(state["scanned_ids"])

    # Finish an account that was already started before doing anything else.
    pending = [
        account_id for account_id in state["pending_scans"]
        if account_id in accounts
    ]

    if pending:
        account_id = sorted(pending)[0]
        return account_id, account_id in scanned

    # Start one previously unscanned account.
    unseen = [
        account_id for account_id in accounts
        if account_id not in scanned
    ]

    if unseen:
        return random.choice(unseen), False

    # Once all discovered accounts have been scanned, refresh randomly.
    if accounts:
        return random.choice(list(accounts.keys())), True

    return None, False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    state = load_state()
    aredl_names = load_aredl_names()
    client = GDDLClient()

    # Determine the directory page count if this is a fresh scan.
    if state["total_directory_pages"] == 0:
        accounts, total = fetch_account_page(client, 0)

        state["total_accounts"] = total
        state["total_directory_pages"] = math.ceil(
            total / USER_PAGE_SIZE
        )

        state["directory_pages_seen"].append(0)

        for account in accounts:
            state["accounts_by_id"][account["id"]] = account

        save_state(state)

    started = time.monotonic()
    requests_this_run = 0
    completed_this_run = 0

    print(
        f"GDDL generation {state['generation']}: "
        f"{len(state['scanned_ids'])}/"
        f"{state['total_accounts']} accounts scanned; "
        f"{len(state['players'])} players with completions.",
        flush=True,
    )

    try:
        while time.monotonic() - started < RUN_SECONDS:

            account_id, is_refresh = choose_account(state)

            if account_id is None:
                discovered = discover_random_directory_page(
                    client,
                    state
                )

                if discovered:
                    requests_this_run += 1
                    continue

                break

            account = state["accounts_by_id"][account_id]

            if account_id not in state["pending_scans"]:
                state["pending_scans"][account_id] = begin_scan(
                    account
                )

            scan = state["pending_scans"][account_id]

            finished = process_submission_page(client, scan)
            requests_this_run += 1

            if finished:
                finish_scan(state, scan, aredl_names)
                completed_this_run += 1

                if not state["complete"]:
                    all_pages_seen = (
                        len(set(state["directory_pages_seen"]))
                        >= state["total_directory_pages"]
                    )

                    all_accounts_scanned = (
                        len(state["scanned_ids"])
                        >= len(state["accounts_by_id"])
                    )

                    if all_pages_seen and all_accounts_scanned:
                        state["complete"] = True

                print(
                    f"{'Refreshed' if is_refresh else 'Scanned'} "
                    f"{account['name']} "
                    f"({len(state['scanned_ids'])}/"
                    f"{state['total_accounts']} unique accounts; "
                    f"{len(state['players'])} players).",
                    flush=True,
                )

            save_state(state)
            save_scores(state)

    except RateLimitReached as error:
        print(
            f"{error} Stopping; progress saved.",
            flush=True,
        )

    except Exception:
        save_state(state)
        save_scores(state)
        raise

    save_state(state)
    save_scores(state)

    print(
        f"GDDL run finished: {requests_this_run} API requests, "
        f"{completed_this_run} accounts completed, "
        f"{len(state['scanned_ids'])}/{state['total_accounts']} "
        f"unique accounts scanned, "
        f"{len(state['players'])} players with completions.",
        flush=True,
    )


if __name__ == "__main__":
    main()
