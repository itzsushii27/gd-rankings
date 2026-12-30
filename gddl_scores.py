
#!/usr/bin/env python3
"""Randomly scan GDDL accounts, completing one account before selecting another."""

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

RUN_SECONDS = 200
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

    accounts_by_id = state.get("accounts_by_id", {})

    if not isinstance(accounts_by_id, dict):
        accounts_by_id = {}

    # Migrate accounts from the previous scanner.
    for account in state.get("accounts", []):
        if isinstance(account, dict) and account.get("id") is not None:
            account_id = str(account["id"])
            accounts_by_id[account_id] = {
                "id": account_id,
                "name": account.get("name", account_id),
            }

    scanned_ids = set(
        str(value) for value in state.get("scanned_ids", [])
    )

    # Preserve the old sequential scanner's completed accounts.
    old_accounts = state.get("accounts", [])
    old_index = int(state.get("account_index", 0) or 0)

    for account in old_accounts[:old_index]:
        if isinstance(account, dict) and account.get("id") is not None:
            scanned_ids.add(str(account["id"]))

    pending_scans = state.get("pending_scans", {})

    if not isinstance(pending_scans, dict):
        pending_scans = {}

    players = state.get("players", {})

    if not isinstance(players, dict):
        players = {}

    return {
        "generation": int(state.get("generation", 1)),
        "total_accounts": int(state.get("total_accounts", 84678) or 84678),
        "accounts_by_id": accounts_by_id,
        "scanned_ids": sorted(scanned_ids),
        "pending_scans": pending_scans,
        "scanned_accounts": len(scanned_ids),
        "complete": False,
        "players": players,
    }


def save_state(state):
    state["scanned_accounts"] = len(state["scanned_ids"])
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

    def get(self, path, params=None):
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            response = self.session.get(
                API + path,
                params=params,
                timeout=35,
            )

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

        raise RuntimeError("GDDL request retry loop ended unexpectedly.")



def fetch_random_account(client):
    """
    Fetch one randomly selected GDDL account.
    Cache the total account count so it only needs to be fetched once.
    """
    if not hasattr(client, "account_total"):
        payload = client.get(
            "/user",
            params={
                "limit": 1,
                "page": 0,
                "excludeBots": True,
            },
        )

        client.account_total = int(payload.get("total", 0))

        if client.account_total <= 0:
            raise RuntimeError("GDDL returned an invalid account total.")

    random_page = random.randrange(client.account_total)

    payload = client.get(
        "/user",
        params={
            "limit": 1,
            "page": random_page,
            "excludeBots": True,
        },
    )

    accounts = payload.get("data", [])

    if not isinstance(accounts, list) or not accounts:
        return None

    account = accounts[0]

    account_id = account.get("id")
    name = (
        account.get("username")
        or account.get("name")
        or account.get("global_name")
    )

    if account_id is None or not name:
        return None

    return {
        "id": str(account_id),
        "name": str(name).strip(),
    }


    root = payload.get("data", payload)

    if isinstance(root, dict):
        accounts = root.get("data", [])

        # Also accept an account object returned directly.
        if not isinstance(accounts, list) and root.get("id") is not None:
            accounts = [root]

    elif isinstance(root, list):
        accounts = root

    else:
        accounts = []

    if not isinstance(accounts, list):
        raise RuntimeError("Invalid random-account response from GDDL.")

    for account in accounts:
        if not isinstance(account, dict):
            continue

        account_id = account.get("id")
        name = (
            account.get("username")
            or account.get("name")
            or account.get("global_name")
        )

        if account_id is None:
            continue

        if not isinstance(name, str) or not name.strip():
            continue

        return {
            "id": str(account_id),
            "name": name.strip(),
        }

    return None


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
    path = f"/user/{scan['id']}/submissions"

    if scan["page"] == 0:
        payload = client.get(path)
    else:
        payload = client.get(
            path,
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
    total = int(payload.get("total") or len(submissions))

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

    # Replace the account's previous result.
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

    if account_id not in state["scanned_ids"]:
        state["scanned_ids"].append(account_id)

    state["pending_scans"].pop(account_id, None)

    state["scanned_ids"] = list(
        dict.fromkeys(state["scanned_ids"])
    )

    state["scanned_accounts"] = len(state["scanned_ids"])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    state = load_state()
    aredl_names = load_aredl_names()
    client = GDDLClient()

    started = time.monotonic()
    requests_this_run = 0
    completed_this_run = 0

    print(
        f"GDDL generation {state['generation']}: "
        f"{len(state['scanned_ids'])}/"
        f"{state['total_accounts']} unique accounts scanned; "
        f"{len(state['players'])} players with completions.",
        flush=True,
    )

    try:
        while time.monotonic() - started < RUN_SECONDS:

            # Resume an unfinished account before requesting another.
            pending_ids = [
                account_id
                for account_id in state["pending_scans"]
                if account_id in state["accounts_by_id"]
            ]

            if pending_ids:
                account_id = sorted(pending_ids)[0]
                account = state["accounts_by_id"][account_id]
                is_refresh = account_id in set(state["scanned_ids"])

            else:
                # Get one random account directly from the API.
                account = fetch_random_account(client)
                requests_this_run += 1

                if account is None:
                    raise RuntimeError(
                        "GDDL returned no account for a random-account request."
                    )

                account_id = account["id"]
                state["accounts_by_id"][account_id] = account

                is_refresh = (
                    account_id in set(state["scanned_ids"])
                )

                state["pending_scans"][account_id] = begin_scan(
                    account
                )

                # Persist the account before starting its submissions.
                save_state(state)

                print(
                    f"Selected random account: {account['name']}",
                    flush=True,
                )

            scan = state["pending_scans"][account_id]

            # Finish this account before selecting another one.
            # The runtime limit is checked only after the account finishes.
            while True:
                finished = process_submission_page(client, scan)
                requests_this_run += 1

                save_state(state)

                if finished:
                    break

            finish_scan(state, scan, aredl_names)
            completed_this_run += 1

            save_state(state)
            save_scores(state)

            print(
                f"{'Refreshed' if is_refresh else 'Scanned'} "
                f"{account['name']} "
                f"({len(state['scanned_ids'])}/"
                f"{state['total_accounts']} unique accounts; "
                f"{len(state['players'])} players with completions).",
                flush=True,
            )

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
