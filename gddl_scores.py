
#!/usr/bin/env python3
"""Incrementally collect GDDL completion ratings."""

import json
import math
import os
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

USER_PAGE_SIZE = 100
SUBMISSION_PAGE_SIZE = 16

# Stay below the API's request limit.
REQUEST_INTERVAL = 0.70

# Leave time for GitHub Actions to commit the results.
RUN_SECONDS = 200

HEADERS = {"User-Agent": "gd-rankings-gddl/1.0"}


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

        for user in (
            activity.get("records", [])
            + activity.get("verifications", [])
        ):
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


def load_state():
    try:
        with STATE_FILE.open(encoding="utf-8") as file:
            state = json.load(file)

        if isinstance(state, dict):
            state.setdefault("directory_page", 0)
            state.setdefault("account_index", 0)
            state.setdefault("accounts", [])
            state.setdefault("pending", None)
            state.setdefault("scanned_accounts", 0)
            state.setdefault("total_accounts", 0)
            state.setdefault("generation", 1)
            state.setdefault("complete", False)
            state.setdefault("players", {})
            return state

    except (OSError, ValueError):
        pass

    return {
        "directory_page": 0,
        "account_index": 0,
        "accounts": [],
        "pending": None,
        "scanned_accounts": 0,
        "total_accounts": 0,
        "generation": 1,
        "complete": False,
        "players": {},
    }


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, separators=(",", ":"))

    os.replace(temporary, path)


def save_state(state):
    write_json(STATE_FILE, state)


def save_scores(state):
    players = sorted(
        state["players"].values(),
        key=lambda p: (
            str(p["name"]).casefold(),
            str(p["id"]),
        ),
    )

    output = {
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "complete": state["complete"],
        "generation": state["generation"],
        "scanned_accounts": state["scanned_accounts"],
        "total_accounts": state["total_accounts"],
        "player_count": len(players),
        "players": players,
    }

    write_json(OUTPUT, output)


class GDDLClient:
    def __init__(self):
        self.last_request = 0.0

    def get(self, path, params=None):
        elapsed = time.monotonic() - self.last_request

        if elapsed < REQUEST_INTERVAL:
            time.sleep(REQUEST_INTERVAL - elapsed)

        response = requests.get(
            API + path,
            params=params,
            headers=HEADERS,
            timeout=35,
        )

        self.last_request = time.monotonic()

        if response.status_code == 429:
            raise RateLimitReached()

        if not response.ok:
            raise RuntimeError(
                f"GDDL API error {response.status_code}: "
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


def begin_account(account):
    return {
        "id": account["id"],
        "name": account["name"],
        "page": 0,
        "total_pages": None,
        "best_rating": None,
        "hardest": None,
        "completed_levels": 0,
        "has_extreme": False,
    }


def process_submission_page(client, pending):
    payload = client.get(
        f"/user/{pending['id']}/submissions",
        params={
            "limit": SUBMISSION_PAGE_SIZE,
            "page": pending["page"],
        },
    )

    submissions = payload.get("submissions")

    if not isinstance(submissions, list):
        raise RuntimeError(
            f"Invalid submissions response for account {pending['id']}."
        )

    limit = int(payload.get("limit") or SUBMISSION_PAGE_SIZE)
    total = payload.get("total")

    if total is not None:
        pending["total_pages"] = max(
            1, math.ceil(int(total) / limit)
        )

    for submission in submissions:
        if not isinstance(submission, dict):
            continue

        try:
            progress = float(submission.get("progress", 0))
        except (TypeError, ValueError):
            continue

        if progress != 100:
            continue

        level = submission.get("Level")

        if not isinstance(level, dict):
            continue

        try:
            rating = float(level.get("rating"))
        except (TypeError, ValueError):
            continue

        meta = level.get("Meta")
        if not isinstance(meta, dict):
            meta = {}

        difficulty = str(
            meta.get("difficulty", "")
        ).casefold()

        if "extreme" in difficulty:
            pending["has_extreme"] = True

        pending["completed_levels"] += 1

        if (
            pending["best_rating"] is None
            or rating > pending["best_rating"]
        ):
            pending["best_rating"] = rating
            pending["hardest"] = (
                meta.get("name") or "Unknown level"
            )

    pending["page"] += 1

    if pending["total_pages"] is not None:
        return pending["page"] >= pending["total_pages"]

    # Fallback if the API does not provide a total.
    if len(submissions) < limit:
        pending["total_pages"] = pending["page"]
        return True

    return False


def finish_account(state, pending, aredl_names):
    if (
        pending["completed_levels"] > 0
        and pending["best_rating"] is not None
    ):
        name = pending["name"]

        state["players"][pending["id"]] = {
            "id": pending["id"],
            "name": name,
            "score": round(pending["best_rating"], 2),
            "hardest": pending["hardest"] or "Unknown level",
            "completed_levels": pending["completed_levels"],
            "has_extreme": pending["has_extreme"],
            "aredl_name_match": (
                normalize_name(name) in aredl_names
            ),
        }

    state["scanned_accounts"] += 1
    state["account_index"] += 1
    state["pending"] = None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    state = load_state()
    aredl_names = load_aredl_names()
    client = GDDLClient()

    if state["complete"]:
        state["directory_page"] = 0
        state["account_index"] = 0
        state["accounts"] = []
        state["pending"] = None
        state["scanned_accounts"] = 0
        state["generation"] += 1
        state["complete"] = False

    started = time.monotonic()
    pages_since_public_save = 0

    print(
        f"GDDL generation {state['generation']}: "
        f"{len(state['players'])} known players.",
        flush=True,
    )

    try:
        while time.monotonic() - started < RUN_SECONDS:

            # Load the next directory page when necessary.
            if state["account_index"] >= len(state["accounts"]):
                accounts, total = fetch_account_page(
                    client, state["directory_page"]
                )

                if not accounts:
                    state["complete"] = True
                    save_state(state)
                    save_scores(state)

                    print(
                        "GDDL scan complete: "
                        f"{state['scanned_accounts']} accounts scanned.",
                        flush=True,
                    )
                    return

                state["accounts"] = accounts
                state["account_index"] = 0
                state["directory_page"] += 1
                state["total_accounts"] = total

                save_state(state)

            account = state["accounts"][state["account_index"]]

            if state["pending"] is None:
                state["pending"] = begin_account(account)

            pending = state["pending"]

            finished = process_submission_page(client, pending)

            if finished:
                finish_account(state, pending, aredl_names)

            # Save the resume cursor after every successful page.
            save_state(state)

            pages_since_public_save += 1

            if pages_since_public_save >= 8:
                save_scores(state)
                pages_since_public_save = 0

    except RateLimitReached:
        print(
            "GDDL rate limit reached. Progress saved for the next run.",
            flush=True,
        )

    except Exception:
        save_state(state)
        save_scores(state)
        raise

    save_state(state)
    save_scores(state)

    print(
        "GDDL progress: "
        f"{state['scanned_accounts']:,}/"
        f"{state['total_accounts']:,} accounts scanned; "
        f"{len(state['players']):,} players with completions.",
        flush=True,
    )


if __name__ == "__main__":
    main()
