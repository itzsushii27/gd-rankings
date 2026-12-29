
#!/usr/bin/env python3
"""Incrementally collect GDDL completion ratings."""

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

API = "https://gdladder.com/api"
OUT_DIR = Path(os.environ.get("OUT_DIR", "."))

OUTPUT = OUT_DIR / "gddl_scores.json"
STATE_FILE = OUT_DIR / "gddl_state.json"
AREDL_CACHE = OUT_DIR / "aredl_cache.json"

USER_PAGE_SIZE = 25
RUN_SECONDS = 200

RATE_LIMIT_RETRIES = 5
RATE_LIMIT_BASE_WAIT = 5
RATE_LIMIT_MAX_WAIT = 60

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
        json.dump(
            obj,
            file,
            ensure_ascii=False,
            separators=(",", ":")
        )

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
        "updated": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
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
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def get(self, path, params=None):
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            response = self.session.get(
                API + path,
                params=params,
                timeout=35,
            )

            if response.status_code == 429:
                if attempt >= RATE_LIMIT_RETRIES:
                    retry_after = response.headers.get("Retry-After")
                    raise RateLimitReached(
                        f"GDDL kept rate-limiting {path} after "
                        f"{RATE_LIMIT_RETRIES} retries "
                        f"(Retry-After={retry_after!r})."
                    )

                retry_after = response.headers.get("Retry-After")
                wait = None

                if retry_after:
                    try:
                        wait = max(1, float(retry_after))
                    except ValueError:
                        try:
                            retry_time = parsedate_to_datetime(
                                retry_after
                            )
                            wait = max(
                                1,
                                (
                                    retry_time
                                    - datetime.now(timezone.utc)
                                ).total_seconds()
                            )
                        except (
                            TypeError,
                            ValueError,
                            OverflowError
                        ):
                            wait = None

                if wait is None:
                    wait = min(
                        RATE_LIMIT_BASE_WAIT * (2 ** attempt),
                        RATE_LIMIT_MAX_WAIT,
                    )

                print(
                    f"GDDL HTTP 429 on {path}; "
                    f"waiting {wait:.1f}s before retry "
                    f"{attempt + 1}/{RATE_LIMIT_RETRIES}.",
                    flush=True,
                )

                time.sleep(wait)
                continue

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

        raise RateLimitReached(
            f"GDDL rate limit exhausted on {path}."
        )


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
        raise RuntimeError(
            "Invalid GDDL account directory response."
        )

    if not isinstance(accounts, list):
        raise RuntimeError(
            "GDDL account list was not a list."
        )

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
    # First request exactly matches the successful Colab approach:
    # no pagination parameters.
    if pending["page"] == 0:
        payload = client.get(
            f"/user/{pending['id']}/submissions"
        )
    else:
        payload = client.get(
            f"/user/{pending['id']}/submissions",
            params={
                "limit": pending["submission_limit"],
                "page": pending["page"],
            },
        )

    submissions = payload.get("submissions")

    if not isinstance(submissions, list):
        raise RuntimeError(
            f"Invalid submissions response for account "
            f"{pending['id']}."
        )

    limit = int(payload.get("limit") or 16)
    total = int(payload.get("total") or 0)

    if pending["page"] == 0:
        pending["submission_limit"] = limit
        pending["total_pages"] = max(
            1,
            math.ceil(total / limit)
        )

    for submission in submissions:
        if not isinstance(submission, dict):
            continue

        if submission.get("progress") != 100:
            continue

        level = submission.get("Level") or {}
        meta = level.get("Meta") or {}

        if not isinstance(level, dict):
            continue

        if not isinstance(meta, dict):
            meta = {}

        # Exclude Platformer levels.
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

    return pending["page"] >= pending["total_pages"]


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
    completed_since_save = 0

    print(
        f"GDDL generation {state['generation']}: "
        f"{len(state['players'])} known players.",
        flush=True,
    )

    try:
        while time.monotonic() - started < RUN_SECONDS:

            if state["account_index"] >= len(state["accounts"]):
                accounts, total = fetch_account_page(
                    client,
                    state["directory_page"]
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
                finish_account(
                    state,
                    pending,
                    aredl_names
                )

                completed_since_save += 1

                if state["scanned_accounts"] % 10 == 0:
                    print(
                        "GDDL scan: "
                        f"{state['scanned_accounts']:,}/"
                        f"{state['total_accounts']:,} accounts; "
                        f"{len(state['players']):,} players with "
                        "completions.",
                        flush=True,
                    )

            # Preserve the exact resume position after every request.
            save_state(state)

            if completed_since_save >= 10:
                save_scores(state)
                completed_since_save = 0

    except RateLimitReached as error:
        print(
            f"{error} Progress saved for the next run.",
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
