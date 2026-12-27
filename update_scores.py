#!/usr/bin/env python3
"""
Leaderboard updater with cached Pointercrate Legacy List support.
"""
import hashlib
import json
import os
import sys
import time
from datetime import date, datetime, timezone

import numpy as np
import requests

SOURCE = os.environ.get("SOURCE", "pointercrate")
OUT_DIR = os.environ.get("OUT_DIR", ".")
AS_OF = os.environ.get("AS_OF")
ACTIVE_TOP = 150                                # main + extended list (fetched live every run)
NO_OVERLAP_FACTOR = 0.9
SNAPSHOT_EVERY_DAYS = int(os.environ.get("SNAPSHOT_EVERY_DAYS", "90"))
MIN_FIT_PLAYERS = 15
LEGACY_CACHE_DAYS = 7                           # refresh legacy list once a week
HEADERS = {"User-Agent": "demonlist-leaderboard"}
STATE_PATH = os.path.join(OUT_DIR, "state.json")
SCORES_PATH = os.path.join(OUT_DIR, "scores.json")
LEGACY_CACHE_PATH = os.path.join(OUT_DIR, "legacy_cache.json")


def get(url, params=None):
    for attempt in range(6):
        r = requests.get(url, params=params, headers=HEADERS, timeout=40)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("rate limited: " + url)


def fetch_demon_records(base, d):
    recs = []
    if not d["verifier"].get("banned"):
        recs.append({"id": str(d["verifier"]["id"]), "name": d["verifier"]["name"]})
    rec_after = None
    while True:
        params = {"demon_id": d["id"], "progress": 100, "status": "APPROVED", "limit": 100}
        if rec_after is not None:
            params["after"] = rec_after
        page = get(base + "/v1/records/", params)
        for rec in page:
            p = rec["player"]
            if not p.get("banned"):
                recs.append({"id": str(p["id"]), "name": p["name"]})
        if len(page) < 100:
            break
        rec_after = page[-1]["id"]
        time.sleep(0.2)
    return recs


def load_pointercrate():
    base = "https://pointercrate.com" + "/api"
    all_demons, after = [], 0
    while True:
        page = get(base + "/v2/demons/listed/", {"limit": 100, "after": after})
        if not page:
            break
        all_demons += page
        after = page[-1]["position"]

    active_demons = [d for d in all_demons if d["position"] <= ACTIVE_TOP]
    legacy_demons = [d for d in all_demons if d["position"] > ACTIVE_TOP]

    legacy_data = {}
    need_refresh = True
    if os.path.exists(LEGACY_CACHE_PATH):
        with open(LEGACY_CACHE_PATH, encoding="utf-8") as f:
            cached = json.load(f)
        age_days = (time.time() - cached.get("ts", 0)) / 86400
        if age_days < LEGACY_CACHE_DAYS and cached.get("records"):
            legacy_data = cached["records"]
            need_refresh = False

    if need_refresh:
        print("Refreshing legacy cache (%d demons)..." % len(legacy_demons))
        legacy_data = {}
        for d in legacy_demons:
            legacy_data[str(d["id"])] = fetch_demon_records(base, d)
            time.sleep(0.2)
        os.makedirs(OUT_DIR, exist_ok=True)
        tmp = LEGACY_CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "records": legacy_data}, f, ensure_ascii=False)
        os.replace(tmp, LEGACY_CACHE_PATH)

    players, levels = {}, {}

    def add_list(d, plist):
        levels[d["position"]] = {"id": d["id"], "name": d["name"]}
        for p in plist:
            e = players.setdefault(p["id"], {"name": p["name"], "levels": {}})
            e["levels"][d["position"]] = d["id"]

    for d in active_demons:
        add_list(d, fetch_demon_records(base, d))
        time.sleep(0.2)

    for d in legacy_demons:
        plist = legacy_data.get(str(d["id"]))
        if plist is None:
            plist = fetch_demon_records(base, d)
            time.sleep(0.2)
        add_list(d, plist)

    return players, levels
