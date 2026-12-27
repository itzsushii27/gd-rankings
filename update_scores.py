#!/usr/bin/env python3
"""
Leaderboard updater.  Run it on a schedule (cron, GitHub Actions, a small server...).

It pulls every approved 100% record for the Pointercrate main + extended list (top 150),
scores every player with the pairwise formula, keeps the inflation-adjusted ("historical")
score, and writes scores.json next to index.html.  The website only reads scores.json.

    pip install requests numpy
    python update_scores.py

Files it writes (in OUT_DIR, default: the current folder):
    scores.json   what the website shows
    state.json    memory of past snapshots (needed for the Historical score) - keep this file!

Environment variables (all optional):
    SOURCE      "pointercrate" (default) or "aredl" (fallback / testing)
    OUT_DIR     where to write the files
    AS_OF       testing only, AREDL source: pretend it is this date, e.g. 2026-06-30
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
AS_OF = os.environ.get("AS_OF")                 # testing only
TOP = 150                                       # levels used (main + extended list)
NO_OVERLAP_FACTOR = 0.9                         # the "smudge" on no-shared-level wins
SNAPSHOT_EVERY_DAYS = int(os.environ.get("SNAPSHOT_EVERY_DAYS", "90"))   # how often a historical step is locked in
MIN_FIT_PLAYERS = 15                            # unchanged players needed to fit a step
HEADERS = {"User-Agent": "demonlist-leaderboard"}
STATE_PATH = os.path.join(OUT_DIR, "state.json")
SCORES_PATH = os.path.join(OUT_DIR, "scores.json")


# ----------------------------------------------------------------------------- data
def get(url, params=None):
    for attempt in range(6):
        r = requests.get(url, params=params, headers=HEADERS, timeout=40)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("rate limited: " + url)


def load_pointercrate():
    """players: id -> {"name", "levels": {position: level_id}} ; levels: position -> {"id","name"}"""
    base = "https://pointercrate.com/api"
    demons, after = [], 0
    while len(demons) < TOP:
        page = get(base + "/v2/demons/listed/", {"limit": 100, "after": after})
        if not page:
            break
        demons += page
        after = page[-1]["position"]
    demons = demons[:TOP]
    players, levels = {}, {}

    def add(p, d):
        if p.get("banned"):
            return
        e = players.setdefault(str(p["id"]), {"name": p["name"], "levels": {}})
        e["levels"][d["position"]] = d["id"]

    for d in demons:
        levels[d["position"]] = {"id": d["id"], "name": d["name"]}
        add(d["verifier"], d)
        rec_after = None
        while True:
            params = {"demon_id": d["id"], "progress": 100, "status": "APPROVED", "limit": 100}
            if rec_after is not None:
                params["after"] = rec_after
            page = get(base + "/v1/records/", params)
            for rec in page:
                add(rec["player"], d)
            if len(page) < 100:
                break
            rec_after = page[-1]["id"]
            time.sleep(0.2)
        time.sleep(0.2)
    return players, levels


def load_aredl():
    url = "https://raw.githubusercontent.com/potatdesigns/demonlist/cache/data/records-index.json"
    data = get(url)
    players, levels = {}, {}
    for pid, p in data["players"].items():
        for l in p["levels"]:
            pos = l["position"]
            if not 1 <= pos <= TOP:
                continue
            if AS_OF and l.get("achievedAt") and l["achievedAt"][:10] > AS_OF:
                continue
            levels[pos] = {"id": l["levelId"], "name": l["levelName"]}
            players.setdefault(pid, {"name": p["name"], "levels": {}})["levels"][pos] = l["levelId"]
    return players, levels


# ----------------------------------------------------------------------------- the formula
def score_players(M):
    """M: players x levels (0/1), column 0 = hardest level. Returns scores centered on 100."""
    N, K = M.shape
    nn = M.sum(1)
    v = M.sum(0)
    pos = np.arange(1, K + 1, dtype=float)
    # level value: falls with position, discounted if a level has far fewer victors than its position predicts
    A = np.vstack([np.log(pos), np.ones(K)]).T
    coef = np.linalg.lstsq(A, np.log(v + 1), rcond=None)[0]
    expected = np.exp(A @ coef) - 1
    W = np.exp(-pos / 30) * np.clip((v / np.maximum(expected, 1)) ** 0.5, 0.5, 1.0)

    h = M.argmax(1)                                   # hardest clear
    X = M * W
    tot = X.sum(1)
    shared_w = X @ M.T
    shared_n = M @ M.T
    C = np.hstack([np.zeros((N, 1)), np.cumsum(M, axis=1)])
    x_harder = C[:, h]                                # clears of i that are harder than k's hardest
    ui = nn[:, None] - shared_n
    uk = nn[None, :] - shared_n
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1 - shared_w / tot[:, None]
        b = 1 - shared_w / tot[None, :]
        m = np.maximum(a, b)
        pct = np.where(m > 1e-9, (a - b) / m, 0.0)
    # shared levels: unmatched-share margin, times (1+x)/(2+x) with x = the winner's extra levels
    x_extra = np.maximum(ui, uk)
    shared = pct * (1 + x_extra) / (2 + x_extra)
    # nothing in common: the harder hardest clear wins x/(1+x), times the factor
    hi, hk = h[:, None], h[None, :]
    nov = NO_OVERLAP_FACTOR * np.where(hi < hk, x_harder / (1 + x_harder),
                                       np.where(hi > hk, -(x_harder.T / (1 + x_harder.T)), 0.0))
    # blend by how much value the pair shares (overlap coefficient)
    lam = np.clip(np.maximum(shared_w / tot[:, None], shared_w / tot[None, :]), 0, 1)
    margin = (1 - lam) * nov + lam * shared
    np.fill_diagonal(margin, 0)
    return 100 + 100 * margin.sum(1) / max(N - 1, 1)


# ----------------------------------------------------------------------------- historical score
def fit_map(x, y):
    """Monotone (never reversing) curve through the unchanged players: new score -> old score."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order].astype(float)
    blocks = []
    for i in range(len(ys)):                      # pool-adjacent-violators
        blocks.append([ys[i], 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a = blocks.pop(); c = blocks.pop()
            n = a[1] + c[1]
            blocks.append([(a[0] * a[1] + c[0] * c[1]) / n, n])
    fit = np.concatenate([[b[0]] * b[1] for b in blocks])
    ux = np.unique(xs)
    uy = np.array([fit[xs == u].mean() for u in ux])
    return {"ux": [float(a) for a in ux], "uy": [float(a) for a in uy]}


def apply_map(m, s):
    ux, uy = np.array(m["ux"]), np.array(m["uy"])
    s = np.asarray(s, float)
    out = np.interp(s, ux, uy)
    out = np.where(s < ux[0], uy[0] + (s - ux[0]), out)      # straight continuation beyond the data
    return np.where(s > ux[-1], uy[-1] + (s - ux[-1]), out)


def set_hash(level_ids):
    return hashlib.md5(",".join(sorted(str(i) for i in level_ids)).encode()).hexdigest()[:12]


def historical_scores(pids, hashes, scores, today):
    """Returns (hist dict, info dict, new_state or None)."""
    state = None
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as f:
            state = json.load(f)
    if state is None:                                           # first run: this day is the baseline
        new_state = {"baseline": today, "snap": {"date": today, "hash": dict(zip(pids, hashes)),
                                                "score": dict(zip(pids, map(float, scores)))},
                     "maps": [], "adjusted": dict(zip(pids, map(float, scores)))}
        return dict(zip(pids, map(float, scores))), {"baseline": today, "steps": 0, "provisional": False}, new_state

    snap = state["snap"]
    idx = [i for i, p in enumerate(pids) if p in snap["hash"] and snap["hash"][p] == hashes[i]]
    if len(idx) >= MIN_FIT_PLAYERS:
        x = np.array([scores[i] for i in idx])
        y = np.array([snap["score"][pids[i]] for i in idx])
        step = fit_map(x, y)                                    # today's scale -> last snapshot's scale
    else:
        step = {"ux": [0.0, 200.0], "uy": [0.0, 200.0]}
    chain = [step] + list(reversed(state["maps"]))
    hist = {}
    for i, p in enumerate(pids):
        prev = state["adjusted"].get(p)
        if p in snap["hash"] and snap["hash"][p] == hashes[i] and prev is not None:
            hist[p] = prev                                      # unchanged: pinned, exactly the same
            continue
        s = np.array([scores[i]])
        for m in chain:
            s = apply_map(m, s)
        val = float(s[0])
        if prev is not None:
            val = max(val, prev)                                # gaining clears never lowers it
        hist[p] = val
    info = {"baseline": state["baseline"], "steps": len(state["maps"]), "provisional": True,
            "unchanged_players_used": len(idx)}
    new_state = None
    days = (date.fromisoformat(today) - date.fromisoformat(snap["date"])).days
    if days >= SNAPSHOT_EVERY_DAYS and len(idx) >= MIN_FIT_PLAYERS:   # lock this step in
        new_state = {"baseline": state["baseline"],
                     "snap": {"date": today, "hash": dict(zip(pids, hashes)),
                              "score": dict(zip(pids, map(float, scores)))},
                     "maps": state["maps"] + [step], "adjusted": dict(hist)}
        info.update(steps=len(new_state["maps"]), snapshot_taken=True)
    return hist, info, new_state


# ----------------------------------------------------------------------------- main
# ----------------------------------------------------------------------------- main
def main():
    try:
        players, levels = load_pointercrate() if SOURCE == "pointercrate" else load_aredl()
    except Exception as e:
        print("Pointercrate failed (%s); falling back to AREDL records." % e)
        players, levels = load_aredl()
    if not players:
        sys.exit("no data - not overwriting scores.json")
    K = min(TOP, max(levels))
    pids = sorted(players)
    M = np.zeros((len(pids), K))
    for i, p in enumerate(pids):
        for pos in players[p]["levels"]:
            if 1 <= pos <= K:
                M[i, pos - 1] = 1
    keep = M.sum(1) > 0
    pids = [p for p, k in zip(pids, keep) if k]
    M = M[keep]
    scores = score_players(M)
    hashes = [set_hash(players[p]["levels"].values()) for p in pids]
    today = AS_OF or datetime.now(timezone.utc).date().isoformat()
    hist, info, new_state = historical_scores(pids, hashes, scores, today)

    rows = []
    for i, p in enumerate(pids):
        h = int(M[i].argmax()) + 1
        rows.append({"id": p, "name": players[p]["name"], "score": round(float(scores[i]), 2),
                     "hist": round(float(hist[p]), 2), "clears": int(M[i].sum()),
                     "hardest": {"position": h, "name": levels.get(h, {}).get("name", "?")}})
    rows.sort(key=lambda r: -r["score"])

    if os.path.exists(SCORES_PATH):
        with open(SCORES_PATH, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("players") == rows and new_state is None:
            print("no changes - skipping write")
            return

    out = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": SOURCE,
           "levels": K, "player_count": len(rows), "historical": info, "players": rows}
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, obj in ((SCORES_PATH, out),) + (((STATE_PATH, new_state),) if new_state else ()):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)                                    # never leaves a half-written file
    print("wrote %s: %d players, %d levels, historical %s" % (SCORES_PATH, len(rows), K, info))


if __name__ == "__main__":
    main()
