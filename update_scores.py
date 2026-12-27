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


def score_players(M):
    N, K = M.shape
    nn = M.sum(1)
    v = M.sum(0)
    pos = np.arange(1, K + 1, dtype=float)
    A = np.vstack([np.log(pos), np.ones(K)]).T
    coef = np.linalg.lstsq(A, np.log(v + 1), rcond=None)[0]
    expected = np.exp(A @ coef) - 1
    W = np.exp(-pos / 30) * np.clip((v / np.maximum(expected, 1)) ** 0.5, 0.5, 1.0)

    h = M.argmax(1)
    X = M * W
    tot = X.sum(1)
    shared_w = X @ M.T
    shared_n = M @ M.T
    C = np.hstack([np.zeros((N, 1)), np.cumsum(X, axis=1)])
    x_harder = C[:, h]
    ui = nn[:, None] - shared_n
    uk = nn[None, :] - shared_n
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1 - shared_w / tot[:, None]
        b = 1 - shared_w / tot[None, :]
        m = np.maximum(a, b)
        pct = np.where(m > 1e-9, (a - b) / m, 0.0)
    x_extra = np.maximum(ui, uk)
    shared = pct * (1 + x_extra) / (2 + x_extra)

    # Hardest-level bias: beating the harder top demon adds a direct edge even on shared pools
    hi, hk = h[:, None], h[None, :]
    w_hi, w_hk = W[hi], W[hk]
    with np.errstate(divide="ignore", invalid="ignore"):
        h_edge = np.where(hi < hk, (w_hi - w_hk) / np.maximum(w_hi, 1e-12),
                 np.where(hi > hk, -(w_hk - w_hi) / np.maximum(w_hk, 1e-12), 0.0))
    shared = np.clip(0.75 * shared + 0.25 * h_edge, -1.0, 1.0)

    nov = NO_OVERLAP_FACTOR * np.where(hi < hk, x_harder / (1 + x_harder),
                                       np.where(hi > hk, -(x_harder.T / (1 + x_harder.T)), 0.0))
    lam = np.clip(np.maximum(shared_w / tot[:, None], shared_w / tot[None, :]), 0, 1)
    margin = (1 - lam) * nov + lam * shared
    np.fill_diagonal(margin, 0)
    return 100 + 100 * margin.sum(1) / max(N - 1, 1)

def fit_map(x, y):
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order].astype(float)
    blocks = []
    for i in range(len(ys)):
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
    out = np.where(s < ux[0], uy[0] + (s - ux[0]), out)
    return np.where(s > ux[-1], uy[-1] + (s - ux[-1]), out)

def set_hash(level_ids):
    return hashlib.md5(",".join(sorted(str(i) for i in level_ids)).encode()).hexdigest()[:12]

def historical_scores(pids, hashes, scores, today):
    state = None
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as f:
            state = json.load(f)
    if state is None:
        new_state = {"baseline": today, "snap": {"date": today, "hash": dict(zip(pids, hashes)),
                                                "score": dict(zip(pids, map(float, scores)))},
                     "maps": [], "adjusted": dict(zip(pids, map(float, scores)))}
        return dict(zip(pids, map(float, scores))), {"baseline": today, "steps": 0, "provisional": False}, new_state

    snap = state["snap"]
    idx = [i for i, p in enumerate(pids) if p in snap["hash"] and snap["hash"][p] == hashes[i]]
    if len(idx) >= MIN_FIT_PLAYERS:
        x = np.array([scores[i] for i in idx])
        y = np.array([snap["score"][pids[i]] for i in idx])
        step = fit_map(x, y)
    else:
        step = {"ux": [0.0, 200.0], "uy": [0.0, 200.0]}
    chain = [step] + list(reversed(state["maps"]))
    hist = {}
    for i, p in enumerate(pids):
        prev = state["adjusted"].get(p)
        if p in snap["hash"] and snap["hash"][p] == hashes[i] and prev is not None:
            hist[p] = prev
            continue
        s = np.array([scores[i]])
        for m in chain:
            s = apply_map(m, s)
        val = float(s[0])
        if prev is not None:
            val = max(val, prev)
        hist[p] = val
    info = {"baseline": state["baseline"], "steps": len(state["maps"]), "provisional": True,
            "unchanged_players_used": len(idx)}
    new_state = None
    days = (date.fromisoformat(today) - date.fromisoformat(snap["date"])).days
    if days >= SNAPSHOT_EVERY_DAYS and len(idx) >= MIN_FIT_PLAYERS:
        new_state = {"baseline": state["baseline"],
                     "snap": {"date": today, "hash": dict(zip(pids, hashes)),
                              "score": dict(zip(pids, map(float, scores)))},
                     "maps": state["maps"] + [step], "adjusted": dict(hist)}
        info.update(steps=len(new_state["maps"]), snapshot_taken=True)
    return hist, info, new_state

def main():
    players, levels = load_pointercrate()
    if not players:
        sys.exit("no data - not overwriting scores.json")
    K = max(levels)
    pids = sorted(players)
    M = np.zeros((len(pids), K))
    for i, p in enumerate(pids):
        for pos in players[p]["levels"]:
            if 1 <= pos <= K:
                M[i, pos - 1] = 1
    keep = M.sum(1) > 0
    pids = [p for p, k in zip(pids, keep) if k]
    M = M[keep]

    # 1. Natural pairwise scores across the full list (Main + Extended + Legacy)
    full_scores = score_players(M)

    # 2. Natural pairwise scores strictly on Top 150 (Current)
    M_cur = M[:, :ACTIVE_TOP]
    has_cur = M_cur.sum(1) > 0
    cur_pids = [p for p, k in zip(pids, has_cur) if k]
    cur_scores = score_players(M_cur[has_cur]) if cur_pids else np.array([])
    cur_map = dict(zip(cur_pids, map(float, cur_scores)))

    # 3. Smoothly map Current scores onto the full-pool scale so active order matches Current
    #    while keeping every Legacy player at their natural full-pool score (no artificial caps)
    combined_raw = full_scores.copy()
    if len(cur_pids) > 1:
        act_idx = np.where(has_cur)[0]
        c_sorted = np.sort(cur_scores)
        f_sorted = np.sort(full_scores[act_idx])
        combined_raw[act_idx] = np.interp(cur_scores, c_sorted, f_sorted)

    hashes = [set_hash(players[p]["levels"].values()) for p in pids]
    today = AS_OF or datetime.now(timezone.utc).date().isoformat()
    hist, info, new_state = historical_scores(pids, hashes, combined_raw, today)

    rows = []
    for i, p in enumerate(pids):
        h_all = int(M[i].argmax()) + 1
        sorted_pos = sorted(pos for pos in players[p]["levels"] if 1 <= pos <= K)
        lvl_list = [[pos, levels.get(pos, {}).get("name", "?")] for pos in sorted_pos]
        c_score = round(cur_map[p], 2) if p in cur_map else None
        if p in cur_map:
            h_cur = int(M_cur[i].argmax()) + 1
            cur_hardest = {"position": h_cur, "name": levels.get(h_cur, {}).get("name", "?")}
        else:
            cur_hardest = {"position": h_all, "name": levels.get(h_all, {}).get("name", "?")}
        rows.append({
            "id": p,
            "name": players[p]["name"],
            "score": c_score,
            "hist": round(float(hist[p]), 2),
            "clears": len(sorted_pos),
            "active_clears": int(M_cur[i].sum()),
            "hardest": cur_hardest,
            "hist_hardest": {"position": h_all, "name": levels.get(h_all, {}).get("name", "?")},
            "levels": lvl_list
        })
    rows.sort(key=lambda r: (-(r["score"] if r["score"] is not None else -1), -r["hist"]))

    if os.path.exists(SCORES_PATH):
        with open(SCORES_PATH, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("players") == rows and new_state is None:
            print("no changes - skipping write")
            return

    out = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": SOURCE,
           "levels": K, "player_count": len(rows), "active_player_count": len(cur_pids),
           "historical": info, "players": rows}
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, obj in ((SCORES_PATH, out),) + (((STATE_PATH, new_state),) if new_state else ()):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)
    print("wrote %s: %d total (%d active), %d levels" % (SCORES_PATH, len(rows), len(cur_pids), K))

if __name__ == "__main__":
    main()

