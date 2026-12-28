#!/usr/bin/env python3
"""Leaderboard updater with Pointercrate current scoring and expanded AREDL history."""
import hashlib
import json
import os
import sys
import time
from datetime import date, datetime, timezone

import numpy as np
import requests

from aredl_historical import build_historical_dataset

SOURCE = os.environ.get("SOURCE", "pointercrate")
OUT_DIR = os.environ.get("OUT_DIR", ".")
AS_OF = os.environ.get("AS_OF")
ACTIVE_TOP = 150
NO_OVERLAP_FACTOR = 0.9
SCORE_BLOCK_SIZE = int(os.environ.get("SCORE_BLOCK_SIZE", "256"))
SNAPSHOT_EVERY_DAYS = int(os.environ.get("SNAPSHOT_EVERY_DAYS", "90"))
MIN_FIT_PLAYERS = 15
HISTORICAL_SCORING_VERSION = 3
LEGACY_CACHE_DAYS = 7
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
    base = "https://pointercrate.com/api"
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
        levels[d["position"]] = {
            "id": d["id"],
            "name": d["name"],
            "level_id": d.get("level_id"),
        }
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
    """Calculate current Pointercrate scores in blocks."""
    N, K = M.shape

    if N == 0:
        return np.array([], dtype=float)

    block_size = max(1, SCORE_BLOCK_SIZE)

    nn = M.sum(1)
    v = M.sum(0)

    pos = np.arange(1, K + 1, dtype=float)
    A = np.vstack([np.log(pos), np.ones(K)]).T
    coef = np.linalg.lstsq(A, np.log(v + 1), rcond=None)[0]
    expected = np.exp(A @ coef) - 1

    W = np.exp(-pos / 30) * np.clip(
        (v / np.maximum(expected, 1)) ** 0.5, 0.5, 1.0
    )

    h = M.argmax(1)
    X = M * W
    tot = X.sum(1)

    def make_prefix(X_block):
        return np.concatenate(
            [
                np.zeros((len(X_block), 1), dtype=float),
                np.cumsum(X_block, axis=1),
            ],
            axis=1,
        )

    margin_sum = np.zeros(N, dtype=float)
    total_blocks = (N + block_size - 1) // block_size

    print(
        "Scoring %d players in %d blocks (block size %d)..."
        % (N, total_blocks, block_size),
        flush=True,
    )

    for bi in range(total_blocks):
        i0 = bi * block_size
        i1 = min(i0 + block_size, N)

        Mi = M[i0:i1]
        Xi = X[i0:i1]
        hi = h[i0:i1]
        nni = nn[i0:i1]
        toti = tot[i0:i1]

        prefix_i = make_prefix(Xi)
        Mi_int = Mi.astype(np.int32)

        for bj in range(bi, total_blocks):
            j0 = bj * block_size
            j1 = min(j0 + block_size, N)

            Mj = M[j0:j1]
            Xj = X[j0:j1]
            hj = h[j0:j1]
            nnj = nn[j0:j1]
            totj = tot[j0:j1]

            prefix_j = prefix_i if bi == bj else make_prefix(Xj)

            Mj_float = Mj.astype(float)
            shared_w = Xi @ Mj_float.T

            if bi == bj:
                shared_n = Mi_int @ Mi_int.T
            else:
                shared_n = Mi_int @ Mj.astype(np.int32).T

            with np.errstate(divide="ignore", invalid="ignore"):
                a = 1 - shared_w / toti[:, None]
                b = 1 - shared_w / totj[None, :]
                m = np.maximum(a, b)
                pct = np.where(m > 1e-9, (a - b) / m, 0.0)

            x_extra = np.maximum(
                nni[:, None] - shared_n,
                nnj[None, :] - shared_n,
            )

            shared = pct * (1 + x_extra) / (2 + x_extra)

            hi_grid = hi[:, None]
            hj_grid = hj[None, :]

            w_hi = W[hi_grid]
            w_hj = W[hj_grid]

            with np.errstate(divide="ignore", invalid="ignore"):
                h_edge = np.where(
                    hi_grid < hj_grid,
                    (w_hi - w_hj) / np.maximum(w_hi, 1e-12),
                    np.where(
                        hi_grid > hj_grid,
                        -(w_hj - w_hi) / np.maximum(w_hj, 1e-12),
                        0.0,
                    ),
                )

            shared = np.clip(
                0.75 * shared + 0.25 * h_edge,
                -1.0,
                1.0,
            )

            x_harder_ij = prefix_i[:, hj]

            if bi == bj:
                x_harder_ji = x_harder_ij.T
            else:
                x_harder_ji = prefix_j[:, hi].T

            nov = NO_OVERLAP_FACTOR * np.where(
                hi_grid < hj_grid,
                x_harder_ij / (1 + x_harder_ij),
                np.where(
                    hi_grid > hj_grid,
                    -(x_harder_ji / (1 + x_harder_ji)),
                    0.0,
                ),
            )

            lam = np.clip(
                np.maximum(
                    shared_w / toti[:, None],
                    shared_w / totj[None, :],
                ),
                0,
                1,
            )

            margin = (1 - lam) * nov + lam * shared

            if bi == bj:
                upper = np.triu(margin, k=1)
                margin_sum[i0:i1] += (
                    upper.sum(axis=1) - upper.sum(axis=0)
                )
            else:
                margin_sum[i0:i1] += margin.sum(axis=1)
                margin_sum[j0:j1] -= margin.sum(axis=0)

        print(
            "Scoring progress: %d/%d blocks"
            % (bi + 1, total_blocks),
            flush=True,
        )

    return 100 + 100 * margin_sum / max(N - 1, 1)


def score_historical_players(M):
    """Score historical players using exclusive clears and (rank + 10)^-1.5 weights.

    Shared clears are excluded from both players' totals, except each
    player's own hardest clear, which is retained even if shared.
    """
    N, K = M.shape
    if N == 0:
        return np.array([], dtype=float)

    block_size = max(1, SCORE_BLOCK_SIZE)
    ranks = np.arange(1, K + 1, dtype=float)
    weights = 1.0 / np.power(ranks + 10.0, 1.5)

    X = M * weights
    total_weight = X.sum(1)
    hardest = M.argmax(1)

    margin_sum = np.zeros(N, dtype=float)
    total_blocks = (N + block_size - 1) // block_size

    print(
        "Historical scoring %d players in %d blocks (block size %d)..."
        % (N, total_blocks, block_size),
        flush=True,
    )

    for bi in range(total_blocks):
        i0 = bi * block_size
        i1 = min(i0 + block_size, N)

        Mi = M[i0:i1]
        Xi = X[i0:i1]
        hi = hardest[i0:i1]
        total_i = total_weight[i0:i1]

        for bj in range(bi, total_blocks):
            j0 = bj * block_size
            j1 = min(j0 + block_size, N)

            Mj = M[j0:j1]
            hj = hardest[j0:j1]
            total_j = total_weight[j0:j1]

            shared_weight = Xi @ Mj.astype(float).T

            # Retain each player's hardest clear even if shared.
            hardest_i_shared = Mj[:, hi].T.astype(float)
            hardest_j_shared = Mi[:, hj].astype(float)

            score_i = (
                total_i[:, None]
                - shared_weight
                + hardest_i_shared * weights[hi][:, None]
            )
            score_j = (
                total_j[None, :]
                - shared_weight
                + hardest_j_shared * weights[hj][None, :]
            )

            denominator = score_i + score_j
            with np.errstate(divide="ignore", invalid="ignore"):
                margin = np.divide(
                    score_i - score_j,
                    denominator,
                    out=np.zeros_like(denominator, dtype=float),
                    where=denominator > 1e-15,
                )

            if bi == bj:
                upper = np.triu(margin, k=1)
                margin_sum[i0:i1] += (
                    upper.sum(axis=1) - upper.sum(axis=0)
                )
            else:
                margin_sum[i0:i1] += margin.sum(axis=1)
                margin_sum[j0:j1] -= margin.sum(axis=0)

        print(
            "Historical scoring progress: %d/%d blocks"
            % (bi + 1, total_blocks),
            flush=True,
        )

    return 100 + 100 * margin_sum / max(N - 1, 1)


def fit_map(x, y):
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order].astype(float)
    blocks = []
    for i in range(len(ys)):
        blocks.append([ys[i], 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a = blocks.pop()
            c = blocks.pop()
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
    return hashlib.md5(
        ",".join(sorted(str(i) for i in level_ids)).encode()
    ).hexdigest()[:12]


def historical_scores(pids, hashes, scores, today):
    state = None
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as f:
            state = json.load(f)

    # Do not mix scores from the previous formula with the new formula.
    if state is not None and state.get("scoring_version") != HISTORICAL_SCORING_VERSION:
        print(
            "Historical scoring formula changed; starting a new historical baseline.",
            flush=True,
        )
        state = None

    if state is None:
        new_state = {
            "scoring_version": HISTORICAL_SCORING_VERSION,
            "baseline": today,
            "snap": {
                "date": today,
                "hash": dict(zip(pids, hashes)),
                "score": dict(zip(pids, map(float, scores))),
            },
            "maps": [],
            "adjusted": dict(zip(pids, map(float, scores))),
        }
        return (
            dict(zip(pids, map(float, scores))),
            {"baseline": today, "steps": 0, "provisional": False},
            new_state,
        )

    snap = state["snap"]
    idx = [
        i for i, p in enumerate(pids)
        if p in snap["hash"] and snap["hash"][p] == hashes[i]
    ]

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

    info = {
        "baseline": state["baseline"],
        "steps": len(state["maps"]),
        "provisional": True,
        "unchanged_players_used": len(idx),
    }

    new_state = None
    days = (
        date.fromisoformat(today) - date.fromisoformat(snap["date"])
    ).days

    if days >= SNAPSHOT_EVERY_DAYS and len(idx) >= MIN_FIT_PLAYERS:
        new_state = {
            "scoring_version": HISTORICAL_SCORING_VERSION,
            "baseline": state["baseline"],
            "snap": {
                "date": today,
                "hash": dict(zip(pids, hashes)),
                "score": dict(zip(pids, map(float, scores))),
            },
            "maps": state["maps"] + [step],
            "adjusted": dict(hist),
        }
        info.update(steps=len(new_state["maps"]), snapshot_taken=True)

    return hist, info, new_state


def _matrix(players, levels, max_position=None):
    if not players or not levels:
        return [], np.zeros((0, 0), dtype=np.uint8)

    K = max(int(position) for position in levels)
    if max_position is not None:
        K = int(max_position)

    pids = sorted(players)
    matrix = np.zeros((len(pids), K), dtype=np.uint8)

    for i, player_id in enumerate(pids):
        for position in players[player_id]["levels"]:
            position = int(position)
            if 1 <= position <= K:
                matrix[i, position - 1] = 1

    keep = matrix.sum(1) > 0
    return (
        [player_id for player_id, include in zip(pids, keep) if include],
        matrix[keep],
    )


def main():
    # Current Pointercrate scoring remains unchanged.
    current_players, current_levels = load_pointercrate()

    if not current_players:
        sys.exit("no Pointercrate data - not overwriting scores.json")

    current_pids, M_cur = _matrix(
        current_players, current_levels, ACTIVE_TOP
    )

    if not len(current_pids):
        sys.exit("no current Pointercrate clears - not overwriting scores.json")

    cur_scores = (
        score_players(M_cur) if len(current_pids) else np.array([])
    )
    cur_map = dict(zip(current_pids, map(float, cur_scores)))

    # Refresh and expand the historical dataset.
    players, levels = build_historical_dataset(
        current_players, current_levels
    )

    if not players or not levels:
        sys.exit("no expanded historical data - not overwriting scores.json")

    pids, M = _matrix(players, levels)

    if not len(pids):
        sys.exit("no historical clears - not overwriting scores.json")

    # New historical formula: exclusive clears with (rank + 10)^-1.5 weighting.
    full_scores = score_historical_players(M)

    # Map expanded historical scores onto the unchanged Pointercrate current order.
    has_cur = np.array([p in cur_map for p in pids], dtype=bool)
    combined_raw = full_scores.copy()

    if has_cur.sum() > 1:
        act_idx = np.where(has_cur)[0]
        current_values = np.array([cur_map[pids[i]] for i in act_idx])
        c_sorted = np.sort(current_values)
        f_sorted = np.sort(full_scores[act_idx])
        combined_raw[act_idx] = np.interp(
            current_values, c_sorted, f_sorted
        )

    hashes = [
        set_hash(players[p]["levels"].values()) for p in pids
    ]

    today = AS_OF or datetime.now(timezone.utc).date().isoformat()
    hist, info, new_state = historical_scores(
        pids, hashes, combined_raw, today
    )

    current_index = {p: i for i, p in enumerate(current_pids)}
    rows = []

    for i, player_id in enumerate(pids):
        h_all = int(M[i].argmax()) + 1
        sorted_pos = sorted(
            int(position) for position in players[player_id]["levels"]
        )
        lvl_list = [
            [position, levels.get(position, {}).get("name", "?")]
            for position in sorted_pos
        ]

        if player_id in current_index:
            ci = current_index[player_id]
            c_score = round(cur_map[player_id], 2)
            h_cur = int(M_cur[ci].argmax()) + 1
            cur_hardest = {
                "position": h_cur,
                "name": current_levels.get(h_cur, {}).get("name", "?"),
            }
            active_clears = int(M_cur[ci].sum())
        else:
            c_score = None
            cur_hardest = {
                "position": h_all,
                "name": levels.get(h_all, {}).get("name", "?"),
            }
            active_clears = 0

        rows.append({
            "id": player_id,
            "name": players[player_id]["name"],
            "score": c_score,
            "hist": round(float(hist[player_id]), 2),
            "clears": len(sorted_pos),
            "active_clears": active_clears,
            "hardest": cur_hardest,
            "hist_hardest": {
                "position": h_all,
                "name": levels.get(h_all, {}).get("name", "?"),
            },
            "levels": lvl_list,
        })

    # Current ranking remains primary; historical score remains the tie-breaker.
    rows.sort(
        key=lambda row: (
            -(row["score"] if row["score"] is not None else -1),
            -row["hist"],
        )
    )

    if os.path.exists(SCORES_PATH):
        with open(SCORES_PATH, encoding="utf-8") as f:
            old = json.load(f)

        if old.get("players") == rows and new_state is None:
            print("no changes - skipping write")
            return

    out = {
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": SOURCE,
        "levels": max(int(position) for position in levels),
        "player_count": len(rows),
        "active_player_count": len(current_pids),
        "historical": info,
        "players": rows,
    }

    os.makedirs(OUT_DIR, exist_ok=True)

    for path, obj in (
        (SCORES_PATH, out),
    ) + (((STATE_PATH, new_state),) if new_state else ()):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)

    print(
        "wrote %s: %d total (%d active), %d historical levels"
        % (SCORES_PATH, len(rows), len(current_pids), out["levels"])
    )


if __name__ == "__main__":
    main()
