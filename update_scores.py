
#!/usr/bin/env python3
"""Leaderboard updater with Pointercrate current scoring and expanded AREDL history."""
import json
import os
import re
import sys
import time
from datetime import date, datetime, timezone

import numpy as np
import requests

from aredl_historical import build_historical_dataset
from historical_score import historical_scores
from rank_history import update_rank_history

SOURCE = os.environ.get("SOURCE", "pointercrate")
OUT_DIR = os.environ.get("OUT_DIR", ".")
AS_OF = os.environ.get("AS_OF")
ACTIVE_TOP = 150
NO_OVERLAP_FACTOR = 0.9
SCORE_BLOCK_SIZE = int(os.environ.get("SCORE_BLOCK_SIZE", "256"))
LEGACY_CACHE_DAYS = 7
HEADERS = {"User-Agent": "demonlist-leaderboard"}
STATE_PATH = os.path.join(OUT_DIR, "state.json")
SCORES_PATH = os.path.join(OUT_DIR, "scores.json")
LEGACY_CACHE_PATH = os.path.join(OUT_DIR, "legacy_cache.json")
RANK_HISTORY_PATH = os.path.join(OUT_DIR, "rank_history.json")
GDDL_PATH = os.path.join(OUT_DIR, "gddl_scores.json")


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


def append_gddl_players(rows):
    """Add eligible GDDL-only accounts to the Historical leaderboard."""
    if not os.path.exists(GDDL_PATH):
        print("No GDDL scores file found; skipping GDDL accounts.", flush=True)
        return

    with open(GDDL_PATH, encoding="utf-8") as f:
        data = json.load(f)

    def normalize(name):
        name = re.sub(r"\[[^\]]*\]", "", str(name or ""))
        return re.sub(r"\s+", " ", name).strip().casefold()

    existing_names = {
        normalize(row.get("name"))
        for row in rows
        if normalize(row.get("name"))
    }

    best_by_name = {}

    for player in data.get("players", []):
        if not isinstance(player, dict):
            continue

        name = str(player.get("name") or "").strip()
        normalized = normalize(name)

        if not normalized or normalized in existing_names:
            continue

        # Ignore GDDL only if BOTH conditions are true.
        if player.get("has_extreme") and player.get("aredl_name_match"):
            continue

        try:
            rating = float(player["score"])
        except (KeyError, TypeError, ValueError):
            continue

        if not np.isfinite(rating):
            continue

        previous = best_by_name.get(normalized)

        if previous is None or rating > previous["rating"]:
            best_by_name[normalized] = {
                "player": player,
                "rating": rating,
            }

    added = 0

    for normalized, entry in best_by_name.items():
        player = entry["player"]
        rating = round(entry["rating"], 2)
        hardest = player.get("hardest") or "Unknown level"

        rows.append({
            "id": "gddl:" + str(player["id"]),
            "name": player["name"],
            "score": None,
            "hist": rating,
            "clears": int(player.get("completed_levels", 0)),
            "active_clears": 0,
            "hardest": {
                "position": None,
                "name": hardest,
            },
            "hist_hardest": {
                "position": None,
                "name": hardest,
            },
            "levels": [],
            "source": "GDDL",
        })

        existing_names.add(normalized)
        added += 1

    print(f"Added {added} GDDL-only accounts to Historical.", flush=True)


def main():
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

    players, levels = build_historical_dataset(
        current_players, current_levels
    )

    if not players or not levels:
        sys.exit("no expanded historical data - not overwriting scores.json")

    pids, M = _matrix(players, levels)

    if not len(pids):
        sys.exit("no historical clears - not overwriting scores.json")

    today = AS_OF or datetime.now(timezone.utc).date().isoformat()
    state = None
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as f:
            state = json.load(f)
    before = json.dumps(state, sort_keys=True)

    hist, new_state = historical_scores(players, levels, pids, state)
    new_state.setdefault("baseline", today)
    if state and state.get("scoring_version") != new_state["scoring_version"]:
        new_state["baseline"] = today
    info = {"baseline": new_state["baseline"], "steps": 0,
            "provisional": False}
    if json.dumps(new_state, sort_keys=True) == before:
        new_state = None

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

    # Add GDDL-only players after calculating the established historical scores.
    append_gddl_players(rows)

    rows.sort(
        key=lambda row: (
            -(row["score"] if row["score"] is not None else -1),
            -row["hist"],
        )
    )

    # Store one ranking snapshot per UTC date and calculate seven-day movement.
    rank_history = {"snapshots": []}
    if os.path.exists(RANK_HISTORY_PATH):
        with open(RANK_HISTORY_PATH, encoding="utf-8") as f:
            rank_history = json.load(f)

    rank_history, rank_deltas, rank_history_changed = update_rank_history(
        rows, rank_history, today
    )

    for row in rows:
        player_id = str(row["id"])
        row["rank_delta_current"] = rank_deltas["current"].get(player_id)
        row["rank_delta_historical"] = rank_deltas["historical"].get(player_id)

    if os.path.exists(SCORES_PATH):
        with open(SCORES_PATH, encoding="utf-8") as f:
            old = json.load(f)

        if (
            old.get("players") == rows
            and new_state is None
            and not rank_history_changed
        ):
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

    files_to_write = [
        (SCORES_PATH, out),
        (RANK_HISTORY_PATH, rank_history),
    ]
    if new_state:
        files_to_write.append((STATE_PATH, new_state))

    for path, obj in files_to_write:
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
