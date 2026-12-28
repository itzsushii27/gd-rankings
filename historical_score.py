"""Historical score = F + E, a function of a player's beaten levels only.

F: pairwise margin against a player pool frozen on the first run.
E: 0.21 * ln(1 + (psi / 1.15) ** 14), uncapped.
Every level gets an F weight and a psi value once; they never change.
"""
import hashlib

import numpy as np

VERSION = 5
NEW_TOP_F = (17 / 16) ** 2.5
NEW_TOP_PSI = 1.8


def _gmean(values):
    return float(np.prod(values) ** (1 / len(values)))


def _freeze(players, levels):
    order = sorted(levels)
    registry = [
        {
            "key": levels[p]["id"],
            "gd": levels[p].get("gd_id"),
            "w": float((p + 15.0) ** -2.5),
            "u": float((p + 0.5) ** -1.15),
        }
        for p in order
    ]
    index = {p: i for i, p in enumerate(order)}
    pool = {}
    for player in players.values():
        clears = tuple(sorted(index[int(p)] for p in player["levels"]))
        if clears:
            pool[clears] = pool.get(clears, 0) + 1
    return {
        "scoring_version": VERSION,
        "registry": registry,
        "pool": [[list(k), n] for k, n in sorted(pool.items())],
        "cache": {},
    }


def _match_levels(state, levels):
    """Return {position: registry index}, registering unseen levels."""
    registry = state["registry"]
    by_key = {}
    for i, entry in enumerate(registry):
        for key in [entry["key"]] + entry.get("aliases", []):
            by_key[key] = i

    found = {p: by_key[v["id"]] for p, v in levels.items() if v["id"] in by_key}

    # Same GD level under a new source ID: keep its old values.
    by_gd = {}
    for i, entry in enumerate(registry):
        if entry["gd"] is not None and i not in found.values():
            by_gd.setdefault(entry["gd"], []).append(i)
    new = []
    for p, level in levels.items():
        if p in found:
            continue
        match = by_gd.get(level.get("gd_id"), [])
        if len(match) == 1 and match[0] not in found.values():
            found[p] = match[0]
            registry[match[0]].setdefault("aliases", []).append(level["id"])
        else:
            new.append(p)

    # Register easiest first, so several new top levels stack correctly.
    # AREDL order is used where available, else the unified position.
    def order_of(p, field):
        return levels[p].get(field) if field else p

    new.sort(key=lambda p: (levels[p].get("aredl_pos") or p), reverse=True)
    for p in new:
        field = "aredl_pos" if levels[p].get("aredl_pos") else None
        mine = order_of(p, field)
        known = [
            (order_of(q, field), i) for q, i in found.items()
            if order_of(q, field) is not None
        ]
        harder = max((k for k in known if k[0] < mine), default=None)
        easier = min((k for k in known if k[0] > mine), default=None)
        if harder is None:
            w = max(e["w"] for e in registry) * NEW_TOP_F
            u = max(e["u"] for e in registry) * NEW_TOP_PSI
        else:
            near = [registry[k[1]] for k in (harder, easier) if k]
            w = _gmean([e["w"] for e in near])
            u = _gmean([e["u"] for e in near])
        found[p] = len(registry)
        registry.append({
            "key": levels[p]["id"], "gd": levels[p].get("gd_id"),
            "w": w, "u": u,
        })
    return found


def _scorer(state):
    registry, pool = state["registry"], state["pool"]
    w = np.array([e["w"] for e in registry])
    u = np.array([e["u"] for e in registry])
    rows = len(pool)
    count = np.array([n for _, n in pool], dtype=float)
    size = [len(k) for k, _ in pool]
    row_of = np.repeat(np.arange(rows), size)
    level_of = np.concatenate([np.array(k) for k, _ in pool])
    total = np.bincount(row_of, weights=w[level_of], minlength=rows)
    hard = np.array([max(k, key=lambda i: w[i]) for k, _ in pool])
    holders = [[] for _ in registry]
    for r, (clears, _) in enumerate(pool):
        for i in clears:
            holders[i].append(r)
    others = count.sum() - 1

    def score(clears):
        mine = np.zeros(len(registry))
        mine[clears] = 1
        h = max(clears, key=lambda i: w[i])
        shared = np.bincount(
            row_of, weights=(mine * w)[level_of], minlength=rows)
        has_h = np.zeros(rows)
        has_h[holders[h]] = 1
        a = w[clears].sum() - shared + has_h * w[h]
        b = total - shared + mine[hard] * w[hard]
        d = a + b
        margin = np.divide(a - b, d, out=np.zeros(rows), where=d > 1e-15)
        f = 100 + 100 * float(count @ margin) / others
        psi = float(u[clears].sum())
        e = 0.21 * float(np.log1p((psi / 1.15) ** 14))
        return f + e

    return score


def historical_scores(players, levels, pids, state):
    """Return ({player_id: score}, state). Freezes on the first run."""
    levels = {int(p): v for p, v in levels.items()}
    if not state or state.get("scoring_version") != VERSION:
        if state and state.get("scoring_version", 0) > VERSION:
            raise RuntimeError("state.json is newer than this code")
        state = _freeze({p: players[p] for p in pids}, levels)
    found = _match_levels(state, levels)
    score = _scorer(state)
    old_cache, cache, out = state["cache"], {}, {}
    for pid in pids:
        clears = sorted({found[int(p)] for p in players[pid]["levels"]})
        key = hashlib.md5(",".join(map(str, clears)).encode()).hexdigest()[:16]
        if key not in cache:
            cache[key] = old_cache.get(key) or score(clears)
        out[pid] = cache[key]
    state["cache"] = cache
    return out, state
