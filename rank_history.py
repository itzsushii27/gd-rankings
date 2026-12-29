
"""Daily rank snapshots and seven-day leaderboard movement."""
from datetime import date, timedelta


def _rank_map(rows, score_key):
    ranked = [row for row in rows if row.get(score_key) is not None]
    ranked.sort(key=lambda row: float(row[score_key]), reverse=True)

    result = {}
    previous_score = None
    rank = 1

    for index, row in enumerate(ranked):
        score = float(row[score_key])
        if index == 0 or score != previous_score:
            rank = index + 1
        result[str(row["id"])] = rank
        previous_score = score

    return result


def update_rank_history(rows, history, today):
    today_date = date.fromisoformat(str(today))
    snapshots = history.get("snapshots", []) if isinstance(history, dict) else []

    snapshots = [
        item for item in snapshots
        if isinstance(item, dict)
        and isinstance(item.get("date"), str)
        and isinstance(item.get("current"), dict)
        and isinstance(item.get("historical"), dict)
    ]

    changed = False
    today_text = today_date.isoformat()

    if not any(item["date"] == today_text for item in snapshots):
        snapshots.append({
            "date": today_text,
            "current": _rank_map(rows, "score"),
            "historical": _rank_map(rows, "hist"),
        })
        changed = True

    snapshots.sort(key=lambda item: item["date"])

    cutoff = today_date - timedelta(days=11)
    retained = [
        item for item in snapshots
        if date.fromisoformat(item["date"]) >= cutoff
    ]

    if len(retained) != len(snapshots):
        changed = True

    snapshots = retained
    target = today_date - timedelta(days=7)

    candidates = [
        item for item in snapshots
        if date.fromisoformat(item["date"]) <= target
    ]

    baseline = max(candidates, key=lambda item: item["date"], default=None)

    if baseline is not None:
        age = (target - date.fromisoformat(baseline["date"])).days
        if age > 2:
            baseline = None

    deltas = {"current": {}, "historical": {}}

    if baseline is not None:
        now_current = _rank_map(rows, "score")
        now_historical = _rank_map(rows, "hist")

        for player_id, current_rank in now_current.items():
            old_rank = baseline["current"].get(player_id)
            if old_rank is not None:
                deltas["current"][player_id] = int(old_rank) - current_rank

        for player_id, current_rank in now_historical.items():
            old_rank = baseline["historical"].get(player_id)
            if old_rank is not None:
                deltas["historical"][player_id] = int(old_rank) - current_rank

    return {"snapshots": snapshots}, deltas, changed
