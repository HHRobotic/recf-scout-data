"""Prediction accuracy, overall and by region. Reads out/v1 only, so it makes no API calls.

Walk-forward: each date's matches are predicted by a model fitted only on earlier dates,
using only what was known before that date."""
import collections, glob, json, pathlib
import numpy as np

H, EV, M = collections.defaultdict(list), {}, {}
for f in glob.glob("out/v1/teams/*.json"):
    team, d = pathlib.Path(f).stem, json.load(open(f, encoding="utf-8"))
    EV[team] = {e["event_id"]: e for e in d["events"] if e.get("start")}
    for x in d["matches"]:
        if x.get("scored") and x.get("elo_before") is not None and x["event_id"] in EV[team]:
            date = EV[team][x["event_id"]]["start"]
            order = ({6: 2.5}.get(x["round"], x["round"]), x["matchnum"])
            H[team].append((date, x["score_for"] - x["score_against"], x["event_id"], order, x["elo_before"]))
            key = (date, x["event_id"], x["name"], x["round"], x["instance"])
            M.setdefault(key, {})[x["color"]] = (team, x["partners"], x["score_for"])

F = {}
for team, rows in H.items():
    for date, _, event, _, elo in sorted(rows, key=lambda r: (r[0], r[2], r[3])):
        if (team, event) in F:
            continue
        past = [r[1] for r in rows if r[0] < date]
        n = len(past)
        old = [e for e in EV[team].values() if e["start"] < date]
        def avg(k):
            v = [e[k] for e in old if e.get(k) is not None]
            return sum(v) / len(v) if v else 0
        solo = max([(e.get("driver") or 0) + (e.get("programming") or 0) for e in old], default=0)
        F[team, event] = [elo / 400, sum((m > 0) - (m < 0) for m in past) / (n + 8), np.log1p(n) / 4,
                          avg("ccwm") / 50, avg("opr") / 50, avg("dpr") / 50, solo / 100]

X, y, dates, events = [], [], [], []
for key, v in sorted(M.items()):
    if len(v) != 2 or v["red"][2] == v["blue"][2]:
        continue
    side = {c: np.mean([F[t, key[1]] for t in [v[c][0], *v[c][1]] if (t, key[1]) in F], axis=0) for c in v}
    X.append(side["red"] - side["blue"])
    y.append(v["red"][2] > v["blue"][2])
    dates.append(key[0])
    events.append(key[1])
X, y, dates = np.array(X), np.array(y, float), np.array(dates)

def fit(A, b):
    w = np.zeros(A.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-A @ w))
        w += np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + np.eye(len(w)), A.T @ (b - p) - w)
    return w

listing = json.load(open("out/v1/events.json", encoding="utf-8"))
listing = listing.get("events", listing) if isinstance(listing, dict) else listing
region = {e["id"]: e.get("region") or "Unknown" for e in listing}
tally = collections.defaultdict(lambda: [0, 0, 0])  # matches, model right, Elo right
for date in sorted(set(dates)):
    train, test = dates < date, np.flatnonzero(dates == date)
    if train.sum() < 500:
        continue
    w, e = fit(X[train], y[train]), fit(X[train][:, :1], y[train])
    for i in test:
        model, elo = (X[i] @ w > 0) == y[i], (X[i, 0] * e[0] > 0) == y[i]
        for k in ("", region.get(events[i], "Unknown")):
            tally[k][0] += 1
            tally[k][1] += int(model)
            tally[k][2] += int(elo)

row = lambda k: {"region": k, "matches": tally[k][0], "model": tally[k][1], "elo": tally[k][2]}
out = {"overall": row(""), "regions": sorted((row(k) for k in list(tally) if k and tally[k][0] >= 30), key=lambda r: -r["matches"])}
path, text = pathlib.Path("out/v1/accuracy.json"), json.dumps(out, separators=(",", ":"))
if not path.exists() or path.read_text(encoding="utf-8") != text:
    path.write_text(text, encoding="utf-8")
print(out["overall"], len(out["regions"]), "regions")

# Per-event red win chances, as they would have been before each event, for the site's finished-match look-back.
chances = collections.defaultdict(dict)
keys = [k for k, v in sorted(M.items()) if len(v) == 2 and v["red"][2] != v["blue"][2]]
for date in sorted(set(dates)):
    train, test = dates < date, np.flatnonzero(dates == date)
    if train.sum() < 500:
        continue
    w = fit(X[train], y[train])
    for i in test:
        red = M[keys[i]]["red"]
        chances[events[i]][f"{keys[i][2]}|{','.join(sorted([red[0], *red[1]]))}"] = round(float(1 / (1 + np.exp(-X[i] @ w))), 3)
folder = pathlib.Path("out/v1/predictions")
folder.mkdir(exist_ok=True)
for event, rows in chances.items():
    file, body = folder / f"{event}.json", json.dumps(rows, sort_keys=True, separators=(",", ":"))
    if not file.exists() or file.read_text(encoding="utf-8") != body:
        file.write_text(body, encoding="utf-8")
print(len(chances), "events with look-back chances")

# Competition level per event, 0 to 100 (50 is typical), from scores only so it works across regions.
scores = collections.defaultdict(lambda: {"qual": [], "playoff": [], "margin": [], "top": 0})
for key, v in M.items():
    if len(v) == 2:
        a, b = v["red"][2], v["blue"][2]
        s = scores[key[1]]
        s["qual" if key[3] == 2 else "playoff"].append(max(a, b))
        s["margin"].append(abs(a - b))
        s["top"] = max(s["top"], a, b)
stats = {e: {"win": np.mean(s["qual"] or s["playoff"]), "top": s["top"], "playoff": np.mean(s["playoff"] or s["qual"]),
             "margin": np.mean(s["margin"])} for e, s in scores.items()}
starts = {e: EV[t][e]["start"][:10] for t, e in F}

# An event's level is worked out once, from events held up to its date, then kept for good.
file = pathlib.Path("out/v1/levels.json")
levels = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
levels = {e: row for e, row in levels.items() if row.get("frozen")}

def percentile(k, x, pool):
    values = np.sort([stats[i][k] for i in pool])
    return (np.searchsorted(values, x, "left") + np.searchsorted(values, x, "right")) / 2 / len(values) * 100

for e, s in stats.items():
    if str(e) in levels or e not in starts:
        continue
    pool = [i for i in stats if i in starts and starts[i] <= starts[e]]
    raw = np.mean([percentile("win", s["win"], pool), percentile("top", s["top"], pool),
                   percentile("playoff", s["playoff"], pool), 100 - percentile("margin", s["margin"], pool)])
    n = len(pool)  # early in a season there is little to compare with, so stay near 50
    levels[str(e)] = {"level": round(float(50 + (raw - 50) * n / (n + 10))), "frozen": True,
                      **{k: round(float(x), 1) for k, x in s.items()}}
body = json.dumps(levels, sort_keys=True, separators=(",", ":"))
if not file.exists() or file.read_text(encoding="utf-8") != body:
    file.write_text(body, encoding="utf-8")
print(len(levels), "event levels")

# One competition level per team: the average over the events it has played. For the ratings table.
team_levels = {team: round(float(np.mean(v))) for team, ev in EV.items() if (v := [levels[str(e)]["level"] for e in ev if str(e) in levels])}
file, body = pathlib.Path("out/v1/team_levels.json"), json.dumps(team_levels, sort_keys=True, separators=(",", ":"))
if not file.exists() or file.read_text(encoding="utf-8") != body:
    file.write_text(body, encoding="utf-8")
print(len(team_levels), "team levels")
