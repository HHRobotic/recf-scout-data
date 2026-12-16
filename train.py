"""Train match prediction models on your own PC. Reads out/v1 only (no API calls).

    pip install numpy scikit-learn
    python train.py

Every input uses only data from before the match's event date. Models are chosen on past data by
training on earlier dates and testing on later ones. Events after HOLDOUT are never used to choose."""
import collections, datetime as dt, glob, json, math, pathlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge

HOLDOUT = "2026-12-17"
H, EV, M = collections.defaultdict(list), {}, {}
for f in glob.glob("out/v1/teams/*.json"):
    team, d = pathlib.Path(f).stem, json.load(open(f, encoding="utf-8"))
    EV[team] = {e["event_id"]: e for e in d["events"] if e.get("start")}
    for x in d["matches"]:
        if x.get("scored") and x.get("elo_before") is not None and x["event_id"] in EV[team]:
            day = EV[team][x["event_id"]]["start"][:10]
            order = ({6: 2.5}.get(x["round"], x["round"]), x["matchnum"])
            H[team].append((day, order, x["event_id"], x["score_for"], x["score_against"], x["elo_before"]))
            M.setdefault((day, x["event_id"], x["name"], x["round"], x["instance"]), {})[x["color"]] = (team, x["partners"], x["score_for"])

F = {}
def features(team, event):
    if (team, event) in F:
        return F[team, event]
    day = EV[team][event]["start"][:10]
    elo = min((r for r in H[team] if r[2] == event), key=lambda r: r[1])[5]
    past = sorted((r for r in H[team] if r[0] < day), key=lambda r: (r[0], r[1]))
    old = [e for e in EV[team].values() if e["start"][:10] < day]
    n = len(past)
    margin = [r[3] - r[4] for r in past]
    avg = lambda v: sum(v) / len(v) if v else 0
    ev = lambda k: [e[k] for e in old if e.get(k) is not None]
    rest = (dt.date.fromisoformat(day) - dt.date.fromisoformat(past[-1][0])).days if past else 60
    F[team, event] = [elo / 400, sum((m > 0) - (m < 0) for m in margin) / (n + 8), np.log1p(n) / 4,
        sum(margin) / (n + 8) / 50, avg(margin[-6:]) / 50, avg([r[3] for r in past]) / 100, avg([r[4] for r in past]) / 100,
        avg(ev("ccwm")) / 50, avg(ev("opr")) / 50, avg(ev("dpr")) / 50,
        max(ev("driver"), default=0) / 100, max(ev("programming"), default=0) / 100, min(rest, 60) / 60]
    return F[team, event]

X, margin, days, events = [], [], [], []
total, both_sides = [], []
for key, v in sorted(M.items()):
    if len(v) != 2:
        continue
    side = {c: np.mean([features(t, key[1]) for t in [v[c][0], *v[c][1]] if t in EV and any(r[2] == key[1] for r in H[t])], axis=0) for c in v}
    X.append(side["red"] - side["blue"])
    total.append(v["red"][2] + v["blue"][2])
    both_sides.append(side["red"] + side["blue"])
    margin.append(v["red"][2] - v["blue"][2])
    days.append(key[0])
    events.append(key[1])
X, margin, days, events = np.array(X), np.array(margin, float), np.array(days), np.array(events)
total, both_sides = np.array(total, float), np.array(both_sides)
decided, y = margin != 0, (margin > 0).astype(int)

def logistic(cols, c):
    def run(tr, te):
        m = LogisticRegression(C=c, fit_intercept=False, max_iter=5000).fit(X[tr][:, cols], y[tr])
        return m.predict_proba(X[te][:, cols])[:, 1]
    return run

def trees(depth, rate):
    def run(tr, te):
        both = np.r_[X[tr], -X[tr]]  # red and blue swapped, so colour cannot matter
        m = HistGradientBoostingClassifier(max_depth=depth, learning_rate=rate, max_iter=150, min_samples_leaf=100,
                                           l2_regularization=1.0, early_stopping=False).fit(both, np.r_[y[tr], 1 - y[tr]])
        return (m.predict_proba(X[te])[:, 1] + 1 - m.predict_proba(-X[te])[:, 1]) / 2
    return run

def score_model(tr, te):
    """Predict the margin, then turn it into a win chance using how far off past predictions were."""
    m = Ridge(alpha=1.0, fit_intercept=False).fit(X[tr], margin[tr])
    sigma = np.std(margin[tr] - m.predict(X[tr]))
    return np.array([0.5 * (1 + math.erf(v / sigma / math.sqrt(2))) for v in m.predict(X[te])])

models = {"elo only": logistic([0], 10)}
for c in (0.1, 1, 10):
    models[f"logistic C={c}"] = logistic(list(range(X.shape[1])), c)
for depth, rate in ((2, 0.03), (3, 0.03)):
    models[f"trees depth={depth}"] = trees(depth, rate)

def walk(run, wanted):
    p = np.full(len(y), np.nan)
    for day in sorted(set(days[wanted])):
        tr, te = (days < day) & decided, (days == day) & decided & wanted
        if tr.sum() >= 1000 and te.any():
            p[te] = run(tr, te)
    return p

def report(p):
    ok = ~np.isnan(p)
    q, t = np.clip(p[ok], 1e-6, 1 - 1e-6), y[ok]
    bins = np.minimum((q * 10).astype(int), 9)
    gap = sum(abs(q[bins == b].mean() - t[bins == b].mean()) * (bins == b).mean() for b in set(bins))
    return {"matches": int(ok.sum()), "accuracy": round(float(((q > 0.5) == t).mean()), 4),
            "log_loss": round(float(-np.mean(t * np.log(q) + (1 - t) * np.log(1 - q))), 4), "calibration_gap": round(float(gap), 4)}

models["score model"] = score_model

dev = days < HOLDOUT
preds = {name: walk(run, dev) for name, run in models.items()}
results = {name: report(p) for name, p in preds.items()}
for name, r in results.items():
    print(f"{name:18} {r}")
best = min(results, key=lambda n: results[n]["log_loss"])
out = {"chosen": best, "development": results}

later = (days >= HOLDOUT) & decided
if later.sum() >= 200:
    out["untouched_test"] = {n: report(walk(models[n], later)) for n in ("elo only", best)}
    print("untouched test", out["untouched_test"])
else:
    print(f"untouched test: {later.sum()} of 200 matches needed, not run yet")

# Projected scores, walking forward the same way.
pm, pt, usual = (np.full(len(y), np.nan) for _ in range(3))
for day in sorted(set(days[dev])):
    tr, te = days < day, days == day
    if tr.sum() < 1000:
        continue
    pm[te] = Ridge(alpha=1.0, fit_intercept=False).fit(X[tr], margin[tr]).predict(X[te])
    pt[te] = Ridge(alpha=1.0).fit(both_sides[tr], total[tr]).predict(both_sides[te])
    usual[te] = total[tr].mean()
ok = ~np.isnan(pm)
red, blue = (total + margin) / 2, (total - margin) / 2
errors = np.r_[np.abs((pt + pm) / 2 - red)[ok], np.abs((pt - pm) / 2 - blue)[ok]]
out["scores"] = {
    "typical_error_per_alliance": round(float(errors.mean()), 1),
    "guessing_the_usual_score": round(float(np.r_[np.abs(usual / 2 - red)[ok], np.abs(usual / 2 - blue)[ok]].mean()), 1),
    "range_holding_8_of_10": round(float(np.percentile(errors, 80)), 1),
}
print("scores", out["scores"])

# Confidence: how often the chosen model was right at each strength of call.
p = preds[best]
out["confidence"] = {}
for label, low, high in (("low", 0.0, 0.1), ("medium", 0.1, 0.25), ("high", 0.25, 0.51)):
    pick = ~np.isnan(p) & (np.abs(p - 0.5) >= low) & (np.abs(p - 0.5) < high)
    out["confidence"][label] = {"matches": int(pick.sum()), "correct": round(float(((p[pick] > 0.5) == y[pick]).mean()), 4)}
    print(f"{label} confidence: {out['confidence'][label]}")

# Projected margin and total points, as a plain linear model that the site could read.
m = Ridge(alpha=1.0, fit_intercept=False).fit(X[dev], margin[dev])
out["margin_weights"] = m.coef_.round(4).tolist()
out["margin_typical_error"] = round(float(np.abs(m.predict(X[dev]) - margin[dev]).mean()), 1)
if best.startswith("logistic"):
    final = LogisticRegression(C=float(best.split("=")[1]), fit_intercept=False, max_iter=5000).fit(X[dev & decided], y[dev & decided])
    out["win_weights"] = final.coef_[0].round(4).tolist()
pathlib.Path("training").mkdir(exist_ok=True)
pathlib.Path("training/report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("chosen:", best, "-> training/report.json")
