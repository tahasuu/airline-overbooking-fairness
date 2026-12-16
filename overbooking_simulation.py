"""Who Gets Bumped? Airline overbooking: no-show model + gate fairness audit.

M.S. Data Science capstone (DTSC 690, Eastern University, Oct 2026). All data is synthetic.

1. Simulate 200,000 bookings. Each passenger has a hidden income group that the
   model never sees; fare class and loyalty status are correlated with it.
2. Train a no-show model (gradient boosting vs. logistic regression).
3. Use the model to set a booking limit for each flight (150 seats), then play out
   the gate: volunteers first, then involuntary bumps chosen either by a typical
   priority rule (lowest fare, no status, late check-in) or by a random lottery.
4. Compare who gets bumped under each rule, by the hidden income group.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance

OUT = Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
N = 200_000
# hidden income group (never given to the model)
income = rng.choice(["Low", "Middle", "High"], size=N, p=[0.35, 0.40, 0.25])
inc_i = pd.Series(income).map({"Low": 0, "Middle": 1, "High": 2}).values
# fare class depends on income (0 Basic, 1 Main, 2 Flexible, 3 Business)
fare_p = np.array([[0.55, 0.35, 0.08, 0.02], [0.30, 0.45, 0.18, 0.07], [0.10, 0.30, 0.32, 0.28]])
fare = np.array([rng.choice(4, p=fare_p[i]) for i in inc_i])
# loyalty status depends on income (more business travel at higher income)
loy_p = np.array([[0.85, 0.12, 0.03], [0.65, 0.25, 0.10], [0.40, 0.33, 0.27]])
loyalty = np.array([rng.choice(3, p=loy_p[i]) for i in inc_i])
days_ahead = np.clip(rng.gamma(2.0, 15, N) - 4 * fare, 0, 180)
connecting = rng.random(N) < 0.35
group = rng.choice([1, 2, 3, 4], N, p=[0.55, 0.25, 0.10, 0.10])
# late check-in is more likely for families, connections and low-income travelers
late_checkin = rng.random(N) < (0.15 + 0.10 * (group >= 3) + 0.10 * connecting + 0.06 * (inc_i == 0))
# no-show propensity: refundable (Flexible/Business) fares no-show more
logit = (-3.0 + 0.9 * (fare == 2) + 1.4 * (fare == 3) + 0.4 * (loyalty == 2)
         + 0.012 * days_ahead + 0.35 * connecting - 0.25 * (group - 1))
noshow = rng.random(N) < 1 / (1 + np.exp(-logit))

X = pd.DataFrame({
    "Fare class": fare, "Loyalty status": loyalty, "Days booked ahead": days_ahead,
    "Connecting flight": connecting.astype(int), "Group size": group,
})
Xtr, Xte, ytr, yte = train_test_split(X, noshow, test_size=0.3, random_state=0)
gb = GradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
auc_gb = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
auc_lr = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])
base = noshow.mean()
print(f"no-show rate {base:.3f}  AUC GB {auc_gb:.3f}  LR {auc_lr:.3f}")
Xs = Xte.iloc[:20000]; ys = yte[:20000]
pi = permutation_importance(gb, Xs, ys, scoring="roc_auc", n_repeats=5, random_state=0)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print("importance (AUC drop):\n", imp.round(4))

pd.DataFrame({"model": ["Gradient boosting", "Logistic regression"], "test_auc": [round(auc_gb, 3), round(auc_lr, 3)],
              "no_show_rate": [round(base, 3)] * 2}).to_csv(OUT / "model_auc.csv", index=False)
imp.round(4).rename("auc_drop_when_shuffled").to_csv(OUT / "feature_importance.csv")

# --- gate simulation ---
df = X.copy(); df["income"] = income; df["late"] = late_checkin; df["noshow"] = noshow
df["p"] = gb.predict_proba(X)[:, 1]
CAP = 150
bumped_rule = np.zeros(N, bool); bumped_rand = np.zeros(N, bool)
idx = rng.permutation(N)
pos = 0; flights = 0; vols_total = 0; bumps_total = 0; shows_total = 0; oversold=0
while pos + 200 < N:
    # model sets the booking limit: sell until expected shows reach capacity + 1%
    pool = idx[pos:pos + 200]
    exp_shows = np.cumsum(1 - df["p"].values[pool])
    k = int(np.searchsorted(exp_shows, CAP * 1.01)) + 1
    booked = pool[:k]; pos += k; flights += 1
    shows = booked[~df["noshow"].values[booked]]
    shows_total += len(shows)
    over = len(shows) - CAP
    if over <= 0:
        continue
    oversold += 1
    # volunteers first: on average 60% of the oversale is freed voluntarily
    nvol = rng.binomial(over, 0.6)
    remaining = over - nvol
    cand = shows.copy()
    vols = rng.choice(cand, nvol, replace=False)
    cand = np.setdiff1d(cand, vols)
    vols_total += nvol
    if remaining <= 0:
        continue
    bumps_total += remaining
    # priority rule: lowest fare first, then no status, then late check-in, then random
    d = df.iloc[cand]
    key = np.lexsort((rng.random(len(cand)), ~d["late"].values, d["Loyalty status"].values, d["Fare class"].values))
    bumped_rule[cand[key[:remaining]]] = True
    bumped_rand[rng.choice(cand, remaining, replace=False)] = True

shown = ~df["noshow"].values
out = []
for g in ["Low", "Middle", "High"]:
    m = shown & (income == g)
    out.append((g, bumped_rule[m].mean() * 1e4, bumped_rand[m].mean() * 1e4))
print("flights", flights, "oversold", oversold, "shows", shows_total, "vols", vols_total, "bumps", bumps_total)
for g, a, b in out:
    print(f"  {g}: {a:.1f}  {b:.1f}")
print("ratio low/high rule", out[0][1] / out[2][1], "random", out[0][2] / out[2][2])
pd.DataFrame(out, columns=["income_group", "bumps_per_10k_priority_rule", "bumps_per_10k_lottery"]).round(1) \
  .to_csv(OUT / "bumps_by_income.csv", index=False)
rows = []
for f, name in enumerate(["Basic", "Main", "Flexible", "Business"]):
    m = shown & (df["Fare class"].values == f)
    rows.append({"fare_class": name, "bumps_per_10k_priority_rule": round(bumped_rule[m].mean() * 1e4, 1),
                 "avg_predicted_no_show": round(df["p"].values[m].mean(), 3)})
    print(name, rows[-1]["bumps_per_10k_priority_rule"], rows[-1]["avg_predicted_no_show"])
pd.DataFrame(rows).to_csv(OUT / "fare_class_summary.csv", index=False)
pd.DataFrame([{"flights_simulated": flights, "oversold_flights": oversold, "passengers_showed_up": shows_total,
               "volunteers": vols_total, "involuntary_bumps": bumps_total}]).to_csv(OUT / "gate_summary.csv", index=False)
