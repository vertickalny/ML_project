"""Figures for the Week 4 slides: feature-engineering insight (slide 5) and pipeline structure (slide E1)."""
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from airline_pipeline import *
TEAL, ORANGE, INK, GRID = "#137C7A", "#F2A541", "#1E2B2B", "#C9D6D4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
Xtr, Xte, ytr, yte = split()                       # training rows only, as in Week 2
wifi = ytr.groupby(Xtr["Inflight wifi service"]).agg(["mean", "size"])
zc = (Xtr[RATING_COLS] == 0).sum(axis=1).clip(upper=3)
zr = ytr.groupby(zc).agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.9), dpi=250, gridspec_kw={"width_ratios": [6, 4]})
c = [ORANGE if v == 0 else TEAL for v in wifi.index]
b = ax[0].bar([str(v) for v in wifi.index], wifi["mean"] * 100, color=c, width=0.7)
for r, (m, n) in zip(b, wifi.values): ax[0].text(r.get_x() + r.get_width() / 2, m * 100 + 2, f"{m*100:.0f}%", ha="center", fontsize=7.5, color=INK)
ax[0].set_title("Before: wifi rating as a 0–5 scale", fontsize=9, color=INK, loc="left")
ax[0].set_xlabel("Inflight wifi rating (0 = not used)"); ax[0].set_ylabel("% satisfied (training set)"); ax[0].set_ylim(0, 112)
lab = ["0", "1", "2", "3+"]
b2 = ax[1].bar(lab, zr["mean"] * 100, color=[TEAL, ORANGE, ORANGE, ORANGE], width=0.7)
for r, (m, n) in zip(b2, zr.values): ax[1].text(r.get_x() + r.get_width() / 2, m * 100 + 2, f"{m*100:.0f}%", ha="center", fontsize=7.5, color=INK)
ax[1].set_title("After: Zero_Rating_Count", fontsize=9, color=INK, loc="left")
ax[1].set_xlabel("number of 0 ratings"); ax[1].set_ylim(0, 112); ax[1].set_yticklabels([])
for a in ax: a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
plt.tight_layout(); plt.savefig("slidefigs/fe_insight.png", facecolor="white"); plt.close()
print(wifi.round(3).to_dict(), zr.round(3).to_dict())

# Pipeline structure printed from the fitted model (no hand-written values)
from PIL import Image, ImageDraw, ImageFont
pipe = joblib.load("model_xgb.joblib"); fe = pipe.named_steps["fe"]; ct = pipe.named_steps["prep"]; clf = pipe.named_steps["clf"]
def steps(t): return " → ".join(f"{type(s).__name__}" + (f"({s.strategy!r})" if hasattr(s, "strategy") else "") for _, s in t.steps) if hasattr(t, "steps") else type(t).__name__
lines = [">>> pipe = joblib.load('model_xgb.joblib')   # the fitted Pipeline used by the app",
         f"fe     : FeatureEngineer(conditional_impute={fe.conditional_impute}, delay_mode={fe.delay_mode!r}, na_count={fe.na_count}, log_skewed={fe.log_skewed})"]
for name, t, cols in ct.transformers_:
    if name == "remainder": continue
    cl = cols if len(cols) <= 3 else [cols[0], "...", f"{len(cols)} columns"]
    lines.append(f"prep.{name:<5}: {steps(t)}  on {cl}")
sel = pipe.named_steps["select"]
lines.append(f"select : SelectKBest(f_classif, k={sel.k!r})   |   clf: XGBEarlyStop(max_depth={clf.max_depth}, learning_rate={clf.learning_rate:.3f}, early_stopping_rounds={clf.early_stopping_rounds})  -> best round {clf.best_iteration_}")
lines.append(f">>> pipe[:-1].transform(X_train).shape   ->   {pipe[:-1].transform(Xtr).shape}      # 24 raw columns in, 22 features out")
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 23)
W, LH, PAD = 2250, 40, 22
img = Image.new("RGB", (W, PAD * 2 + LH * len(lines)), "#F4F7F6"); d = ImageDraw.Draw(img)
for i, l in enumerate(lines):
    d.text((PAD, PAD + i * LH), l, font=font, fill="#137C7A" if l.startswith(">>>") else "#1E2B2B")
img.save("slidefigs/pipeline_structure.png"); print("\n".join(lines)); print(img.size, max(d.textlength(l, font=font) for l in lines))
