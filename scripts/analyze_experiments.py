"""Будує report/REPORT.md та графіки з artifacts/experiments/runs/*"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

K = 7
EM = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
COND = ["clean", "tta", "geom_zero", "geom_noise_0.05", "geom_noise_0.10", "geom_drop50",
        "img_occlusion", "img_dark", "img_noise"]


def confusion(y, p):
    return np.bincount(y.astype(np.int64) * K + p.astype(np.int64), minlength=K * K).reshape(K, K)


def f1_cm(cm):
    tp = np.diag(cm).astype(float); d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, d, out=np.zeros_like(tp), where=d > 0)


def ms(v, pct=True):
    v = np.array(v, float) * (100 if pct else 1)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f} (n=1)"


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def mcnemar(ca, cb):
    b, c = int(((ca) & (~cb)).sum()), int(((~ca) & (cb)).sum()); n = b + c
    if n == 0: return 1.0
    m = min(b, c)
    return float(min(1.0, 2 * sum(math.comb(n, k) for k in range(m + 1)) / 2 ** n))


def boot_ci(preds, y, B=1000):
    rng = np.random.RandomState(0); n = len(y); A, Fm = [], []
    for _ in range(B):
        ix = rng.randint(0, n, n); a, f = [], []
        for p in preds:
            cm = confusion(y[ix], p[ix]); a.append(np.trace(cm) / n); f.append(f1_cm(cm).mean())
        A.append(np.mean(a)); Fm.append(np.mean(f))
    return np.percentile(A, [2.5, 97.5]) * 100, np.percentile(Fm, [2.5, 97.5]) * 100


def load_runs(out: Path):
    runs = []
    for d in sorted((out / "runs").glob("*")):
        f = d / "metrics.json"
        if not f.is_file(): continue
        m = json.loads(f.read_text(encoding="utf-8")); h = d / "history.json"
        m["history"] = json.loads(h.read_text(encoding="utf-8")) if h.is_file() else []
        p = d / "preds.npz"; m["preds"] = {k: v for k, v in np.load(p).items()} if p.is_file() else None
        runs.append(m)
    return runs


def latency():
    try:
        import time, torch
        import overnight_experiments as oe
    except Exception:
        return []
    rows = []
    for v in ("full", "static", "visual_only"):
        m = oe.FusionModel(oe.arch_of(v), pretrained=False).eval()
        x, g = torch.randn(1, 3, 224, 224), torch.rand(1, oe.GEOM_DIM); ts = []
        with torch.no_grad():
            for _ in range(10): m(x, g)
            for _ in range(100):
                t = time.perf_counter(); m(x, g); ts.append((time.perf_counter() - t) * 1000)
        rows.append([v, f"{np.mean(ts):.1f}", f"{np.percentile(ts, 95):.1f}", f"{sum(p.numel() for p in m.parameters()) / 1e6:.2f}"])
    return rows


def analyze(out: Path):
    out = Path(out); rep = out / "report"; rep.mkdir(exist_ok=True)
    runs = load_runs(out); by = {}
    for r in runs: by.setdefault(r["variant"], []).append(r)
    if not runs: print("No finished runs."); return
    order = [v for v in ["full", "full_moddrop", "static", "static_moddrop", "visual_only", "visual_only_strong",
                         "v4", "v4_strong", "geom_only", "no_ldiv", "no_gate", "no_chan_attn", "no_focal",
                         "se_self"] if v in by] + sorted(v for v in by if v.startswith("xd_only_"))
    L = ["# Звіт про експерименти\n", "Тест = val.csv (не використовувався для раннього зупину/вибору).\n"]
    L += ["## 1. Основні результати (тест, mean ± std за seed)\n"]
    L.append(md(["Варіант", "n seed", "Acc %", "Macro-F1 %", "Acc з TTA %", "Acc, геометрія=0 %"],
                [[v, len(by[v]), ms([r["test"]["clean"]["acc"] for r in by[v]]),
                  ms([r["test"]["clean"]["macro_f1"] for r in by[v]]), ms([r["test"]["tta"]["acc"] for r in by[v]]),
                  ms([r["test"]["geom_zero"]["acc"] for r in by[v]])] for v in order]))
    # per-dataset
    rows = []
    for v in order:
        for d in sorted(set(by[v][0]["preds"]["datasets"].tolist())) if by[v][0]["preds"] else []:
            a, f = [], []
            for r in by[v]:
                mk = r["preds"]["datasets"] == d; p = r["preds"]["probs_clean"][mk].argmax(1); y = r["preds"]["labels"][mk]
                a.append((p == y).mean()); f.append(f1_cm(confusion(y, p)).mean())
            rows.append([v, d, int(mk.sum()), ms(a), ms(f)])
    L += ["## 2. Результати по датасетах (на тесті)\n", md(["Варіант", "Датасет", "N", "Acc %", "Macro-F1 %"], rows)]
    # CI and significance
    rows = []
    ref = {r["seed"]: r for r in by.get("full", [])}
    for v in order:
        if not by[v][0]["preds"]: continue
        y = by[v][0]["preds"]["labels"]; pr = [r["preds"]["probs_clean"].argmax(1) for r in by[v]]
        a, f = boot_ci(pr, y); pv = []
        if v != "full":
            for r in by[v]:
                if r["seed"] in ref:
                    pv.append(mcnemar(ref[r["seed"]]["preds"]["probs_clean"].argmax(1) == y, r["preds"]["probs_clean"].argmax(1) == y))
        rows.append([v, f"[{a[0]:.2f}; {a[1]:.2f}]", f"[{f[0]:.2f}; {f[1]:.2f}]",
                     ", ".join(f"{p:.3f}" for p in pv) if pv else "—"])
    L += ["## 3. 95% bootstrap-інтервали та McNemar-тест проти `full` (p по кожному seed)\n",
          md(["Варіант", "Acc CI %", "Macro-F1 CI %", "McNemar p (vs full)"], rows)]
    # degradation
    L += ["## 4. Стійкість до деградації (Acc %, mean за seed)\n",
          md(["Варіант"] + COND, [[v] + [f"{np.mean([r['test'][c]['acc'] for r in by[v]]) * 100:.2f}" for c in COND] for v in order])]
    # per-class
    L += ["## 5. F1 по класах (%, mean за seed)\n",
          md(["Варіант"] + EM, [[v] + [f"{np.mean([r['test']['clean']['per_class_f1'][i] for r in by[v]]) * 100:.1f}" for i in range(K)] for v in order])]
    # HP
    hp = []
    for f in sorted((out / "runs").glob("hp_*/hp_result.json")):
        j = json.loads(f.read_text(encoding="utf-8")); hp.append([j["name"], json.dumps(j["trial"]) if j["trial"] else "default",
                                                                   f"{j['inner_val_macro_f1'] * 100:.2f}", f"{j['best_inner_val_loss']:.4f}", j["epochs_run"]])
    if hp: L += ["## 6. Підбір параметрів (за внутрішньою валідацією, без тесту)\n", md(["Trial", "Параметри", "Inner-val F1 %", "Loss", "Епох"], hp)]
    lat = latency()
    if lat: L += ["## 7. Латентність (CPU, batch=1)\n", md(["Варіант", "середня, мс", "p95, мс", "Параметри, млн"], lat)]
    (rep / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    # figures
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib missing; no figures"); return
    for key, title in [("val_loss", "Val loss"), ("val_acc", "Val accuracy"), ("val_macro_f1", "Val macro-F1"),
                       ("val_gate_std", "Розкид гейтів у батчі (std)")]:
        plt.figure(figsize=(7, 4))
        for v in order:
            hs = [[h[key] for h in r["history"]] for r in by[v] if r["history"]]
            if not hs: continue
            n = max(len(h) for h in hs); A = np.full((len(hs), n), np.nan)
            for i, h in enumerate(hs): A[i, :len(h)] = h
            if np.all(np.isnan(A)): continue
            mu = np.nanmean(A, 0); sd = np.nanstd(A, 0); x = np.arange(1, n + 1)
            plt.plot(x, mu, label=v); plt.fill_between(x, mu - sd, mu + sd, alpha=0.15)
        plt.xlabel("епоха"); plt.title(title); plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(rep / f"curve_{key}.png", dpi=150); plt.close()
    for v in [v for v in ("full", "visual_only") if v in by and by[v][0]["preds"]]:
        cm = sum(np.array(r["test"]["clean"]["cm"]) for r in by[v]); cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        plt.figure(figsize=(5.5, 5)); plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K): plt.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7)
        plt.xticks(range(K), EM, rotation=45); plt.yticks(range(K), EM); plt.xlabel("прогноз"); plt.ylabel("істина")
        plt.title(f"Confusion matrix ({v}, нормована по рядках)"); plt.tight_layout()
        plt.savefig(rep / f"confusion_{v}.png", dpi=150); plt.close()
    main_v = [v for v in ("full", "static", "visual_only") if v in by]
    plt.figure(figsize=(10, 4)); w = 0.8 / max(len(main_v), 1)
    for i, v in enumerate(main_v):
        plt.bar(np.arange(len(COND)) + i * w, [np.mean([r["test"][c]["acc"] for r in by[v]]) * 100 for c in COND], w, label=v)
    plt.xticks(np.arange(len(COND)) + w, COND, rotation=40, ha="right"); plt.ylabel("Acc %"); plt.legend(); plt.tight_layout()
    plt.savefig(rep / "degradation.png", dpi=150); plt.close()
    print("Report written to", rep / "REPORT.md")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/experiments"))