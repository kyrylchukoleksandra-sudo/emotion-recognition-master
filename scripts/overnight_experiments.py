"""Нічний пайплайн v2. Тест = val.csv; внутрішня валідація = 10% train.csv.
python scripts/overnight_experiments.py --quick                 # смоук-тест (пише в experiments_quick)
python scripts/overnight_experiments.py --budget-hours 10       # нічна черга NIGHT_PLAN
python scripts/overnight_experiments.py --jobs v4:41 no_ldiv:41 # власний список
python scripts/overnight_experiments.py --export v4_s41        # ONNX + INT8 + заміри
python scripts/overnight_experiments.py --analyze-only          # лише звіт
"""
from __future__ import annotations
import argparse, dataclasses, json, logging, math, platform, random, sys, time, traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import torchvision.models as tv_models, torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from backend.app.ml.features.geometric import (GEOMETRIC_VECTOR_DIM, GEOMETRIC_METRIC_NAMES,
                                               CANONICAL_BLENDSHAPE_KEYS)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("Overnight")
GEOM_DIM, NUM_CLASSES = GEOMETRIC_VECTOR_DIM, 7
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CONDITIONS = ["clean", "tta", "geom_zero", "geom_noise_0.05", "geom_noise_0.10",
              "geom_drop50", "img_occlusion", "img_dark", "img_noise"]
NIGHT_PLAN = ["visual_only:43", "geom_only:41", "no_ldiv:41", "v4:41", "v4:42", "v4:43",
              "xd_only_RAF_DB:41", "xd_only_AffectNet:41",
              "visual_only_strong:41", "v4_strong:41", "v4_strong:42", "v4_strong:43",
              "visual_only_strong:42", "visual_only_strong:43",
              "no_chan_attn:41", "se_self:41", "no_gate:41", "no_focal:41"]


def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _mirror(n: str) -> str:
    if n.startswith("left_"): return "right_" + n[5:]
    if n.startswith("right_"): return "left_" + n[6:]
    if "Left" in n: return n.replace("Left", "Right")
    if "Right" in n: return n.replace("Right", "Left")
    return n


def _flip_perm() -> np.ndarray:
    names = list(GEOMETRIC_METRIC_NAMES) + [f"facs_{k}" for k in CANONICAL_BLENDSHAPE_KEYS]
    idx = {n: i for i, n in enumerate(names)}
    p = np.arange(GEOM_DIM)
    for i, n in enumerate(names):
        if _mirror(n) in idx: p[i] = idx[_mirror(n)]
    return p


FLIP = _flip_perm()


def confusion(y, p, k: int = NUM_CLASSES):
    return np.bincount(y.astype(np.int64) * k + p.astype(np.int64), minlength=k * k).reshape(k, k)


def f1_cm(cm):
    tp = np.diag(cm).astype(np.float64); d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, d, out=np.zeros_like(tp), where=d > 0)


def metrics_probs(pr, y) -> Dict[str, Any]:
    p = pr.argmax(1); cm = confusion(y, p); f = f1_cm(cm)
    return {"acc": float((p == y).mean()), "macro_f1": float(f.mean()),
            "per_class_f1": f.tolist(), "cm": cm.tolist()}


@dataclass
class Sample:
    crop: Path; geom: np.ndarray; label: int; dataset: str


def load_samples(manifest: Path, proc: Path) -> List[Sample]:
    df = pd.read_csv(manifest); out = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc=f"Index {manifest.name}"):
        rel = Path(r["path"]); cp = proc / "crops" / rel; fp = (proc / "features" / rel).with_suffix(".json")
        if cp.is_file() and fp.is_file():
            g = np.array(json.load(open(fp, encoding="utf-8")).get("geometric_vector", []), dtype=np.float32)
            if g.shape == (GEOM_DIM,):
                out.append(Sample(cp, g, int(r["label"]), str(r["dataset"]) if "dataset" in df.columns else "unknown"))
    log.info("%s: %d/%d valid", manifest.name, len(out), len(df))
    return out


def strat_split(samples: List[Sample], frac: float, seed: int):
    rng = np.random.RandomState(seed); groups: Dict[Tuple[str, int], List[int]] = {}
    for i, s in enumerate(samples): groups.setdefault((s.dataset, s.label), []).append(i)
    val = set()
    for ix in groups.values():
        ix = np.array(ix); rng.shuffle(ix)
        if len(ix) > 1: val.update(ix[:max(1, int(math.ceil(len(ix) * frac)))].tolist())
    return [s for i, s in enumerate(samples) if i not in val], [s for i, s in enumerate(samples) if i in val]


class MMDataset(Dataset):
    def __init__(self, samples: List[Sample], augment: bool, geom_drop: float = 0.0, strong: bool = False):
        self.s, self.aug, self.geom_drop, self.strong = samples, augment, geom_drop, strong
        self.cj = T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15)
        self.rot, self.er, self.norm = T.RandomRotation(8), T.RandomErasing(p=0.3, scale=(0.02, 0.1)), T.Normalize(MEAN, STD)
        self.strong_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
                                    T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2), T.RandomGrayscale(0.05)])

    def __len__(self): return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]; g = s.geom.copy(); img = Image.open(s.crop).convert("RGB")
        if self.aug:
            if self.strong: img = self.strong_tf(img)
            img = self.rot(self.cj(img))
            if random.random() < 0.5:
                img = T.functional.hflip(img); g = g[FLIP]
            if random.random() < 0.3:
                g = np.clip(g + np.random.normal(0, 0.015, g.shape).astype(np.float32), 0, 1)
            if random.random() < 0.2:
                g = g * np.random.binomial(1, 0.9, g.shape).astype(np.float32)
            if self.geom_drop > 0 and random.random() < self.geom_drop:
                g = np.zeros_like(g)
        t = self.norm(torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
        if self.aug: t = self.er(t)
        return t, torch.from_numpy(np.ascontiguousarray(g)), s.label


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma, ls):
        super().__init__(); self.alpha, self.gamma, self.ls = alpha, gamma, ls

    def forward(self, logits, y):
        k = logits.size(1); lp = F.log_softmax(logits, -1); p = lp.exp()
        with torch.no_grad():
            t = torch.full_like(logits, self.ls / (k - 1)); t.scatter_(1, y.unsqueeze(1), 1 - self.ls)
        loss = -torch.pow(1 - p, self.gamma) * t * lp
        if self.alpha is not None: loss = loss * self.alpha.to(logits.device).unsqueeze(0)
        return loss.sum(-1).mean()


VARIANTS = {"full": ("geom", "gate"), "no_chan_attn": ("none", "gate"), "no_gate": ("geom", "sum"),
            "static": ("none", "concat"), "visual_only": ("none", "visual"),
            "geom_only": ("none", "geom"), "se_self": ("self", "gate"), "v4": ("geom", "gate")}
VARIANT_HP = {
    "no_ldiv": {"gate_diversity_weight": 0.0}, "no_focal": {"focal_gamma": 0.0},
    "full_moddrop": {"modality_dropout": 0.3}, "static_moddrop": {"modality_dropout": 0.3},
    "v4": {"modality_dropout": 0.3, "aux_weight": 1.0},
    "v4_strong": {"modality_dropout": 0.3, "aux_weight": 1.0, "strong_aug": True},
    "visual_only_strong": {"strong_aug": True}}
ARCH_ALIAS = {"no_ldiv": "full", "no_focal": "full", "full_moddrop": "full", "static_moddrop": "static",
              "v4_strong": "v4", "visual_only_strong": "visual_only"}


def arch_of(v: str) -> str:
    return "full" if v.startswith("xd_only_") else ARCH_ALIAS.get(v, v)


class FusionModel(nn.Module):
    def __init__(self, arch: str, geom_dim=GEOM_DIM, fd=384, nc=NUM_CLASSES, pretrained=True):
        super().__init__()
        self.am, self.fm = VARIANTS[arch]; self.v4 = arch == "v4"
        w = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.backbone = tv_models.mobilenet_v3_large(weights=w).features
        c = 960
        self.geom_proj = nn.Sequential(nn.Linear(geom_dim, fd), nn.ReLU())
        self.visual_proj = nn.Linear(c, fd)
        if self.am == "geom": self.attn = nn.Sequential(nn.Linear(fd, c), nn.Sigmoid())
        elif self.am == "self": self.attn = nn.Sequential(nn.Linear(c, fd), nn.ReLU(), nn.Linear(fd, c), nn.Sigmoid())
        if self.fm == "gate":
            self.dual_gate = nn.Sequential(nn.Linear(2 * fd, 2 * fd), nn.BatchNorm1d(2 * fd), nn.ReLU(),
                                           nn.Dropout(0.2), nn.Linear(2 * fd, 2 * fd), nn.Sigmoid())
        d = 2 * fd if self.fm == "concat" else fd
        self.classifier = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, 256), nn.BatchNorm1d(256),
                                        nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, nc))
        self.last_gates: Optional[torch.Tensor] = None
        self.last_aux: Optional[torch.Tensor] = None
        self.last_pooled: Optional[torch.Tensor] = None
        if self.v4:
            self.aux_proj = nn.Linear(c, fd)
            self.aux_classifier = nn.Sequential(nn.BatchNorm1d(fd), nn.Linear(fd, 256), nn.BatchNorm1d(256),
                                                nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, nc))

    def set_backbone_trainable(self, f: bool):
        for p in self.backbone.parameters(): p.requires_grad = f

    def forward(self, img, geom):
        self.last_gates = None; self.last_aux = None
        g = self.geom_proj(geom)
        if self.fm == "geom": return self.classifier(g)
        fm = self.backbone(img); pooled = fm.mean((2, 3)); self.last_pooled = pooled; m = None
        if self.v4:
            m = (geom.abs().sum(1, keepdim=True) > 0).float()
            g = g * m
            fm = fm * (m * self.attn(g) + (1 - m))[:, :, None, None]
        elif self.am == "geom": fm = fm * self.attn(g)[:, :, None, None]
        elif self.am == "self": fm = fm * self.attn(pooled)[:, :, None, None]
        v = self.visual_proj(fm.mean((2, 3)))
        if self.fm == "gate":
            gates = self.dual_gate(torch.cat([v, g], 1)); zv, zg = torch.chunk(gates, 2, 1)
            if m is not None: zg = zg * m
            fused = zv * v + zg * g; self.last_gates = gates
        elif self.fm == "sum": fused = v + g
        elif self.fm == "concat": fused = torch.cat([v, g], 1)
        else: fused = v
        logits = self.classifier(fused)
        if self.v4:
            aux = self.aux_classifier(self.aux_proj(pooled)); self.last_aux = aux
            logits = torch.where(m > 0, logits, aux)
        return logits

    def div_loss(self, tau: float):
        if self.last_gates is None or self.last_gates.size(0) <= 1:
            return torch.zeros((), device=self.visual_proj.weight.device)
        return torch.clamp(tau - self.last_gates.std(0).mean(), min=0.0)


class ExportWrap(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m

    def forward(self, img, geom):
        logits = self.m(img, geom)
        return logits, self.m.last_pooled


@dataclass
class HP:
    freeze_epochs: int = 5; finetune_epochs: int = 25; batch_size: int = 32
    lr_stage1: float = 1e-3; lr_backbone: float = 1e-4; lr_head: float = 5e-4
    patience: int = 8; label_smoothing: float = 0.1; focal_gamma: float = 2.0
    mixup_alpha: float = 0.2; mixup_decay_fraction: float = 0.75
    gate_diversity_weight: float = 0.05; tau: float = 0.15; fusion_dim: int = 384
    modality_dropout: float = 0.0; aux_weight: float = 0.0; strong_aug: bool = False


def mixup(x, g, y, a):
    if a <= 0: return x, g, y, y, 1.0
    lam = float(np.random.beta(a, a)); p = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[p], lam * g + (1 - lam) * g[p], y, y[p], lam


def run_epoch(model, loader, crit, dev, opt, mix_a, gate_w, tau, desc, aux_w=0.0):
    train = opt is not None; model.train(train)
    tl, n, cor, P, Y, gm, gs = 0.0, 0, 0, [], [], [], []
    with (torch.enable_grad() if train else torch.no_grad()):
        for x, g, y in tqdm(loader, desc=desc, leave=False):
            x, g, y = x.to(dev), g.to(dev), y.to(dev)
            if train:
                opt.zero_grad(set_to_none=True)
                x, g, ya, yb, lam = mixup(x, g, y, mix_a); lg = model(x, g)
                loss = lam * crit(lg, ya) + (1 - lam) * crit(lg, yb)
                if gate_w > 0: loss = loss + gate_w * model.div_loss(tau)
                if aux_w > 0 and model.last_aux is not None:
                    loss = loss + aux_w * (lam * crit(model.last_aux, ya) + (1 - lam) * crit(model.last_aux, yb))
                loss.backward(); opt.step(); ev = ya
            else:
                lg = model(x, g); loss = crit(lg, y); ev = y
            pr = lg.argmax(1); tl += loss.item() * len(y); cor += (pr == ev).sum().item(); n += len(y)
            if not train: P.append(pr.cpu().numpy()); Y.append(ev.cpu().numpy())
            if model.last_gates is not None:
                gt = model.last_gates.detach(); gm.append(gt.mean().item())
                gs.append(gt.std(0).mean().item() if gt.size(0) > 1 else 0.0)
    f1 = float(f1_cm(confusion(np.concatenate(Y), np.concatenate(P))).mean()) if P else float("nan")
    return {"loss": tl / max(n, 1), "acc": cor / max(n, 1), "macro_f1": f1,
            "gate_mean": float(np.mean(gm)) if gm else float("nan"),
            "gate_std": float(np.mean(gs)) if gs else float("nan")}


@torch.no_grad()
def predict_all(model, samples, dev, bs, nw) -> Dict[str, np.ndarray]:
    loader = DataLoader(MMDataset(samples, False), batch_size=bs, shuffle=False, num_workers=nw)
    model.eval(); mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    perm = torch.as_tensor(FLIP, device=dev); out: Dict[str, list] = {c: [] for c in CONDITIONS}
    P = lambda i, g: F.softmax(model(i, g), 1).cpu()
    for bi, (x, g, _) in enumerate(tqdm(loader, desc="Test eval", leave=False)):
        x, g = x.to(dev), g.to(dev); gen = torch.Generator().manual_seed(1000 + bi)
        c = P(x, g); out["clean"].append(c)
        out["tta"].append((c + P(torch.flip(x, dims=[3]), g[:, perm])) / 2)
        out["geom_zero"].append(P(x, torch.zeros_like(g)))
        for s in (0.05, 0.10):
            out[f"geom_noise_{s:.2f}"].append(P(x, (g + torch.randn(g.shape, generator=gen).to(dev) * s).clamp(0, 1)))
        out["geom_drop50"].append(P(x, g * (torch.rand(g.shape, generator=gen) > 0.5).float().to(dev)))
        o = x.clone()
        for k in range(o.size(0)):
            ys, xs = [int(torch.randint(0, 125, (1,), generator=gen).item()) for _ in range(2)]
            o[k, :, ys:ys + 100, xs:xs + 100] = 0.0
        out["img_occlusion"].append(P(o, g))
        px = x * std + mean
        out["img_dark"].append(P((px * 0.4 - mean) / std, g))
        nz = (px + torch.randn(px.shape, generator=gen).to(dev) * 0.1).clamp(0, 1)
        out["img_noise"].append(P((nz - mean) / std, g))
    return {c: torch.cat(v).numpy() for c, v in out.items()}


@dataclass
class Job:
    name: str; variant: str; hp: Dict[str, Any] = field(default_factory=dict)
    seed: int = 41; kind: str = "main"; flt: Optional[str] = None


def safe(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s)


class Runner:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()
        self.budget, self.reserve = a.budget_hours * 3600.0, a.analysis_reserve_min * 60.0
        self.out: Path = a.out_dir; (self.out / "runs").mkdir(parents=True, exist_ok=True)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        tr = load_samples(a.train_manifest, a.processed_dir); self.test = load_samples(a.test_manifest, a.processed_dir)
        if a.quick:
            r = random.Random(0); r.shuffle(tr); r.shuffle(self.test); tr, self.test = tr[:400], self.test[:200]
        self.train, self.ival = strat_split(tr, a.inner_val_frac, 12345)
        self.datasets = sorted({s.dataset for s in self.train}); self.spse: Optional[float] = None
        log.info("device=%s train=%d inner_val=%d TEST=%d datasets=%s", self.dev, len(self.train),
                 len(self.ival), len(self.test), self.datasets)
        (self.out / "env.json").write_text(json.dumps({"torch": torch.__version__, "python": platform.python_version(),
            "device": str(self.dev), "n_train": len(self.train), "n_inner_val": len(self.ival),
            "n_test": len(self.test), "datasets": self.datasets}, indent=2), encoding="utf-8")

    def hp(self, j: Job) -> HP:
        base = {"batch_size": self.a.batch_size}
        if self.a.quick: base.update(freeze_epochs=1, finetune_epochs=1)
        return dataclasses.replace(HP(), **{**base, **VARIANT_HP.get(j.variant, {}), **j.hp})

    def subset(self, j: Job):
        if j.flt is None: return self.train, self.ival
        return [s for s in self.train if s.dataset == j.flt], [s for s in self.ival if s.dataset == j.flt]

    def done(self, j: Job) -> bool:
        return (self.out / "runs" / j.name / "metrics.json").is_file()

    def fits(self, j: Job) -> bool:
        rem = self.budget - self.reserve - (time.time() - self.t0)
        if rem <= 0: return False
        if self.spse is None: return True
        h = self.hp(j); tr, _ = self.subset(j)
        return self.spse * len(tr) * (h.freeze_epochs + h.finetune_epochs) * 0.7 + 120 < rem

    def phase(self, title: str, jobs: List[Job]):
        log.info("===== PHASE %s (%d jobs) | elapsed %.1f h =====", title, len(jobs), (time.time() - self.t0) / 3600)
        for j in jobs:
            if self.done(j): log.info("skip (done) %s", j.name); continue
            if not self.fits(j): log.warning("skip (no time) %s", j.name); continue
            t = time.time()
            try:
                self.train_job(j); log.info("DONE %s in %.1f min", j.name, (time.time() - t) / 60)
            except Exception:
                d = self.out / "runs" / j.name; d.mkdir(parents=True, exist_ok=True)
                (d / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                log.error("FAILED %s\n%s", j.name, traceback.format_exc())
                if torch.cuda.is_available(): torch.cuda.empty_cache()

    def train_job(self, j: Job):
        h = self.hp(j); set_seed(j.seed); tr, va = self.subset(j)
        d = self.out / "runs" / j.name; d.mkdir(parents=True, exist_ok=True)
        pm, nw = self.dev.type == "cuda", self.a.num_workers
        tl = DataLoader(MMDataset(tr, True, h.modality_dropout, h.strong_aug), batch_size=h.batch_size,
                        shuffle=True, num_workers=nw, drop_last=True, pin_memory=pm)
        vl = DataLoader(MMDataset(va, False), batch_size=h.batch_size, shuffle=False, num_workers=nw, pin_memory=pm)
        model = FusionModel(arch_of(j.variant), GEOM_DIM, h.fusion_dim).to(self.dev)
        cw = torch.tensor(len(tr) / (NUM_CLASSES * np.clip(np.bincount([s.label for s in tr], minlength=NUM_CLASSES), 1, None)),
                          dtype=torch.float32).to(self.dev)
        crit = FocalLoss(cw, h.focal_gamma, h.label_smoothing)
        total = h.freeze_epochs + h.finetune_epochs; ds = int(total * h.mixup_decay_fraction)
        mix_at = lambda e: h.mixup_alpha if e < ds else max(h.mixup_alpha * (1 - (e - ds) / max(total - ds, 1)), 0.0)
        st = {"ep": 0, "best": float("inf"), "pat": 0, "state": None, "stop": False, "best_ep": 0}; hist = []
        head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]

        def stage(name, n_ep, opt):
            sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1))
            for _ in range(n_ep):
                t = time.time()
                a = run_epoch(model, tl, crit, self.dev, opt, mix_at(st["ep"]), h.gate_diversity_weight, h.tau,
                              f"{j.name} {name} tr", h.aux_weight)
                sch.step(); b = run_epoch(model, vl, crit, self.dev, None, 0.0, 0.0, h.tau, f"{j.name} {name} va")
                st["ep"] += 1
                hist.append({"epoch": st["ep"], "stage": name, "train_loss": a["loss"], "train_acc": a["acc"],
                             "val_loss": b["loss"], "val_acc": b["acc"], "val_macro_f1": b["macro_f1"],
                             "val_gate_mean": b["gate_mean"], "val_gate_std": b["gate_std"],
                             "train_gate_std": a["gate_std"], "seconds": time.time() - t})
                log.info("[%s %s] ep %d/%d tr_acc %.3f val_loss %.4f val_acc %.3f val_f1 %.3f",
                         j.name, name, st["ep"], total, a["acc"], b["loss"], b["acc"], b["macro_f1"])
                if b["loss"] < st["best"]:
                    st.update(best=b["loss"], pat=0, best_ep=st["ep"], state={k: v.cpu().clone() for k, v in model.state_dict().items()})
                else:
                    st["pat"] += 1
                    if st["pat"] >= h.patience: st["stop"] = True; return

        model.set_backbone_trainable(False)
        stage("S1", h.freeze_epochs, optim.AdamW(head, lr=h.lr_stage1, weight_decay=1e-2))
        if not st["stop"]:
            model.set_backbone_trainable(True)
            stage("S2", h.finetune_epochs, optim.AdamW([{"params": model.backbone.parameters(), "lr": h.lr_backbone},
                                                         {"params": head, "lr": h.lr_head}], weight_decay=1e-2))
        if st["state"] is None: raise RuntimeError("no epochs were run")
        model.load_state_dict(st["state"])
        secs = sum(x["seconds"] for x in hist); sp = secs / (len(hist) * max(len(tr), 1))
        self.spse = sp if self.spse is None else 0.5 * self.spse + 0.5 * sp
        (d / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
        info = {"name": j.name, "variant": j.variant, "seed": j.seed, "kind": j.kind, "hp": dataclasses.asdict(h),
                "n_train": len(tr), "n_inner_val": len(va), "epochs_run": len(hist), "best_epoch": st["best_ep"],
                "best_inner_val_loss": st["best"], "inner_val_macro_f1": hist[st["best_ep"] - 1]["val_macro_f1"],
                "train_seconds": secs}
        pr = predict_all(model, self.test, self.dev, h.batch_size, nw)
        y = np.array([s.label for s in self.test]); dsn = np.array([s.dataset for s in self.test])
        np.savez_compressed(d / "preds.npz", labels=y, datasets=dsn, **{f"probs_{c}": v for c, v in pr.items()})
        info["test"] = {c: metrics_probs(v, y) for c, v in pr.items()}
        torch.save(st["state"], d / "best.pt")
        (d / "metrics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        log.info("TEST %s: acc %.4f macroF1 %.4f | TTA %.4f | geom_zero %.4f | occlusion %.4f", j.name,
                 info["test"]["clean"]["acc"], info["test"]["clean"]["macro_f1"], info["test"]["tta"]["acc"],
                 info["test"]["geom_zero"]["acc"], info["test"]["img_occlusion"]["acc"])

    def export_run(self, name: str):
        import onnxruntime as ort
        from onnxruntime.quantization import quantize_dynamic, QuantType
        d = self.out / "runs" / name; info = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        fd = int(info["hp"]["fusion_dim"]); arch = arch_of(info["variant"])
        if arch == "geom_only": raise ValueError("geom_only не експортується")
        model = FusionModel(arch, GEOM_DIM, fd, pretrained=False)
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu")); model.eval()
        mdir = Path("artifacts/models"); mdir.mkdir(parents=True, exist_ok=True)
        fp32, int8 = mdir / f"classifier_{name}.onnx", mdir / f"classifier_{name}_int8.onnx"
        torch.onnx.export(ExportWrap(model).eval(), (torch.randn(1, 3, 224, 224), torch.rand(1, GEOM_DIM)), str(fp32),
                          export_params=True, opset_version=14, do_constant_folding=True,
                          input_names=["input_image", "input_geom_vector"], output_names=["logits", "visual_embedding"],
                          dynamic_axes={k: {0: "batch_size"} for k in ("input_image", "input_geom_vector", "logits", "visual_embedding")},
                          dynamo=False)
        quantize_dynamic(model_input=str(fp32), model_output=str(int8), weight_type=QuantType.QUInt8)
        ds = MMDataset(self.test, False); n = len(ds); res: Dict[str, Any] = {}
        for tag, path in (("fp32", fp32), ("int8", int8)):
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            ok, okz, ts = 0, 0, []
            for i in tqdm(range(n), desc=f"ONNX {tag}"):
                x, g, y = ds[i]; xi, gi = x.numpy()[None], g.numpy()[None]
                t = time.perf_counter(); lg = sess.run(["logits"], {"input_image": xi, "input_geom_vector": gi})[0]
                ts.append((time.perf_counter() - t) * 1000); ok += int(lg.argmax(1)[0] == y)
                lz = sess.run(["logits"], {"input_image": xi, "input_geom_vector": np.zeros_like(gi)})[0]
                okz += int(lz.argmax(1)[0] == y)
            res[tag] = {"acc": ok / n, "acc_geom_zero": okz / n, "latency_ms_mean": float(np.mean(ts)),
                        "latency_ms_p95": float(np.percentile(ts, 95)), "size_mb": path.stat().st_size / 1e6}
        (self.out / "report").mkdir(exist_ok=True)
        (self.out / "report" / f"onnx_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        log.info("ONNX %s: %s", name, json.dumps(res))


def make_jobs(r: Runner, specs: List[str]) -> List[Job]:
    jobs = []
    for sp in specs:
        v, s = sp.rsplit(":", 1); s = int(s)
        if v.startswith("xd_only_"):
            ds = [d for d in r.datasets if safe(d) == v[len("xd_only_"):]]
            if ds: jobs.append(Job(f"{v}_s{s}", v, seed=s, kind="xd", flt=ds[0]))
        else:
            jobs.append(Job(f"{v}_s{s}", v, seed=s))
    return jobs


def main():
    default_out = Path("artifacts/experiments")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train.csv"))
    ap.add_argument("--test-manifest", type=Path, default=Path("data/manifests/val.csv"))
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out-dir", type=Path, default=default_out)
    ap.add_argument("--budget-hours", type=float, default=10.0)
    ap.add_argument("--analysis-reserve-min", type=float, default=25.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--inner-val-frac", type=float, default=0.1)
    ap.add_argument("--jobs", nargs="+", default=None, help="напр. v4:41 no_ldiv:41 xd_only_RAF_DB:41")
    ap.add_argument("--export", type=str, default=None, help="назва запуску, напр. v4_s41")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.budget_hours = 0.5
        if a.out_dir == default_out: a.out_dir = Path("artifacts/experiments_quick")
    if a.export:
        Runner(a).export_run(a.export); return
    if not a.analyze_only:
        r = Runner(a)
        try:
            r.phase("plan", make_jobs(r, a.jobs or NIGHT_PLAN))
        except KeyboardInterrupt:
            log.warning("Interrupted; building report from finished runs")
    try:
        import analyze_experiments
        analyze_experiments.analyze(a.out_dir)
    except Exception:
        log.error("Analysis failed (run --analyze-only after fixing):\n%s", traceback.format_exc())


if __name__ == "__main__":
    main()