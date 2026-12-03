"""Architecture screen. Every architecture gets the same inputs (the cached normalized windows), the same folds and the
same loss, so only the network differs. Cells (label, window):
    rt / challenge   control: the window contains the response, so a working architecture should show within-child skill
    rt / last1       the question on the last second before the target (EEG only)
    rt / pre         the question on the 2 s before the target
    cluster / last1  streak label (no response in a row), pre window, binary cross-entropy
A screen fits on CV folds 1 to 4 (a different fold stops the training) and scores fold 0, one seed. Only a cell whose
within-child skill beats the base network's by more than config.TUNE_MARGIN is promoted to a full run (5 folds + R5),
which must then be scored with --drop-fold 0. Everything lands in results/zoo_screen.csv; failures are rows, not crashes.

    python main.py zoo --probe                       does each architecture build, run and learn (shape, finite, not constant)
    python main.py zoo --screen [--archs A B] [--epochs 12]
    python main.py zoo --report                      table of fold-0 within-child skill, architecture by cell
    python main.py zoo --promote                     writes zoo_promote.txt (arch label window per line)
    python main.py zoo --full ARCH LABEL WINDOW      5 folds + R5 -> preds_zoo_<ARCH>_<LABEL>_<WINDOW>.csv
"""
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import baselines, config, data_utils, extra, models, windows

CELLS = [("rt", "challenge"), ("rt", "last1"), ("rt", "pre"), ("cluster", "last1")]
NTIMES = {"challenge": 200, "pre": 200, "last1": 100}


def _file(name, smoke=False):
    return config.RESULTS / (("smoke_" if smoke else "") + name)


def build(arch, n_times):
    """A network mapping (batch, channels, samples) to one output per trial (a logit for the binary label)."""
    import torch
    if arch == "base":                        # the EEGNet-style network used so far
        return models._eegnet(torch, n_times, 0, config.CNN_HP["drop"], config.CNN_HP["kernel"])
    import braindecode.models as bm
    cls = getattr(bm, arch)
    kw = dict(n_chans=config.N_CH, n_outputs=1, n_times=n_times, sfreq=config.SFREQ)
    try:
        net = cls(**kw)
    except TypeError:                         # a signature without sfreq
        kw.pop("sfreq")
        net = cls(**kw)

    class Wrap(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x, h=None):
            return self.net(x).reshape(len(x), -1)[:, 0]
    return Wrap(net)


def probe(batch=256):
    """Build every architecture at both input lengths, one forward and backward pass on random input: output shape,
    finite, not constant across trials (a log-softmax over one output is always 0), parameters, time per batch."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for arch in ["base"] + list(config.ZOO):
        for nt in sorted(set(NTIMES.values())):
            row = dict(arch=arch, n_times=nt)
            net = None
            try:
                net = build(arch, nt).to(dev)
                x = torch.randn(batch, config.N_CH, nt, device=dev)
                out = net(x)
                sd = float(out.detach().std())
                row["ok"] = bool(tuple(out.shape) == (batch,) and torch.isfinite(out).all().item() and sd > 0)
                if not row["ok"]:
                    row["error"] = f"bad output: shape {tuple(out.shape)}, std {sd:.3g}"
                out.mean().backward()
                row["params"] = sum(p.numel() for p in net.parameters())
                if dev == "cuda":
                    torch.cuda.synchronize(); t0 = time.time()
                    for _ in range(3):
                        net.zero_grad(); net(x).mean().backward()
                    torch.cuda.synchronize()
                    row["ms_per_batch"] = round((time.time() - t0) / 3 * 1000, 1)
                    row["est_min_per_12_epoch_fit"] = round(row["ms_per_batch"] * 12 * 160 / 60000, 1)   # about 80k training rows
            except Exception as e:
                row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:160]}")
            rows.append(row)
            net = None
            if dev == "cuda":
                torch.cuda.empty_cache()
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    R.to_csv(_file("zoo_probe.csv"), index=False)
    return R


def _probe_ok(arch, nt):
    f = _file("zoo_probe.csv")
    if arch == "base" or not f.exists():
        return True
    R = pd.read_csv(f)
    r = R[(R["arch"] == arch) & (R["n_times"] == nt)]
    return bool(len(r) and r["ok"].iloc[0])


def _table(label, T, S):
    if label == "rt":
        V, I = models._with_eeg(baselines.trial_table(T, S))
        return V, I, float(V.loc[V["split"] == "cv", "y"].mean())
    V, fill = extra.label_table(T, S, label)
    V, I = models._with_eeg(V)
    return V, I, fill


def _use(V, window):
    return (V["keep_eeg"] & V["keep_pre"]).to_numpy() if window in ("pre", "last1") else V["keep_eeg"].to_numpy()


def _gpu_window(V, I, window):
    import torch
    dev_rows = V.loc[(V["split"] == "cv") & V["keep_eeg"], "row"].to_numpy()
    return torch.from_numpy(np.ascontiguousarray(models.window_arrays(window, "run", I, dev_rows)[V["row"].to_numpy()])).cuda()


def _fit(arch, Xg, yg, tr, va, seed, epochs, binary, batch=512):
    """Train on rows tr, stop on rows va (other children); returns a function from row indices to predictions
    (standardized scale for the RT label, probabilities for the binary label)."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    dev = Xg.device
    net = build(arch, Xg.shape[2]).to(dev)
    lr = config.ZOO_LR.get(arch, config.ZOO_LR["default"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=config.CNN_HP["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (-(-len(tr) // batch)))
    Fn = torch.nn.functional
    lossf = (lambda o, t: Fn.binary_cross_entropy_with_logits(o, t)) if binary else (lambda o, t: ((o - t) ** 2).mean())
    tr_t, va_t = torch.as_tensor(tr, device=dev), torch.as_tensor(va, device=dev)

    def forward(idx):
        res = []
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(idx), batch):
                res.append(net(Xg[idx[i:i + batch]].float()).float())
        return torch.cat(res)

    best, state, best_ep = np.inf, None, 0
    for ep in tqdm(range(epochs), desc="  epochs", leave=False):
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        net.train()
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(net(Xg[j].float()).float(), yg[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        v = float(lossf(forward(va_t), yg[va_t]))
        if not np.isfinite(v):
            raise FloatingPointError(f"validation loss is {v} at epoch {ep + 1}")
        if v < best:
            best, best_ep, state = v, ep, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    tqdm.write(f"  {arch}: best epoch {best_ep + 1} of {epochs}, validation loss {best:.4f}")

    def predict(idx):
        o = forward(torch.as_tensor(idx, device=dev))
        return (torch.sigmoid(o) if binary else o).cpu().numpy()
    return predict


def _metrics(pid, y, p):
    """Within-child skill against the child's own mean (the same definition as evaluate.py), the within-child
    correlation, and total skill against the training mean of y."""
    d = pd.DataFrame({"pid": pid, "y": y, "p": p})
    g = d.groupby("pid")
    yc, pc = d["y"] - g["y"].transform("mean"), d["p"] - g["p"].transform("mean")
    e = d["y"] - d["p"]
    return dict(within=float(1 - ((e - e.groupby(d["pid"]).transform("mean")) ** 2).sum() / (yc ** 2).sum()),
                corr=float(np.corrcoef(yc, pc)[0, 1]),
                total=float(1 - (e ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum()))


def screen(T, S, archs=None, cells=None, epochs=12, seed=0, smoke=False):
    import torch
    archs = archs or (["base"] + list(config.ZOO))
    path = _file("zoo_screen.csv", smoke)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    done = set(zip(old.get("arch", []), old.get("label", []), old.get("window", []), old.get("seed", []), old.get("epochs", [])))
    for label, window in (cells or CELLS):
        todo = [a for a in archs if (a, label, window, seed, epochs) not in done]
        todo = [a for a in todo if _probe_ok(a, NTIMES[window])]
        if not todo:
            continue
        V, I, _ = _table(label, T, S)
        use = _use(V, window)
        folds, split = V["fold"].to_numpy(), V["split"].to_numpy()
        y = V["y"].to_numpy(float)
        binary = label != "rt"
        trn = (split == "cv") & use & (folds != 0)
        vf = sorted(set(folds[trn]))[0]
        tr, va = np.where(trn & (folds != vf))[0], np.where(trn & (folds == vf))[0]
        te = np.where((split == "cv") & use & (folds == 0))[0]
        m, sd = (0.0, 1.0) if binary else (y[tr].mean(), y[tr].std())
        yg = torch.as_tensor((y - m) / sd, dtype=torch.float32, device="cuda")
        Xg = _gpu_window(V, I, window)
        for arch in todo:
            t0 = time.time()
            row = dict(arch=arch, label=label, window=window, seed=seed, epochs=epochs)
            try:
                p = _fit(arch, Xg, yg, tr, va, seed, epochs, binary)(te) * sd + m
                row.update(status="ok", **_metrics(V["pid"].to_numpy()[te], y[te], p))
            except Exception as e:
                row.update(status=f"error: {type(e).__name__}: {str(e)[:140]}")
                torch.cuda.empty_cache()
            row.update(fit_s=round(time.time() - t0), children=int(V["pid"].iloc[te].nunique()), trials=len(te))
            print(f"[{label}/{window}] {arch}: {row['status']}" + (f"  within {row['within']:+.4f}  corr {row['corr']:+.3f}" if row["status"] == "ok" else ""))
            pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
            old = pd.read_csv(path)
        del Xg
        torch.cuda.empty_cache()


def report(smoke=False):
    R = pd.read_csv(_file("zoo_screen.csv", smoke))
    ok = R[R["status"] == "ok"].copy()
    ok["cell"] = ok["label"] + "/" + ok["window"]
    print(ok.pivot_table(index="arch", columns="cell", values="within", aggfunc="mean").round(4).to_string())
    print("\nfold-0 within-child skill, one seed. Differences under about 0.003 are seed noise; promotion needs more than "
          f"{config.TUNE_MARGIN} over the base network in the same cell.")
    bad = R[R["status"] != "ok"][["arch", "label", "window", "status"]]
    if len(bad):
        print("\nfailed:\n" + bad.to_string(index=False))


def promote(top=4):
    R = pd.read_csv(_file("zoo_screen.csv"))
    R = R[R["status"] == "ok"]
    found = []
    for (label, window), G in R.groupby(["label", "window"]):
        if (label, window) == ("rt", "challenge"):           # the control cell is for reading, not for promotion
            continue
        b = G.loc[G["arch"] == "base", "within"]
        b = float(b.iloc[0]) if len(b) else 0.0
        found += [(r.within - b, r.arch, label, window) for r in G.itertuples() if r.arch != "base" and r.within - b > config.TUNE_MARGIN]
    found.sort(reverse=True)
    lines = [f"{a} {l} {w}" for _, a, l, w in found[:top]]
    _file("zoo_promote.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"promoted {len(lines)} of {len(found)} candidates over the margin: {lines or 'none'}")


def run_full(T, S, arch, label, window, seed=0, epochs=12):
    """5 CV folds and R5 for one architecture, cell and seed. Columns: zoo_<arch>_<label>_<window>, plus the matched
    history-only controls ctl_r (ridge) and ctl_g (boosting) on the same trials. Score with --keep pre eeg --drop-fold 0
    --vs ctl_g (fold 0 chose the cell)."""
    import torch
    V, I, fill = _table(label, T, S)
    use = _use(V, window)
    folds, split = V["fold"].to_numpy(), V["split"].to_numpy()
    y_all = V["y"].to_numpy(float)
    binary = label != "rt"
    Xg = _gpu_window(V, I, window)
    name = f"zoo_{arch}_{label}_{window}"
    pred = np.full(len(V), np.nan)
    jobs = [(k, (split == "cv") & use & (folds != k), (split == "cv") & use & (folds == k)) for k in sorted(set(folds[split == "cv"]))]
    jobs.append((-1, (split == "cv") & use, (split == "test") & use))
    for k, trn, tst in tqdm(jobs, desc=name):
        fs = sorted(set(folds[trn]))
        vf = fs[(fs.index(k + 1) if (k + 1) in fs else 0)] if k >= 0 else fs[0]
        tr, va = np.where(trn & (folds != vf))[0], np.where(trn & (folds == vf))[0]
        m, sd = (0.0, 1.0) if binary else (y_all[tr].mean(), y_all[tr].std())
        yg = torch.as_tensor((y_all - m) / sd, dtype=torch.float32, device="cuda")
        idx = np.where(tst)[0]
        pred[idx] = _fit(arch, Xg, yg, tr, va, seed, epochs, binary)(idx) * sd + m
    del Xg
    torch.cuda.empty_cache()
    H = baselines._x_history(V, fill)[:, 1:].astype(np.float32)
    P = V[data_utils.PRED_KEYS].copy()
    P[name] = pred
    P["ctl_r"] = models._ridge_oof(V, use, H, y_all, "ctl_r")
    P["ctl_g"] = models._gbm_oof(V, use, H, y_all, "ctl_g", seed)
    if binary:
        P["ceiling"] = baselines.trait_ceiling(V)
        P["global"] = models._oof(V, V["keep_eeg"].to_numpy(), lambda tr, te: np.full(int(te.sum()), y_all[tr].mean()), "global")
        return P
    keys = ["pid", "run", "trial_n"]
    return P.merge(data_utils.load_preds("baselines")[keys + ["history"]], on=keys, how="left", validate="one_to_one")
