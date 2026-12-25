"""Runs the foundation models on a GPU (Kaggle) from fm_inputs.npz. Resumable: one file per model and arm.

python fm_gpu.py INPUTS OUTDIR SHARD NSHARDS [LIMIT_ORIGINS]

Zero-shot arms: L0 (demand only), L0long (the same with the whole known history), L1, L2, L3 (stage-1 effects taken out),
L1t and L1p (typed flags only, public holidays only), L2x (as L2, the 40 series of one origin seen together),
native (temperature and public holiday given to the model as covariates).
Fine-tuned arms (Chronos-2 only): retrained every half-year on days before the first origin of that half-year. Which of four
settings is used is decided by a fixed rule on 2021-2022 data: the lowest mean absolute log error over horizons 1 to 14.
"""
import json
import os
import shutil
import sys
import time

import numpy as np

H, CTX, EVERY = 14, 730, 28
LEVELS = np.arange(1, 10) / 10
START = time.time()
BUDGET_H = float(os.environ.get("BUDGET_H", 10.5))
LAST_ORIGINS = int(os.environ.get("LAST_ORIGINS", 0))

REPO = {"chronos2": "amazon/chronos-2", "timesfm3": "google/timesfm-3.0-pytorch", "chronos3s": "amazon/chronos-3-small",
        "chronos3b": "amazon/chronos-3-base", "chronos3l": "amazon/chronos-3-large"}
SMALL = ["chronos2", "timesfm3", "chronos3s"]
# most important first; "q" keeps all nine deciles, otherwise only the median
JOBS = ([(m, "energy", a, "q") for a in ("L0", "L2") for m in SMALL] + [(m, "energy", "L1", "m") for m in SMALL]
        + [(m, "peak", "L0", "m") for m in SMALL] + [(m, "peak", "L2", "q") for m in SMALL] + [(m, "peak", "L1", "m") for m in SMALL]
        + [(m, "energy", "L3", "m") for m in SMALL] + [(m, "energy", "native", "m") for m in SMALL]
        + [("chronos3b", "energy", a, "m") for a in ("L0", "L2")] + [("chronos3l", "energy", a, "m") for a in ("L0", "L2")]
        + [(m, "energy", "L0long", "m") for m in SMALL] + [(m, "energy", a, "m") for a in ("L1t", "L1p") for m in SMALL]
        + [(m, "energy", "L2x", "q") for m in ("chronos2", "chronos3s")])
TUNE = {"full_1e-6": dict(finetune_mode="full", learning_rate=1e-6), "full_1e-5": dict(finetune_mode="full", learning_rate=1e-5),
        "lora_1e-5": dict(finetune_mode="lora", learning_rate=1e-5), "lora_1e-4": dict(finetune_mode="lora", learning_rate=1e-4)}
STEPS, TUNE_BATCH = int(os.environ.get("TUNE_STEPS", 1000)), int(os.environ.get("TUNE_BATCH", 64))
N_RETRAIN = 9                                      # July 2022, January 2023, ..., July 2026
JOBS += [("tune", "energy", k, "") for k in TUNE] + [("tuned", "energy", f"{a}_{k}", "") for k in range(N_RETRAIN) for a in ("L2", "native")]


def pack_forecast(Q, ref):
    """Q: log deciles [..., 9], ref: log of the last known value [origin, series]. Median in steps of 0.0001 from ref,
    the other deciles as steps of 0.001 between neighbours. Undone by unpack_forecast in fm_effects.py."""
    med = Q[..., 4]
    e = np.diff(np.round((Q - med[..., None]) / 0.001), axis=-1)
    clip = lambda a: np.clip(np.nan_to_num(np.round(a), nan=32767), -32767, 32767).astype(np.int16)
    return dict(ref=ref.astype(np.float32), M=clip((med - ref[:, :, None]) / 0.0001), E=clip(e), bad=int((~np.isfinite(Q)).sum()))


class Inputs:
    def __init__(self, path):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        self.org, self.S = self.z["org"], len(self.z["series"])

    def unpack(self, k):
        return self.z[k].astype(np.float64) / 65535 * (self.z[k + "_hi"] - self.z[k + "_lo"]) + self.z[k + "_lo"]

    def histories(self, target, arm):
        """float32 [origin, series, CTX] in GWh or MW, without the effects for L1, L2, L3."""
        if arm == "L0long":                              # everything known at the origin, up to 2048 days
            Y = np.exp(self.unpack(f"{target}_raw")[0])
            return [Y[max(0, t - 2047):t + 1, j].astype(np.float32) for t in self.org for j in range(self.S)]
        out = np.empty((len(self.org), self.S, CTX), np.float32)
        if arm in ("L0", "native"):
            Y = self.unpack(f"{target}_raw")[0]
            for i, t in enumerate(self.org):
                out[i] = Y[t - CTX + 1:t + 1].T
        else:
            W = self.unpack(f"{target}_{arm.rstrip('x')}")
            for i in range(len(self.org)):
                b, k = divmod(i, EVERY)
                out[i] = W[b, k:k + CTX].T
        return np.exp(out)

    def covariates(self):
        """Two channels: daily mean temperature (observed, then archived forecast) and public holiday share."""
        T, F, Hh = self.z["temp"] / 100.0, self.z["temp_fc"] / 100.0, self.z["holiday"] / 200.0
        past = np.empty((len(self.org), self.S, 2, CTX), np.float32)
        fut = np.empty((len(self.org), self.S, 2, H), np.float32)
        for i, t in enumerate(self.org):
            past[i, :, 0], past[i, :, 1] = T[t - CTX + 1:t + 1].T, Hh[t - CTX + 1:t + 1].T
            fut[i, :, 0], fut[i, :, 1] = F[i].T, Hh[t + 1:t + H + 1].T
        return past.reshape(-1, 2, CTX), fut.reshape(-1, 2, H)


def revision(name):
    """Commit of the weights on the Hugging Face hub, for the record."""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(REPO.get(name, REPO["chronos2"])).sha
    except Exception:
        return None


def fetch(name, have={}):
    """Folder with the weights: a local copy (MODELS) or a download, tried again when the hub is busy."""
    if os.environ.get("MODELS"):
        return os.path.join(os.environ["MODELS"], os.path.basename(REPO[name]))
    if name not in have:
        from huggingface_hub import snapshot_download
        for k in range(12):
            try:
                have[name] = snapshot_download(REPO[name], allow_patterns=["*.json", "*.safetensors"])
                break
            except Exception as e:
                print("download of", REPO[name], "failed, waiting", repr(e)[:200], flush=True)
                time.sleep(60)
        else:
            raise RuntimeError("could not download " + REPO[name])
    return have[name]


def load(name, device, cross=False):
    """cross: series of one call share information; only ever used with the 40 series of a single origin."""
    src = fetch(name)
    if name == "chronos2":
        from chronos import Chronos2Pipeline
        m = Chronos2Pipeline.from_pretrained(src, device_map=device)
        ix = [list(np.round(m.quantiles, 4)).index(round(float(l), 4)) for l in LEVELS]
        return lambda x, bs: np.stack([o[0].float().cpu().numpy()[ix].T for o in m.predict(x, prediction_length=H, batch_size=bs, cross_learning=cross)])
    if name.startswith("chronos3"):
        from chronos import Chronos3Pipeline
        m = Chronos3Pipeline.from_pretrained(src, device_map=device)
        ix = [list(np.round(m.quantiles, 4)).index(round(float(l), 4)) for l in LEVELS]
        return lambda x, bs: np.stack([o[0].float().cpu().numpy()[ix].T for o in m.predict(
            x, prediction_length=H, batch_size=bs, cross_learning=cross, symmetric_averaging=False, context_upsampling=False,
            clip_nonnegative=False, snap_integers=False)])
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    m = TimesFM3Evaluator(ModelConfig(checkpoint_path=src, device=device, per_core_batch_size=128 if device != "cpu" else 32,
                                      local_files_only=True))

    def f(x, bs):
        if isinstance(x[0], dict):
            t = [d["target"] for d in x]
            c = [np.stack([np.concatenate([d["past_covariates"][k], d["future_covariates"][k]]) for k in d["past_covariates"]]) for d in x]
        else:
            t, c = list(x), None
        out = m.predict_batch(t, horizon=H, past_future_covariates=c, return_quantiles=True, use_symmetric_averaging=False)
        q = [np.asarray(o.quantiles) for o in out]
        return np.stack([a if a.shape[0] == H else a.T for a in q])
    return f


# ------------------------------------------------------------------ fine-tuning of Chronos-2
def chronos2(path, device):
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(path, device_map=device)


def tune(base, X, setting, device, seed=0):
    import torch
    np.random.seed(seed); torch.manual_seed(seed)
    tmp = f"/tmp/tune_{os.getpid()}"
    ft = base.fit(X, prediction_length=H, context_length=CTX, num_steps=STEPS, batch_size=TUNE_BATCH, min_past=56, output_dir=tmp,
                  disable_tqdm=True, seed=seed, **TUNE[setting])
    shutil.rmtree(tmp, ignore_errors=True)
    if hasattr(ft.model, "merge_and_unload"):
        ft.model = ft.model.merge_and_unload()
    return ft


def deciles(pipe, X, bs):
    ix = [list(np.round(pipe.quantiles, 4)).index(round(float(l), 4)) for l in LEVELS]
    return np.stack([o[0].float().cpu().numpy()[ix].T for o in pipe.predict(X, prediction_length=H, batch_size=bs, cross_learning=False)])


def series_dicts(I, target_rows, lo, hi):
    """Training series lo..hi for the native arm: demand with observed temperature and public holidays."""
    T, Hh = I.z["temp"] / 100.0, I.z["holiday"] / 200.0
    return [dict(target=target_rows[lo:hi, j].astype(np.float32), past_covariates={"temperature": T[lo:hi, j].astype(np.float32), "holiday": Hh[lo:hi, j].astype(np.float32)},
                 future_covariates={"temperature": np.zeros(H, np.float32), "holiday": np.zeros(H, np.float32)}) for j in range(I.S)]


def tune_job(I, setting, device, src, bs):
    """One setting: train on days up to 1 July 2021, score on origins up to 17 December 2022 (series adjusted with effects known then)."""
    Y = np.exp(I.unpack("tune_L2")[0]); u = int(I.z["tune_u"]); n = len(Y)
    base = chronos2(src, device)
    ft = tune(base, [Y[:u + 1, j].astype(np.float32) for j in range(I.S)], setting, device)
    org = np.arange(u, n - H, int(os.environ.get("TUNE_EVAL_EVERY", 7)))
    X = [Y[t - CTX + 1:t + 1, j].astype(np.float32) for t in org for j in range(I.S)]
    A = np.log(np.stack([Y[t + 1:t + H + 1, j] for t in org for j in range(I.S)]))
    e = {k: np.abs(np.log(np.maximum(deciles(p, X, bs)[..., 4], 1e-6)) - A).mean(0) for k, p in (("zero_shot", base), (setting, ft))}
    return {k: [round(float(x), 6) for x in v] for k, v in e.items()}


def choice(outdir, wait_h=2.0):
    t0 = time.time()
    while True:
        have = {k: os.path.join(outdir, f"tune_{k}.json") for k in TUNE}
        done = {k: json.load(open(f)) for k, f in have.items() if os.path.exists(f)}
        if len(done) == len(TUNE) or (time.time() - t0) / 3600 > wait_h:
            score = {k: float(np.mean(d[k])) for k, d in done.items() if k in d and np.isfinite(d[k]).all()}
            if not score:
                raise RuntimeError("no fine-tuning setting has finished")
            return min(score, key=score.get), score
        time.sleep(20)


def tuned_job(I, arm, k, device, src, bs, setting):
    u = int(I.z["retrain_u"][k])                          # last known day of the first origin of this half-year
    end = int(I.z["retrain_u"][k + 1]) if k + 1 < len(I.z["retrain_u"]) else 10 ** 9
    sel = np.flatnonzero((I.org >= u) & (I.org < end))
    assert len(sel), "no origins in this half-year"
    base = chronos2(src, device)
    if arm == "L2":
        Y = np.exp(I.unpack("retrain_L2")[k])
        X = [Y[:u + 1, j].astype(np.float32) for j in range(I.S)]
    else:
        X = series_dicts(I, np.exp(I.unpack("energy_raw")[0]), 0, u + 1)
    ft = tune(base, X, setting, device)
    hist = I.histories("energy", arm)[sel].reshape(-1, CTX)
    ref = np.log(hist[:, -1].astype(float)).reshape(len(sel), I.S)
    if arm == "native":
        p, f = I.covariates()
        p, f = p.reshape(len(I.org), I.S, 2, CTX)[sel].reshape(-1, 2, CTX), f.reshape(len(I.org), I.S, 2, H)[sel].reshape(-1, 2, H)
        hist = [dict(target=h, past_covariates={"temperature": a[0], "holiday": a[1]}, future_covariates={"temperature": b[0], "holiday": b[1]})
                for h, a, b in zip(hist, p, f)]
    return sel, np.log(np.maximum(deciles(ft, list(hist), bs), 1e-6)).reshape(len(sel), I.S, H, 9), ref


def main(inputs, outdir, shard, nshards, limit=None):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.environ.get("THREADS"):
        torch.set_num_threads(int(os.environ["THREADS"]))
    I = Inputs(inputs)
    if limit:
        I.org = I.org[:limit]; I.z["temp_fc"] = I.z["temp_fc"][:limit]
    os.makedirs(outdir, exist_ok=True)
    log, model, have = [], None, None
    only = [x for x in os.environ.get("ONLY", "").split(",") if x]          # run only jobs whose name contains one of these ("=name": exactly)
    for n, (name, target, arm, keep) in enumerate(JOBS):
        if n % nshards != shard or (only and not any(f"{target}_{name}_{arm}" == x[1:] if x[0] == "=" else x in f"{target}_{name}_{arm}" for x in only)):
            continue
        f_out = os.path.join(outdir, f"{target}_{name}_{arm}.npz")
        if os.path.exists(f_out):
            continue
        if (time.time() - START) / 3600 > BUDGET_H:
            print("time budget reached before", f_out, flush=True); break
        t0 = time.time()
        if name in ("tune", "tuned"):
            try:
                model, have = None, None; torch.cuda.empty_cache() if device == "cuda" else None
                bs, src2 = 512 if device == "cuda" else 64, fetch("chronos2")
                if name == "tune":
                    r = tune_job(I, arm, device, src2, bs)
                    json.dump(r, open(os.path.join(outdir, f"tune_{arm}.json"), "w"))
                    np.savez_compressed(f_out, **{k.replace("-", "_"): np.array(v) for k, v in r.items()})
                else:
                    a, k = arm.split("_")
                    setting, score = choice(outdir)
                    sel, Q, ref = tuned_job(I, a, int(k), device, src2, bs, setting)
                    np.savez_compressed(f_out, sel=sel, setting=setting, score=json.dumps(score), **pack_forecast(Q, ref))
                log.append(dict(file=os.path.basename(f_out), seconds=round(time.time() - t0, 1), device=device, weights=revision(name)))
            except Exception as e:
                print("FAILED", name, arm, repr(e)[:800], flush=True); log.append(dict(file=os.path.basename(f_out), error=repr(e)[:800]))
                if name == "tune":                       # tells the other process not to wait for this setting
                    json.dump({}, open(os.path.join(outdir, f"tune_{arm}.json"), "w"))
            json.dump(log, open(os.path.join(outdir, f"log_{shard}.json"), "w"), indent=1)
            print(log[-1], flush=True)
            continue
        try:
            cross = arm.endswith("x")
            if have != (name, cross):
                model = None; torch.cuda.empty_cache() if device == "cuda" else None
                model, have = load(name, device, cross), (name, cross)
            hist = I.histories(target, arm)
            n_org = len(I.org)
            if LAST_ORIGINS and arm not in ("L0long", "native"):       # a computer without a GPU: only the latest origins
                hist, n_org = hist[-LAST_ORIGINS:], min(LAST_ORIGINS, n_org)
            hist = hist if arm == "L0long" else hist.reshape(-1, CTX)
            if arm == "native":
                p, f = I.covariates()
                X = [dict(target=h, past_covariates={"temperature": a[0], "holiday": a[1]}, future_covariates={"temperature": b[0], "holiday": b[1]})
                     for h, a, b in zip(hist, p, f)]
            else:
                X = list(hist)
            bs = {"chronos3l": 128, "chronos3b": 256}.get(name, 512) if device == "cuda" else 64
            out, step = [], 8192 if device == "cuda" else 256
            if cross:
                bs = step = I.S                       # one origin at a time, so nothing from a later day can leak in
            for i in range(0, len(X), step):
                out.append(model(X[i:i + step], bs).astype(np.float32))
                if i == 0 or (i // step) % (400 if cross else 4) == 3:
                    print(f"{name} {target} {arm}: {min(i + step, len(X))}/{len(X)} after {time.time() - t0:.0f} s", flush=True)
            Q = np.log(np.maximum(np.concatenate(out), 1e-6)).reshape(n_org, I.S, H, 9)
            d = pack_forecast(Q, np.log(np.array([h[-1] for h in hist], float)).reshape(n_org, I.S))
            if keep != "q":
                d.pop("E")
            np.savez_compressed(f_out, **d)
            log.append(dict(file=os.path.basename(f_out), seconds=round(time.time() - t0, 1), device=device, bad=d["bad"], weights=revision(name)))
        except Exception as e:                    # one failing arm must not stop the others
            print("FAILED", name, target, arm, repr(e)[:500], flush=True)
            log.append(dict(file=os.path.basename(f_out), error=repr(e)[:500])); model, have = None, None
        json.dump(log, open(os.path.join(outdir, f"log_{shard}.json"), "w"), indent=1)
        print(log[-1], flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else None)
