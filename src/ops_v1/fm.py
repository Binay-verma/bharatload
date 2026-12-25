"""Zero-shot foundation models behind one call: list of histories in, nine deciles for 14 days out.

All models read the last CONTEXT days. Weights are used as released; nothing is trained here.
"""
import numpy as np

LEVELS = np.arange(1, 10) / 10
H = 14


class Chronos2:
    name = "chronos2"

    def __init__(self, path, device="cpu", dtype=None):
        from chronos import Chronos2Pipeline
        kw = {} if dtype is None else dict(dtype=dtype)
        self.m = Chronos2Pipeline.from_pretrained(path, device_map=device, **kw)
        q = list(np.round(self.m.quantiles, 4))
        self.ix = [q.index(round(float(l), 4)) for l in LEVELS]

    def __call__(self, hist, past=None, future=None, batch=256):
        """hist: list of 1-d arrays; past/future: lists of 2-d arrays (channels x days) or None. Returns n x 14 x 9."""
        x = _pack(hist, past, future)
        out = self.m.predict(x, prediction_length=H, batch_size=batch, cross_learning=False)
        return np.stack([o[0].float().cpu().numpy()[self.ix].T for o in out])


class Chronos3:
    def __init__(self, path, name, device="cpu", fast=True, dtype=None):
        from chronos import Chronos3Pipeline
        kw = {} if dtype is None else dict(dtype=dtype)
        self.name, self.fast = name, fast
        self.m = Chronos3Pipeline.from_pretrained(path, device_map=device, **kw)
        q = list(np.round(self.m.quantiles, 4))
        self.ix = [q.index(round(float(l), 4)) for l in LEVELS]

    def __call__(self, hist, past=None, future=None, batch=256):
        x = _pack(hist, past, future)
        kw = dict(symmetric_averaging=False, context_upsampling=False) if self.fast else {}
        out = self.m.predict(x, prediction_length=H, batch_size=batch, cross_learning=False, clip_nonnegative=False,
                             snap_integers=False, **kw)
        return np.stack([o[0].float().cpu().numpy()[self.ix].T for o in out])


class TimesFM3:
    name = "timesfm3"

    def __init__(self, path, device="cpu", batch=32, fast=True):
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        self.m = TimesFM3Evaluator(ModelConfig(checkpoint_path=path, device=device, per_core_batch_size=batch, local_files_only=True))
        self.fast = fast

    def __call__(self, hist, past=None, future=None, batch=None):
        cov = None
        if past is not None:
            cov = [np.concatenate([p, f], axis=1).astype(np.float32) for p, f in zip(past, future)]
        out = self.m.predict_batch([np.asarray(h, np.float32) for h in hist], horizon=H, past_future_covariates=cov,
                                   return_quantiles=True, use_symmetric_averaging=not self.fast)
        q = [np.asarray(o.quantiles) for o in out]
        return np.stack([a if a.shape[0] == H else a.T for a in q])


def _pack(hist, past, future):
    if past is None:
        return [np.asarray(h, np.float32) for h in hist]
    out = []
    for h, p, f in zip(hist, past, future):
        out.append(dict(target=np.asarray(h, np.float32),
                        past_covariates={f"c{i}": p[i].astype(np.float32) for i in range(len(p))},
                        future_covariates={f"c{i}": f[i].astype(np.float32) for i in range(len(f))}))
    return out
