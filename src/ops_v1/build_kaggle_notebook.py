"""Writes the Kaggle notebook that runs fm_gpu.py on fm_inputs.npz."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s)


def code(s):
    return dict(cell_type="code", metadata={}, source=s, outputs=[], execution_count=None)


INTRO = """# Electricity demand: foundation-model runs

**Before you press run**
1. Right side, *Session options*: **Accelerator = GPU T4 x2**, **Internet = On**.
2. Right side, *Input*: **Upload** -> **New dataset** -> drop `fm_inputs.npz`, any name, **Create**. Wait until it shows up.
3. Top right: **Save Version** -> **Save & Run All (Commit)** -> **Save**. You can close the browser after that.

When it is finished, open the version, go to **Output** and download every `results_part*.zip`. Attach them in the chat."""

CHECK = """import glob, os, subprocess, sys, time
import torch
print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'torch', torch.__version__)
assert torch.cuda.is_available(), 'No GPU: set Accelerator to GPU T4 x2 and run again'
hits = glob.glob('/kaggle/input/**/fm_inputs.npz', recursive=True)
if not hits:                                   # Kaggle may have unpacked the file
    d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/energy_raw.npy', recursive=True)]
    assert d, 'fm_inputs.npz was not found: add it under Input and run again'
    import numpy as np
    np.savez('/kaggle/working/fm_inputs.npz', **{os.path.basename(p)[:-4]: np.load(p) for p in glob.glob(d[0] + '/*.npy')})
    hits = ['/kaggle/working/fm_inputs.npz']
INPUT = hits[0]; print('input:', INPUT, round(os.path.getsize(INPUT) / 1e6, 1), 'MB')"""

INSTALL = """r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'chronos-forecasting==3.0.0', 'timesfm==3.0.2', 'transformers>=5.0,<6', 'peft>=0.18'], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
r = subprocess.run([sys.executable, '-c', 'import torch, transformers, peft, chronos, timesfm3; from chronos import Chronos2Pipeline, Chronos3Pipeline; from timesfm3 import TimesFM3Evaluator; print("versions", torch.__version__, transformers.__version__, peft.__version__, torch.cuda.is_available())'], capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-1500:]); assert 'versions' in r.stdout, 'The packages did not import'"""

RUN = """from fm_gpu import JOBS
n = max(1, torch.cuda.device_count()); os.makedirs('/kaggle/working/out', exist_ok=True); procs = []
for i in range(n):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), BUDGET_H='8.5', HF_HUB_DISABLE_PROGRESS_BARS='1')
    procs.append(subprocess.Popen([sys.executable, '-u', 'fm_gpu.py', INPUT, '/kaggle/working/out', str(i), str(n)], env=env,
                                  stdout=open(f'/kaggle/working/run_{i}.log', 'w'), stderr=subprocess.STDOUT))
seen = 0; t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(30)
    files = sorted(glob.glob('/kaggle/working/out/*.npz'))
    if len(files) != seen:
        seen = len(files); print(f'{(time.time() - t0) / 60:.0f} min: {seen} of {len(JOBS)} parts done, last: {os.path.basename(max(files, key=os.path.getmtime))}', flush=True)
for i in range(n):
    print(f'--- log {i}'); print(open(f'/kaggle/working/run_{i}.log').read()[-2500:])"""

PACK = """import zipfile
files = sorted(glob.glob('/kaggle/working/out/*')); part, size, z = 0, 1e12, None
for f in files + sorted(glob.glob('/kaggle/working/run_*.log')):
    s = os.path.getsize(f)
    if size + s > 24e6:
        if z: z.close()
        part += 1; size = 0; z = zipfile.ZipFile(f'/kaggle/working/results_part{part}.zip', 'w', zipfile.ZIP_STORED)
    z.write(f, os.path.basename(f)); size += s
z.close()
print('Download these files from the Output tab and attach them in the chat:')
for f in sorted(glob.glob('/kaggle/working/results_part*.zip')): print(os.path.basename(f), round(os.path.getsize(f) / 1e6, 1), 'MB')
print(len(glob.glob('/kaggle/working/out/*.npz')), 'of', len(JOBS), 'parts are inside')"""


def main(out):
    src = (HERE / "fm_gpu.py").read_text()
    nb = dict(cells=[md(INTRO), code(CHECK), code(INSTALL), code("%%writefile fm_gpu.py\n" + src), code(RUN), code(PACK)],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python", version="3.11"),
                            kaggle=dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True, language="python", sourceType="notebook")),
              nbformat=4, nbformat_minor=4)
    Path(out).write_text(json.dumps(nb, indent=1))
    print(out, len(json.dumps(nb)) // 1000, "kB")


if __name__ == "__main__":
    main(sys.argv[1])
