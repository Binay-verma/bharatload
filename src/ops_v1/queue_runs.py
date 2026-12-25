"""Runs a list of back-tests one after another. Usage: python queue_runs.py LOGFILE "ridge energy L2" "gbm energy L2" ..."""
import os
import subprocess
import sys
import time

log = sys.argv[1]
for job in sys.argv[2:]:
    t = time.time()
    with open(log, "a") as f:
        f.write(f"== {time.strftime('%H:%M:%S')} start {job}\n"); f.flush()
        r = subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_local.py")] + job.split(),
                           stdout=f, stderr=subprocess.STDOUT)
        f.write(f"== {time.strftime('%H:%M:%S')} end {job}: code {r.returncode}, {(time.time() - t) / 60:.1f} min\n")
