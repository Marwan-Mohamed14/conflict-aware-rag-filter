"""Run the experiment at several noise levels, one after another, then build the paper figures.
  python run_all.py                     full runs (300 questions) at 40%, 10%, 30%, 50% noise (~9-10 hours)
  python run_all.py --smoke             smoke runs (20 questions) instead
  python run_all.py --levels 0.4,0.1    choose the levels (in this order)
Keeps Windows awake while it runs (the setting ends when this script ends). Logs: results/log_<run>.txt"""
import sys, os, time, subprocess, ctypes

SMOKE = "--smoke" in sys.argv
LEVELS = sys.argv[sys.argv.index("--levels") + 1].split(",") if "--levels" in sys.argv else ["0.4", "0.1", "0.3", "0.5"]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
env = dict(os.environ, PYTHONIOENCODING="utf-8")

if os.name == "nt":   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while this process runs
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

T0 = time.time()
for lv in LEVELS:
    name = ("smoke" if SMOKE else "full") + ("" if float(lv) == 0.4 else f"_n{round(float(lv) * 100)}")
    cmd = [sys.executable, "-u", "main.py"] + (["--smoke"] if SMOKE else []) + ["--noise", lv]
    print(f"[{time.strftime('%H:%M')}] start {name}: {' '.join(cmd[2:])}  -> results/log_{name}.txt", flush=True)
    t = time.time()
    with open(f"results/log_{name}.txt", "w", encoding="utf-8") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"[{time.strftime('%H:%M')}] {name} finished with exit code {code} after {(time.time()-t)/60:.1f} min", flush=True)
    if code != 0:
        print("Stopped: see the log above for the error."); sys.exit(code)

print(f"[{time.strftime('%H:%M')}] building figures", flush=True)
subprocess.call([sys.executable, "make_figures.py"] + (["--smoke"] if SMOKE else []), env=env)
print(f"All done in {(time.time()-T0)/60:.0f} min")
