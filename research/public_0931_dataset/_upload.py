import subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print("CWD:", os.getcwd())
print("Files:", os.listdir("."))
r = subprocess.run(
    [sys.executable, "-c", "from kaggle.cli import main; main()",
     "datasets", "create", "-p", ".", "-u"],
    capture_output=True, text=True, timeout=180,
)
print(f"RC: {r.returncode}")
print(r.stdout[-1500:])
if r.stderr: print("STDERR:", r.stderr[:400])
