"""CysFragBench v7. Run with %run run_v7.py --task check in Spyder."""

import subprocess, sys
from pathlib import Path

if __name__ == "__main__":
    # A separate interpreter prevents imports from earlier Spyder projects.
    script = Path(__file__).resolve().with_name("worker7.py")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(script), *sys.argv[1:]],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise RuntimeError(
                "V7 stopped. See the first error above. Completed checkpoints are preserved."
            )
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        raise
