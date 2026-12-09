"""Output / cache locations (mutable, set by the CLI) and the logger."""
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # folder that holds lago.py


class Paths:
    out = ROOT / "runs"
    cache = ROOT / "cache"


P = Paths()


def log(*parts):
    line = time.strftime("%H:%M:%S ") + " ".join(str(p) for p in parts)
    print(line, flush=True)
    P.out.mkdir(parents=True, exist_ok=True)
    with open(P.out / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")
