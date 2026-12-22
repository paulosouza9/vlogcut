"""End-to-end check with the real WhisperX, on speech made by the macOS `say` command.

One sentence is said three times, then comes a 4 s silence and a different sentence. vlogcut must find
one retake group of three, keep one of them, and cut the silence. Run: python scripts/e2e_macos.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPEATED = "Today I want to show you how I edit all of my videos."
OTHER = "First, I record everything on my phone."


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        script = f"{REPEATED} [[slnc 900]] {REPEATED} [[slnc 900]] {REPEATED} [[slnc 4000]] {OTHER} [[slnc 500]]"
        subprocess.run(["say", "-v", "Samantha", "-o", str(tmp / "talk.aiff"), script], check=True)
        subprocess.run([sys.executable, "-m", "vlogcut", str(tmp / "talk.aiff"), "--out", str(tmp / "out"),
                        "--model", "small.en"], check=True)
        print((tmp / "out" / "report.md").read_text())
        (rec,) = json.loads((tmp / "out" / "cuts.json").read_text())

    assert len(rec["retakes"]) == 1, "expected one retake group"
    assert len(rec["retakes"][0]["takes"]) == 3, "expected three takes"
    assert rec["kept_seconds"] < 0.6 * rec["duration"], "two takes and the long silence should be gone"
    longest = max((b["start"] - a["end"] for a, b in zip(rec["keep"], rec["keep"][1:])), default=0)
    assert longest > 3, "the 4 s silence should be cut"
    print("end-to-end check passed")


if __name__ == "__main__":
    main()
