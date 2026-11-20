from pathlib import Path

# Several tests create temporary folders under <repo>/scratch (git-ignored); make sure it exists on a fresh clone.
(Path(__file__).resolve().parents[2] / "scratch").mkdir(exist_ok=True)
