"""Relance toutes les expériences et régénère figures/ et results/."""
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).parent / "experiments"
for script in sorted(EXP.glob("0*.py")):
    print(f"\n=== {script.name} ===")
    subprocess.run([sys.executable, script.name], cwd=EXP, check=True)
print("\nTerminé : voir figures/ et results/.")
