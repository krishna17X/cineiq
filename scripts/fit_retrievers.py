"""Step 2: fit EASE + ItemKNN (from one Gram matrix) and the content matrix. ~3 min."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cineiq.context import Context
from cineiq.data import load_split
from cineiq.pipeline import fit_retrievers

ctx = Context(load_split())
print("fitting retrievers...", flush=True)
fit_retrievers(ctx)
print("saved to artifacts/")
