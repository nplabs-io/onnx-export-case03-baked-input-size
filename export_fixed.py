"""Step 2: export the FIXED wrapper and show it matches PyTorch at every size."""
from measure import run

if __name__ == "__main__":
    run("fixed", "fixed.json")
