"""Fail fast if the environment is missing something, before any job time is spent."""
import importlib, sys
bad = []
for m in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "torch"):
    try:
        mod = importlib.import_module(m); print("%-11s %s" % (m, getattr(mod, "__version__", "?")))
    except Exception as e:
        bad.append(m); print("%-11s MISSING (%s)" % (m, e))
try:
    import torch
    print("cuda available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
except Exception:
    pass
if bad:
    sys.exit("missing packages: %s  ->  pip install %s" % (bad, " ".join("scikit-learn" if b == "sklearn" else b for b in bad)))
