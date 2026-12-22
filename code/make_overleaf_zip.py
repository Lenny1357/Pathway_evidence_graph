"""Bundle paper.tex with every figure and \\input file it uses into results/paper_overleaf.zip."""
import os, re, sys, zipfile
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
tex = open(os.path.join(R, "paper.tex")).read()
deps = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex) + \
       [f if f.endswith(".tex") else f + ".tex" for f in re.findall(r"\\input\{([^}]*)\}", tex)]
with zipfile.ZipFile(os.path.join(R, "paper_overleaf.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["paper.tex"] + deps:
        z.write(os.path.join(R, f), f)
print("zipped", 1 + len(deps), "files")
