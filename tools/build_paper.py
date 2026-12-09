"""Build paper/main.pdf using installed local tools; no package installation."""
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"paper"


def main():
    # Standard per-user MiKTeX location, without changing system/global PATH.
    if os.name=="nt":
        p=Path(os.environ.get("LOCALAPPDATA",""))/"Programs/MiKTeX/miktex/bin/x64"
        if p.is_dir():
            os.environ["PATH"]=str(p)+os.pathsep+os.environ.get("PATH","")
    for cmd in ("epstopdf","pdflatex","bibtex"):
        if not shutil.which(cmd):
            raise SystemExit(f"Missing local tool: {cmd}. Install/configure TeX before building.")
    for p in PAPER.glob("*.eps"):
        subprocess.run(["epstopdf",str(p),"--outfile="+str(p.with_name(p.stem+"-eps-converted-to.pdf"))],
                       cwd=PAPER,check=True)
    tex=["pdflatex","-no-shell-escape","-interaction=nonstopmode","-halt-on-error","main.tex"]
    for command in (tex,["bibtex","main"],tex,tex):
        subprocess.run(command,cwd=PAPER,check=True)
    print(PAPER/"main.pdf")


if __name__=="__main__":
    main()
