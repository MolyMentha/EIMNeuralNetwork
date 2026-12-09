"""Create and validate a complete ZIP of the committed project tree."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["git","archive","--format=zip","--prefix=EIMNeuralNetwork/",
                    "-o",str(args.output),"HEAD"],cwd=ROOT,check=True)
    with zipfile.ZipFile(args.output) as z:
        assert z.testzip() is None
        count=len(z.infolist())
        names=set(z.namelist())
        assert "EIMNeuralNetwork/paper/main.tex" in names
        assert not any("/.git/" in n or "/.latex-codex/" in n or "/__pycache__/" in n for n in names)
    with args.output.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    args.output.with_suffix(".zip.sha256").write_text(digest+"  "+args.output.name+"\n",encoding="ascii")
    print(f"ZIP verified: {count} entries, {args.output.stat().st_size/1024**2:.2f} MiB")
    print("SHA256="+digest)
    print(args.output)


if __name__=="__main__":main()
