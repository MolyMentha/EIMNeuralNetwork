"""Validate release contents and write a portable SHA-256 inventory."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/"docs/release_manifest.json"
FORBIDDEN={".latex-codex",".codex","__pycache__",".pytest_cache",".venv","venv"}


def main():
    files=[ROOT/p for p in subprocess.check_output(
        ["git","ls-files","--cached","--others","--exclude-standard","-z"],
        cwd=ROOT).decode().split("\0") if p]
    assert len(files)==len(set(files))
    entries=[]
    for p in sorted(files):
        rel=p.relative_to(ROOT)
        assert not FORBIDDEN.intersection(rel.parts),str(rel)
        assert p.name not in (".env","id_rsa","id_ed25519"),str(rel)
        assert p.stat().st_size<50*1024**2, f"Large file requires a separate artifact policy: {rel}"
        if p==MANIFEST:
            continue
        data=p.read_bytes()
        if p.suffix.lower() in {".json",".py",".m",".md",".tex",".bib",".yml",".yaml",".txt"}:
            patterns=(rb"gh[pousr]_[A-Za-z0-9]{30,}",rb"github_pat_[A-Za-z0-9_]{40,}",
                      rb"sk-proj-[A-Za-z0-9_-]{30,}",rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----")
            assert not any(re.search(pat,data) for pat in patterns),f"Potential secret: {rel}"
        entries.append(dict(path=rel.as_posix(),bytes=len(data),
                            sha256=hashlib.sha256(data).hexdigest()))
    tex=(ROOT/"paper/main.tex").read_text(encoding="utf-8")
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",tex):
        assert (ROOT/"paper"/name).is_file(),f"Missing figure dependency: {name}"
    assert (ROOT/"paper/stabilized_eim_cmame_refs.bib").is_file()
    MANIFEST.write_text(json.dumps(dict(format=1,scope="non-ignored release files, excluding this manifest",
        line_endings="preserved by .gitattributes",file_count=len(entries),
        total_bytes=sum(e["bytes"] for e in entries),files=entries),indent=2)+"\n",encoding="utf-8")
    print(f"Validated {len(entries)} files; {sum(e['bytes'] for e in entries)/1024**2:.2f} MiB.")


if __name__=="__main__":
    main()
