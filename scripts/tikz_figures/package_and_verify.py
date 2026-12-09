"""Compile main.tex with TikZ-EPS figures, build the compilation ZIP bundle, and run dual clean-room tests."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import fitz

REPO = Path(r"c:\Users\Amir092\OneDrive\桌面\EIM_PDE")
CMAME_DIR = REPO / "versions" / "cmame"
TIKZ_TEX_DIR = REPO / "scripts" / "tikz_figures" / "tex"
BUNDLE_ZIP = CMAME_DIR / "stabilized_eim_cmame_tikz_eps_bundle.zip"
SCRATCH = Path(r"C:\Users\Amir092\.gemini\antigravity\brain\13fb4223-8cc5-4512-92fd-1db94659400d\scratch")
PREVIEW_DIR = SCRATCH / "final_eps_pdf_preview"

EPS_FIGURES = [
    "rational_all_selectors.eps",
    "main_rate_transfer.eps",
    "lshape_multiscale_galerkin.eps",
    "plate_von_mises.eps",
]

README_TEXT = """Stabilized Empirical Interpolation Methods — LaTeX Compilation Bundle (TikZ EPS Figures)
========================================================================================

Contents:
  - main.tex                        : Main manuscript (elsarticle, 3p, 11pt)
  - stabilized_eim_cmame_refs.bib   : BibTeX bibliography
  - main.bbl                        : Pre-generated BibTeX file
  - *.eps (4 files)                 : TikZ/pgfplots-generated EPS figures
  - tikz_sources/                   : Standalone TikZ/pgfplots .tex sources for all 4 figures

Compilation (Option 1 — pdflatex / Overleaf, recommended):
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex

Compilation (Option 2 — classic DVI/PS/EPS pipeline):
  latex main.tex
  bibtex main
  latex main.tex
  latex main.tex
  dvips main.dvi -o main.ps
  ps2pdf main.ps main.pdf
"""


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    parts = [p for p in env.get("PATH", "").split(";") if p and not p.rstrip("\\").lower().endswith(".exe")]
    miktex = os.path.join(env.get("LOCALAPPDATA", ""), "Programs", "MiKTeX", "miktex", "bin", "x64")
    env["PATH"] = miktex + ";" + ";".join(parts)
    return env


def run_cmd(args: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    res = subprocess.run(
        args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120
    )
    if res.returncode != 0:
        print(f"FAILED: {' '.join(args)} in {cwd}")
        print(res.stdout[-2500:])
        print(res.stderr[-1000:])
        raise RuntimeError(f"Command failed: {args[0]}")
    return res


def audit_log(work_dir: Path, label: str) -> int:
    log = (work_dir / "main.log").read_text(encoding="utf-8", errors="replace")
    blg = (work_dir / "main.blg").read_text(encoding="utf-8", errors="replace")
    m_pages = re.search(r"Output written on main\.(?:pdf|dvi) \((\d+) pages", log)
    pages = int(m_pages.group(1)) if m_pages else -1
    errs = [l for l in log.splitlines() if l.startswith("!")]
    warns = [l for l in log.splitlines() if "Warning:" in l]
    oh = [l for l in log.splitlines() if "Overfull \\hbox" in l]
    ov = [l for l in log.splitlines() if "Overfull \\vbox" in l]
    undef = [l for l in log.splitlines() if "undefined" in l.lower()]
    bw = [l for l in blg.splitlines() if "Warning--" in l or "error" in l.lower()]
    print(
        f"[{label}] Pages={pages} Err={len(errs)} Warn={len(warns)} "
        f"OH={len(oh)} OV={len(ov)} Undef={len(undef)} BibW={len(bw)}"
    )
    for w in warns[:10]:
        print("   W:", w)
    for b in bw[:10]:
        print("   B:", b)
    if errs or warns or oh or ov or undef or bw:
        raise RuntimeError(f"Audit failed for {label}")
    return pages


def main() -> None:
    env = clean_env()
    miktex = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64"
    pdflatex = str(miktex / "pdflatex.exe")
    latex = str(miktex / "latex.exe")
    bibtex = str(miktex / "bibtex.exe")
    dvips = str(miktex / "dvips.exe")
    ps2pdf = str(miktex / "ps2pdf.exe")

    # 1. Compile main.tex in versions/cmame via pdflatex
    for f in CMAME_DIR.glob("*-eps-converted-to.pdf"):
        f.unlink()
    run_cmd([pdflatex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], CMAME_DIR, env)
    run_cmd([bibtex, "main"], CMAME_DIR, env)
    run_cmd([pdflatex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], CMAME_DIR, env)
    run_cmd([pdflatex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], CMAME_DIR, env)
    pages = audit_log(CMAME_DIR, "versions/cmame pdflatex")

    # Render key pages of versions/cmame/main.pdf for visual check
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(CMAME_DIR / "main.pdf")
    print(f"PDF verified: {len(doc)} pages")
    fig_pages = set([1, len(doc)])
    for i, page in enumerate(doc):
        txt = page.get_text()
        if any(f"Figure {k}:" in txt for k in range(1, 5)):
            fig_pages.add(i + 1)
    print("Rendering pages with figures + first/last:", sorted(fig_pages))
    for p in sorted(fig_pages):
        doc[p - 1].get_pixmap(dpi=150).save(str(PREVIEW_DIR / f"page_{p:02d}.png"))
    doc.close()

    # 2. Build clean self-contained compilation ZIP bundle
    active_stems = {Path(f).stem for f in EPS_FIGURES}
    if BUNDLE_ZIP.exists():
        BUNDLE_ZIP.unlink()
    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in ["main.tex", "stabilized_eim_cmame_refs.bib", "main.bbl"] + EPS_FIGURES:
            src = CMAME_DIR / fname
            assert src.exists(), f"Missing {src}"
            zf.write(src, arcname=fname)
        zf.writestr("README.txt", README_TEXT)
        for src in sorted(TIKZ_TEX_DIR.iterdir()):
            if src.is_file() and src.suffix.lower() in {".tex", ".png"}:
                if any(src.stem.startswith(st) for st in active_stems) or src.stem.startswith("plate_panel_"):
                    zf.write(src, arcname=f"tikz_sources/{src.name}")
    print(f"[ZIP] Created {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / 1024:.1f} KB)")

    # 3A. Clean-room Test A: pdflatex
    test_a = SCRATCH / "cleanroom_pdflatex"
    if test_a.exists():
        shutil.rmtree(test_a)
    test_a.mkdir(parents=True)
    with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
        zf.extractall(test_a)
    run_cmd([pdflatex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], test_a, env)
    run_cmd([bibtex, "main"], test_a, env)
    run_cmd([pdflatex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], test_a, env)
    run_cmd([pdflatex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], test_a, env)
    audit_log(test_a, "clean-room pdflatex")

    # 3B. Clean-room Test B: classic latex + dvips + ps2pdf
    test_b = SCRATCH / "cleanroom_dvips"
    if test_b.exists():
        shutil.rmtree(test_b)
    test_b.mkdir(parents=True)
    with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
        zf.extractall(test_b)
    run_cmd([latex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], test_b, env)
    run_cmd([bibtex, "main"], test_b, env)
    run_cmd([latex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], test_b, env)
    run_cmd([latex, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], test_b, env)
    audit_log(test_b, "clean-room latex+dvi")
    run_cmd([dvips, "main.dvi", "-o", "main.ps"], test_b, env)
    run_cmd([ps2pdf, "main.ps", "main.pdf"], test_b, env)
    d2 = fitz.open(test_b / "main.pdf")
    print(f"[clean-room latex+dvips+ps2pdf] PDF generated cleanly: {len(d2)} pages, {(test_b/'main.pdf').stat().st_size/1024:.1f} KB")
    d2.close()

    # 4. Clean temporary build files in versions/cmame/ (preserve *-eps-converted-to.pdf for -no-shell-escape live preview)
    for tmp in ["main.aux", "main.blg", "main.log", "main.out", "main.spl"]:
        p = CMAME_DIR / tmp
        if p.exists():
            p.unlink()
    print("Temporary files cleaned from versions/cmame/ (kept *-eps-converted-to.pdf for LaTeX Codex).")


if __name__ == "__main__":
    main()
