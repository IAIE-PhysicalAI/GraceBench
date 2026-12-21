#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MAIN="${1:-paper.tex}"
if [[ "$MAIN" != *.tex ]]; then
  MAIN="${MAIN}.tex"
fi

if [[ ! -f "$MAIN" ]]; then
  echo "Error: cannot find $MAIN"
  exit 1
fi

JOB="${MAIN%.tex}"

echo "== Preflight: checking local LaTeX inputs and figures for $MAIN"
python3 - "$MAIN" <<'PY'
import re
import sys
from pathlib import Path

root = Path.cwd()
main = Path(sys.argv[1])
seen = set()
missing = []

def tex_name(name: str) -> Path:
    path = Path(name)
    if path.suffix:
        return path
    return Path(name + ".tex")

def figure_candidates(name: str):
    path = Path(name)
    if path.suffix:
        return [path]
    return [Path(name + ext) for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps")]

def visit_tex(path: Path):
    full = path if path.is_absolute() else (root / path).resolve()
    if full in seen:
        return
    seen.add(full)
    if not full.exists():
        missing.append(str(path))
        return
    text = full.read_text(errors="replace")
    base = full.parent

    for _, name in re.findall(r"\\(input|include)\{([^}]+)\}", text):
        visit_tex(base / tex_name(name))

    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        candidates = [(base / c) for c in figure_candidates(name)]
        if not any(c.exists() for c in candidates):
            missing.append(name)

    for names in re.findall(r"\\bibliography\{([^}]+)\}", text):
        for name in names.split(","):
            bib = base / (name.strip() + ".bib")
            if not bib.exists():
                missing.append(str(bib.relative_to(root) if bib.is_relative_to(root) else bib))

visit_tex(main)

if missing:
    print("Missing files:")
    for item in sorted(set(missing)):
        print("  -", item)
    sys.exit(2)

print("Preflight OK.")
PY

echo "== Compiling"
if command -v tectonic >/dev/null 2>&1; then
  tectonic -X compile "$MAIN"
elif command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error "$MAIN"
elif command -v xelatex >/dev/null 2>&1; then
  xelatex -interaction=nonstopmode -halt-on-error "$MAIN"
  if [[ -f "${JOB}.aux" ]] && command -v bibtex >/dev/null 2>&1; then
    bibtex "$JOB" || true
  fi
  xelatex -interaction=nonstopmode -halt-on-error "$MAIN"
  xelatex -interaction=nonstopmode -halt-on-error "$MAIN"
else
  echo "Error: no LaTeX compiler found. Install tectonic, latexmk, or xelatex."
  exit 1
fi

if [[ ! -f "${JOB}.pdf" ]]; then
  echo "Error: compile finished but ${JOB}.pdf was not created."
  exit 1
fi

echo "== Done: ${ROOT}/${JOB}.pdf"
