#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TECTONIC="${REPO_ROOT}/.venv/bin/tectonic"

if [[ ! -x "${TECTONIC}" ]]; then
  TECTONIC="$(command -v tectonic)"
fi

cd "${SCRIPT_DIR}"

echo "[1/3] Compiling named arXiv / camera-ready PDF (paper/main.pdf)..."
"${TECTONIC}" -X compile main.tex

echo "[2/3] Compiling double-blind Springer LRE review PDF (paper/main_anonymous_lre.pdf)..."
TMP_ANON="${SCRIPT_DIR}/_main_anonymous_tmp.tex"
TMP_BIB="${SCRIPT_DIR}/_references_anonymous_tmp.bib"
trap 'rm -f "${TMP_ANON}" "${TMP_BIB}"' EXIT

python3 - <<'PY'
from pathlib import Path
import re

bib = Path("references.bib").read_text(encoding="utf-8")
anon_entry = """@misc{nepal2026everestner,
  title={Prior Study on {Nepali} Subword Tokenization (Citation Withheld for Double-Blind Review)},
  author={{Anonymous Author(s)}},
  howpublished={Citation details withheld to preserve double-blind peer review},
  year={2026}
}"""
bib_anon = re.sub(
    r"@article\{nepal2026everestner,.*?\n\}",
    anon_entry,
    bib,
    flags=re.S,
)
Path("_references_anonymous_tmp.bib").write_text(bib_anon, encoding="utf-8")

tex = Path("main.tex").read_text(encoding="utf-8")
tex_anon = (
    tex.replace(r"\anonymousfalse", r"\anonymoustrue")
    .replace(r"\bibliography{references}", r"\bibliography{_references_anonymous_tmp}")
)
Path("_main_anonymous_tmp.tex").write_text(tex_anon, encoding="utf-8")
PY

"${TECTONIC}" -X compile "${TMP_ANON}"
mv -f _main_anonymous_tmp.pdf main_anonymous_lre.pdf

echo "[3/3] Compiling separate Springer LRE Title Page (paper/title_page_springer_lre.pdf)..."
"${TECTONIC}" -X compile title_page_springer_lre.tex

echo "Build complete:"
ls -lh main.pdf main_anonymous_lre.pdf title_page_springer_lre.pdf
