"""Automated unit & integration tests for Phase 5 paper figures, tables, and number verification."""

from __future__ import annotations

from pathlib import Path

from scripts.make_plots import generate_all
from scripts.verify_paper_numbers import verify_paper

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_make_plots_generates_all_figures_and_tables(tmp_path: Path) -> None:
    manifest = generate_all(repo_root=REPO_ROOT, out_root=tmp_path)
    assert len(manifest["figures"]) == 4
    assert len(manifest["tables"]) == 5

    for stem, paths in manifest["figures"].items():
        pdf_p = Path(paths["pdf"])
        png_p = Path(paths["png"])
        assert pdf_p.exists() and pdf_p.stat().st_size > 5_000, f"{stem} PDF invalid"
        assert png_p.exists() and png_p.stat().st_size > 20_000, f"{stem} PNG invalid"

    for name, tab_p_str in manifest["tables"].items():
        tab_p = Path(tab_p_str)
        assert tab_p.exists() and tab_p.stat().st_size > 300, f"{name} TeX table invalid"
        content = tab_p.read_text(encoding="utf-8")
        assert "\\begin{table*}" in content and "\\bottomrule" in content


def test_paper_manuscript_json_consistency_and_refs() -> None:
    errors = verify_paper(REPO_ROOT)
    assert errors == [], f"Paper verification reported errors: {errors}"
