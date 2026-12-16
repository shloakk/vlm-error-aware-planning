# Build the final report

Generate the vector figures from the checked-in result CSV files, then compile
the IEEE conference paper:

```bash
cd docs/final_report
python3 make_figures.py
tectonic --keep-logs --keep-intermediates main.tex
```

An ordinary TeX Live installation can instead use:

```bash
latexmk -pdf main.tex
```

The report contains clickable links to the public repository and project video.
After any source edit, rebuild `main.pdf` and visually inspect all pages.

All architecture and quantitative plots are checked in as vector PDF and SVG.
The exact numeric inputs live in `artifacts/final_results/`.
