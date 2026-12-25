set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

default: arxiv

pdf:
    mkdir -p .build output/pdf
    cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../.build main.tex
    cp .build/main.pdf output/pdf/clifford-filters.pdf

arxiv: pdf
    tar -czf output/arxiv-source.tar.gz -C paper main.tex data.tex figure.tex circuit.tex references.bib -C ../.build main.bbl
    sed -n '/^\\begin{abstract}/,/^\\end{abstract}/p' paper/main.tex | sed '1d;$d' | paste -sd ' ' - > output/arxiv-abstract.txt

reproduce:
    python3 experiments/benchmark.py
    python3 -B experiments/check.py
    python3 -B experiments/dqi.py
    python3 experiments/report.py paper/data.tex
    just arxiv

check: arxiv
    dir=$(mktemp -d .build/arxiv.XXXXXXXX); \
    archive=output/arxiv-source.tar.gz; \
    ! tar -tzf "$archive" | LC_ALL=C grep -Ev '^[A-Za-z0-9_+.,=-]+$' || exit 1; \
    ! tar -tzf "$archive" | grep -Ei '\.(aux|log|out|blg|fls|fdb_latexmk)$' || exit 1; \
    test -s output/arxiv-abstract.txt; \
    test "$(wc -m < output/arxiv-abstract.txt)" -le 1920; \
    tar -xzf "$archive" -C "$dir"; \
    cd "$dir"; \
    test -s main.bbl; \
    for pass in 1 2 3; do pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex > build.log; done; \
    ! grep -E 'undefined|Overfull|LaTeX Warning|Package .* Warning' main.log || exit 1; \
    pdftotext -layout main.pdf extracted.txt; \
    pdftotext -layout ../main.pdf expected.txt; \
    cmp extracted.txt expected.txt; \
    pdfinfo main.pdf | grep -E 'Pages:|Page size:'
