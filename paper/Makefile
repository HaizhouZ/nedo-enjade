.PHONY: pdf figures check archive-check clean

pdf:
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

figures:
	python3 schematic.py
	python3 analyze.py

archive-check: check
	python3 ../research/verify.py
	python3 ../research/reproduce.py --check

check:
	python3 check.py

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
