# Build TikZ figures into SVG for the slides.
FIGS := hydro_tasklist subgrid_tasklist

all: $(FIGS:%=%.svg)

%.pdf: %.tex
	pdflatex -interaction=nonstopmode -halt-on-error $<

%.svg: %.pdf
	pdftocairo -svg $< $@

clean:
	rm -f *.aux *.log *.pdf

.PHONY: all clean
