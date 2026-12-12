all:
	python experiments.py && python make_figures.py && python make_report.py
figures:
	python make_figures.py && python make_report.py
quick:
	python experiments.py --quick && python make_figures.py --quick
