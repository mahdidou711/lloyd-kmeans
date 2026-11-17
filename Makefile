# lloyd-kmeans: targets all, test, figures, clean.
# The interpreter can be overridden: make PYTHON=.venv/bin/python test
PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/src
export MPLCONFIGDIR := $(CURDIR)/.mplconfig

.PHONY: all test figures clean install

all: test figures

install:
	$(PYTHON) -m pip install -r requirements.txt

# Unit tests of the library.
test:
	$(PYTHON) -m pytest -q

# Regenerate the full outputs in results/ and the showcase PNG files in assets/.
figures:
	$(PYTHON) scripts/make_figures.py --results results --assets assets

clean:
	rm -rf results .pytest_cache .mplconfig
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -rf {} +
