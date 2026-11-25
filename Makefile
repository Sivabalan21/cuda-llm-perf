# Analysis targets (no GPU and no API key needed: everything is computed from saved results).
# On CIMS: source env/modules.sh first (activates the pinned .venv).
PY ?= python

.PHONY: figures analysis baselines hybrid obfuscation test

baselines:
	$(PY) models/baselines.py

hybrid:
	$(PY) models/hybrid.py --run step14_pro step14_35lite step14_31lite $(if $(wildcard results/llm/gemma_hybrid_extract/samples.jsonl),gemma_hybrid_extract)

obfuscation:
	$(PY) eval/obfuscation.py

analysis:
	$(PY) eval/collect.py
	$(PY) eval/analysis.py
	$(PY) eval/case_studies.py
	$(PY) eval/write_check.py

figures: analysis
	$(PY) figures/make_figures.py

test:
	$(PY) -m pytest -q tests
