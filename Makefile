PYTHON ?= python3

.PHONY: test demo degraded serve

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src $(PYTHON) -m freight_hs_query.cli demo

degraded:
	PYTHONPATH=src $(PYTHON) -m freight_hs_query.cli degraded

serve:
	PYTHONPATH=src $(PYTHON) -m freight_hs_query.server --host 0.0.0.0 --port 8000
