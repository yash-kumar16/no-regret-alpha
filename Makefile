.PHONY: install test study robustness all clean

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

study:
	python scripts/run_study.py

robustness:
	python scripts/run_study.py --rebalance W --quick
	python scripts/run_study.py --rebalance Q --quick
	python scripts/run_study.py --learner-loss net --quick --suffix _netloss

all: test study robustness

clean:
	rm -rf results/tables/* results/figures/* __pycache__ nra/__pycache__ tests/__pycache__ .pytest_cache
