# Reproduction Guide

Run all commands from the repository root.

## Environment

Python 3.12 is recommended.

Create a dedicated environment:

    conda create -n supplychain python=3.12 -y
    conda activate supplychain
    python -m pip install -r requirements.txt
    python -m pip check

Verify that the CBC solver is available:

    python -c "import pulp; print(pulp.listSolvers(onlyAvailable=True))"

## Reproduce the analytical audit

The following scripts use the processed datasets
included in the repository.

Run in this order:

    python scripts/reproduce_ml_baseline.py
    python scripts/validate_ml_temporal.py
    python scripts/reproduce_returns.py
    python scripts/reproduce_milp.py
    python scripts/compare_feasible_baselines.py
    python scripts/analyze_capacity_sensitivity.py
    python scripts/sync_dashboard_data.py

Generated analytical evidence is stored in:

    results/audit/

Synchronized dashboard datasets are stored in:

    data/dashboard/

The original notebooks document the historical
data preprocessing and inventory experiments.

## Automated regression tests

    python -m pytest tests/test_project.py -v

Expected result for the audited dataset:

    14 passed

## Launch the dashboard

    python -m streamlit run data/dashboard/app.py

Open the local URL printed in the terminal.

## Reproducibility notes

The recorded audit was executed on macOS using
Python 3.12.14.

Package versions are recorded in requirements.txt,
requirements-lock.txt and environment.yml.

Solver timings and some machine learning results
may vary across platforms and dependency versions.

See VALIDATION_REPORT.md for verified findings,
methodological corrections and limitations.
