"""Capacity analysis CLI and Streamlit compatibility launcher."""

from pathlib import Path
import runpy

from streamlit.runtime.scriptrunner import get_script_run_ctx


ROOT = Path(__file__).resolve().parents[1]


def main():

    if get_script_run_ctx(suppress_warning=True) is not None:

        target = ROOT / "data/dashboard/app.py"

    else:

        target = ROOT / "scripts/_capacity_sensitivity_impl.py"

    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
