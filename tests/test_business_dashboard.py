from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]

APP = ROOT / "data/dashboard/app.py"


def launch():

    app = AppTest.from_file(
        str(APP),
        default_timeout=60,
    ).run()

    assert len(app.exception) == 0

    return app


def metrics(app):

    return {
        item.label: item.value
        for item in app.metric
    }


def run_optimization(app):

    app.button(
        key="business_run"
    ).click().run()

    assert len(app.exception) == 0
    assert len(app.error) == 0

    return metrics(app)


def test_live_workspace_default():

    app = launch()

    assert (
        app.sidebar.radio[0].value
        == "Live Recovery Workspace"
    )

    assert metrics(app)["Returned products"] == "8"


def test_quick_demo_live_optimization():

    app = launch()

    result = run_optimization(app)

    assert result["Net recovery value"] == "BRL 1,041.80"
    assert result["Gain over economic greedy"] == "BRL 0.00"
    assert result["Non-disposal rate"] == "100.00%"
    assert result["Products assigned"] == "8"

    assert result["Gross recovery revenue"] == "BRL 1,298.50"
    assert result["Processing cost"] == "BRL 95.10"
    assert result["Reverse freight cost"] == "BRL 161.60"


def test_historical_live_optimization():

    app = launch()

    app.radio(
        key="business_source"
    ).set_value(
        "Historical simulation"
    ).run()

    result = run_optimization(app)

    assert result["Net recovery value"] == "BRL 391,321.05"
    assert result["Gain over economic greedy"] == "BRL 1,871.69"
    assert result["Non-disposal rate"] == "90.01%"
    assert result["Products assigned"] == "5,567"


def test_configuration_change_hides_stale_results():

    app = launch()

    run_optimization(app)

    app.number_input(
        key="business_capacity_Quick demonstration_resell"
    ).set_value(4).run()

    assert len(app.exception) == 0

    assert "Net recovery value" not in metrics(app)

    assert any(
        "Inputs have changed" in item.value
        for item in app.warning
    )


def test_zero_disposal_policy():

    app = launch()

    app.radio(
        key="business_source"
    ).set_value(
        "Historical simulation"
    ).run()

    app.slider(
        key="business_disposal_Historical simulation"
    ).set_value(0).run()

    result = run_optimization(app)

    assert result["Non-disposal rate"] == "100.00%"
    assert result["Net recovery value"] == "BRL 385,064.18"


def test_insufficient_capacity_disables_run():

    app = launch()

    for path in [
        "resell",
        "repair",
        "refurbishment",
        "recycling",
    ]:

        app.number_input(
            key=f"business_capacity_Quick demonstration_{path}"
        ).set_value(0)

    app.run()

    assert len(app.exception) == 0

    assert app.button(
        key="business_run"
    ).disabled


def test_result_persists_during_filtering():

    app = launch()

    before = run_optimization(app)

    app.selectbox(
        key="business_path_filter"
    ).set_value("resell").run()

    assert len(app.exception) == 0

    after = metrics(app)

    assert (
        before["Net recovery value"]
        == after["Net recovery value"]
    )

    assert any(
        "Showing 3 matching products" in item.value
        for item in app.caption
    )
