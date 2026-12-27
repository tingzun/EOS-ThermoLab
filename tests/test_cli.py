import csv

import pytest

from eos_thermolab.cli import main


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")


def test_commands_produce_files(tmp_path, capsys):
    out = ["--out", str(tmp_path)]
    assert main(out + ["state", "CO2", "-T", "280", "-P", "30"]) == 0
    assert "氣相" in capsys.readouterr().out
    assert main(out + ["sat", "ch4", "-n", "3"]) == 0
    assert main(out + ["benchmark"]) == 0
    assert main(out + ["plot", "N2"]) == 0
    assert main(out + ["tank", "CH4"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "CH4_PR_saturation.csv", "benchmark.csv", "N2_PR_PV.png", "N2_PT.png", "N2_Z.png"}
    with open(tmp_path / "CH4_PR_saturation.csv", encoding="utf-8-sig") as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_errors_are_reported(tmp_path, capsys):
    assert main(["--out", str(tmp_path), "sat", "CO2", "--tmax", "400"]) == 1
    assert "臨界溫度" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["state", "Xe", "-T", "300", "-P", "1"])


def test_interactive_menu_recovers_from_bad_input(tmp_path, monkeypatch, capsys):
    answers = iter(["9", "1", "XX", "CO2", "abc", "280", "30", "0"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main(["--out", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "請輸入 0 到 5" in text and "輸入無效" in text and "PR" in text
