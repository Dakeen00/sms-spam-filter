"""End-to-end smoke test: run every script on a tiny MADE-UP dataset in a
temporary folder. It only checks that the scripts run and write their files.
The numbers it produces are meaningless and are never reported."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_fake_dataset(root):
    spam = ["WIN a free prize now call {}", "free entry text WIN to {} now",
            "URGENT you have won £{} cash call now", "claim your free {} prize today"]
    ham = ["see you at {} ok", "are you coming home at {}", "call me later about {} please",
           "lunch at {} with mum", "sorry I am late, home by {}"]
    lines = [f"spam\t{t.format(i)}" for i in range(15) for t in spam]
    lines += [f"ham\t{t.format(i)}" for i in range(30) for t in ham]
    raw = root / "data" / "raw" / "SMSSpamCollection"
    raw.parent.mkdir(parents=True)
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    make_fake_dataset(root)
    args = ["--root", str(root)]
    for script in ("01_make_split.py", "02_run_baseline.py", "03_run_naive_bayes.py",
                   "04_run_softmax.py", "05_threshold_sweep.py", "06_error_analysis.py",
                   "08_stretch_obfuscation.py", "07_final_test_evaluation.py",
                   "09_summarize_results.py"):
        load_script(script).main(args)
    return root


def test_all_outputs_exist(project):
    for f in ["data/splits/train.csv", "data/splits/dev.csv", "data/splits/test.csv",
              "results/split_summary.json", "results/manual_inspection.txt",
              "results/baseline_dev.json", "results/naive_bayes_dev.json",
              "results/nb_top_words.json", "results/softmax_dev.json",
              "results/threshold_sweep_dev.json", "results/chosen_thresholds.json",
              "results/errors_dev_summary.json", "results/stretch_obfuscation_dev.json",
              "results/final_test_results.json", "results/results_table.md",
              "results/TEST_RUN_DONE.json", "results/summary.md", "models/features.json",
              "models/naive_bayes.npz", "models/softmax.npz"]:
        assert (project / f).exists(), f


def test_split_is_not_remade(project, capsys):
    before = (project / "data/splits/train.csv").read_text()
    load_script("01_make_split.py").main(["--root", str(project)])
    assert "already exist" in capsys.readouterr().out
    assert (project / "data/splits/train.csv").read_text() == before


def test_second_test_run_is_refused(project, capsys):
    load_script("07_final_test_evaluation.py").main(["--root", str(project)])
    assert "Refusing to run again" in capsys.readouterr().out


def test_demo_runs_and_explains(project):
    import sys
    sys.path.insert(0, str(ROOT / "demo"))
    from app import Demo
    from spamfilter.config import Paths
    r = Demo(Paths(project)).analyse("WIN a free prize now, call 0800")
    assert 0.0 <= r["nb_p_spam"] <= 1.0 and 0.0 <= r["sm_p_spam"] <= 1.0
    assert r["tokens"][:3] == ["win", "a", "free"]
    assert len(r["nb_top_words"]) > 0
