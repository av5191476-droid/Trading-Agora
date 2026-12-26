import json

import numpy as np
import pytest

from agora import synthetic, validation as v
from agora.cli import main
from agora.metrics import sharpe
from agora.strategies import BUILTIN, GRIDS, sma_cross


@pytest.fixture(scope="module")
def panel():
    return synthetic(900, 8, seed=5)


@pytest.mark.parametrize("name", BUILTIN)
def test_builtin_strategies_are_causal(panel, name):
    v.check_causality(panel, BUILTIN[name])


def test_leaks_are_caught(panel):
    with pytest.raises(ValueError, match="futura"):
        v.check_causality(panel, lambda p: np.sign(np.vstack([p.returns[1:], p.returns[:1]])))
    with pytest.raises(ValueError, match="futura"):
        v.check_causality(panel, lambda p: (p.close > p.close.mean(0)).astype(float))


def test_walk_forward_selection_ignores_future(panel):
    kw = dict(train=300, test=100, embargo=5)
    a = v.walk_forward(panel, sma_cross, GRIDS["sma_cross"], **kw)
    b = v.walk_forward(panel.head(700), sma_cross, GRIDS["sma_cross"], **kw)
    for x, y in zip(a.folds, b.folds):
        assert x["params"] == y["params"]
    assert a.start == 305 and np.all(a.result.equity[:305] == a.result.cash0)


def test_noise_is_not_declared_skill():
    rng = np.random.default_rng(0)
    probs, pbo = [], []
    for _ in range(60):
        r = rng.normal(0, 0.01, (40, 1000))
        s = sharpe(r)
        probs.append(v.deflated_sharpe(r[s.argmax()], s)["probability"])
        pbo.append(v.overfit_probability(r))
    assert np.mean(np.array(probs) > 0.95) < 0.12
    assert 0.35 < np.mean(pbo) < 0.65


def test_real_skill_is_recognised():
    r = np.random.default_rng(1).normal(0, 0.01, (20, 1500))
    r[3] += 0.002
    s = sharpe(r)
    assert v.deflated_sharpe(r[3], s)["probability"] > 0.95
    assert v.overfit_probability(r) < 0.05


def test_bootstrap_interval_covers_truth():
    rng, true, hits = np.random.default_rng(2), 0.05 * np.sqrt(252), 0
    for i in range(200):
        lo, hi = v.sharpe_interval(rng.normal(0.0005, 0.01, 750), draws=600, seed=i)
        hits += lo <= true <= hi
    assert hits / 200 > 0.88


@pytest.mark.parametrize("cmd", [["run", "--optimizer", "minimax", "--every", "21"], ["compare"], ["validate"]])
def test_cli_writes_report(cmd, tmp_path):
    assert main([*cmd, "--out", str(tmp_path)]) == 0
    assert "<svg" in (tmp_path / "informe.html").read_text(encoding="utf-8")
    json.loads((tmp_path / "resultado.json").read_text(encoding="utf-8"))


def test_cli_reports_errors(capsys):
    assert main(["run", "--strategy", "nada"]) == 2
    assert main(["run", "--data", "/no/existe"]) == 2
    assert main(["run", "--param", "raro=1"]) == 2
    assert "Error" in capsys.readouterr().err
