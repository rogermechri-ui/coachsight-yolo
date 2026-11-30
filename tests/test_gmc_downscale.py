"""Compensation du mouvement de camera : changer la reduction ne doit pas la casser."""
import ast
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _load():
    # handler.py importe le moteur entier : on n'extrait que la fonction pure.
    src = open(os.path.join(ROOT, "handler.py")).read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "set_gmc_downscale")
    ns = {}
    exec(compile(ast.Module([fn], []), "handler.py", "exec"), ns)
    return ns["set_gmc_downscale"]


class _Fake:
    def __init__(self):
        self.downscale = 2
        self.resets = 0

    def reset_params(self):
        self.resets += 1


def test_reset_only_when_value_changes():
    f = _load()
    g = _Fake()
    assert f(g, 2) is False and g.resets == 0
    assert f(g, 3) is True and g.downscale == 3 and g.resets == 1
    assert f(g, 3) is False and g.resets == 1


def test_real_gmc_keeps_working_after_change():
    gmc_mod = pytest.importorskip("ultralytics.trackers.utils.gmc")
    cv2 = pytest.importorskip("cv2")
    f = _load()
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (1080, 2100, 3), dtype=np.uint8), (0, 0), 3)
    frames = [np.ascontiguousarray(base[:, dx:dx + 1920]) for dx in (0, 0, 12, 24)]
    g = gmc_mod.GMC(method="sparseOptFlow", downscale=2)
    g.apply(frames[0])
    f(g, 3)
    g.apply(frames[1])                # repart de zero, sans erreur
    W = g.apply(frames[2])            # camera decalee de 12 px vers la droite
    assert abs(W[0, 2] + 12) < 3 and abs(W[1, 2]) < 3


def test_real_gmc_fails_without_reset():
    # Le defaut d'origine : sans remise a zero, la comparaison echoue.
    gmc_mod = pytest.importorskip("ultralytics.trackers.utils.gmc")
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8), (0, 0), 3)
    g = gmc_mod.GMC(method="sparseOptFlow", downscale=2)
    g.apply(img)
    g.downscale = 3
    with pytest.raises(Exception):
        g.apply(img)
