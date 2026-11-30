"""Memoire du suiveur : meme duree quelle que soit la cadence de suivi."""
import ast
import os
import re
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _load():
    # handler.py importe le moteur entier : on n'extrait que la fonction pure.
    src = open(os.path.join(ROOT, "handler.py")).read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tracker_config")
    ns = {"os": os, "tempfile": tempfile}
    exec(compile(ast.Module([fn], []), "handler.py", "exec"), ns)
    return ns["tracker_config"]


BASE = os.path.join(ROOT, "botsort_coachsight.yaml")


def _buffer(path):
    return int(re.search(r"^track_buffer:\s*(\d+)", open(path).read(), flags=re.M).group(1))


def test_default_rate_keeps_the_shipped_file():
    assert _load()(BASE, 6, 10) == BASE
    assert _buffer(BASE) == 60


def test_twelve_fps_keeps_ten_seconds(tmp_path):
    path = _load()(BASE, 12, 10, out_dir=str(tmp_path))
    assert path != BASE and _buffer(path) == 120
    # rien d'autre ne change
    strip = lambda p: re.sub(r"^track_buffer:\s*\d+", "", open(p).read(), flags=re.M)
    assert strip(path) == strip(BASE)


def test_missing_line_returns_base(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("tracker_type: botsort\n")
    assert _load()(str(p), 12, 10, out_dir=str(tmp_path)) == str(p)
