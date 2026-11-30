"""Numeros de pistes affiches 1, 2, 3... dans l'ordre d'apparition."""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    tree = ast.parse(open(os.path.join(ROOT, "handler.py")).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compact_track_ids")
    ns = {}
    exec(compile(ast.Module([fn], []), "handler.py", "exec"), ns)
    return ns["compact_track_ids"]


def test_compact_ids_in_order_of_appearance():
    f = _load()
    placed = [
        (0.0, [(500000020, 1, 1, False, None), (-1, 5, 5, True, None), (37, 2, 2, False, None)]),
        (0.5, [(37, 2, 2, False, None), (1210, 3, 3, False, None), (-1, 9, 9, False, None)]),
        (1.0, [(500000020, 1, 1, False, None)]),
    ]
    assert f(placed) == {500000020: 1, 37: 2, 1210: 3}
    assert f([]) == {}
