"""Equipes et recollage d'apres la repartition des couleurs du maillot."""
import ast
import bisect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import teamsplit  # noqa: E402


def _load(*names):
    # handler.py importe le moteur entier : on n'extrait que les fonctions pures.
    tree = ast.parse(open(os.path.join(ROOT, "handler.py")).read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"teamsplit": teamsplit, "np": np, "bisect": bisect, "TRACK_STITCH_S": 8.0, "TRACK_STITCH_COLOR": 28.0}
    exec(compile(ast.Module(fns, []), "handler.py", "exec"), ns)
    return ns


W, N, REF = [20, 0, 0, 20], [0, 20, 0, 20], [0, 0, 20, 20]


def test_split_teams_override_and_referee():
    f = _load("apply_split_teams")["apply_split_teams"]
    # groupes de teamsplit dans le meme ordre que les equipes deja trouvees
    track_team = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 7: 0, 9: 1}
    votes = {1: W, 2: W, 3: W, 4: N, 5: N, 6: N, 7: N, 8: W, 9: REF, 10: [1, 0, 0, 2]}
    out, info = f(track_team, votes)
    assert out[7] == 1            # equipe corrigee
    assert out[8] == 0            # piste sans equipe : equipe trouvee
    assert out[9] is None         # arbitre ou gardien : sans equipe
    assert 10 not in out          # pas d'avis : rien ne change
    assert info == {"teams_split_common": 7, "teams_split_changed": 2, "teams_split_other": 1}


def test_split_teams_flipped_groups_and_too_few():
    f = _load("apply_split_teams")["apply_split_teams"]
    track_team = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0}
    votes = {1: W, 2: W, 3: W, 4: N, 5: N, 6: N, 7: W}
    out, _ = f(track_team, votes)
    assert out[7] == 1 and all(out[k] == track_team[k] for k in track_team)
    few = {1: 0, 2: 1}
    assert f(few, {1: N, 2: W})[0] == few          # trop peu de pistes communes


def test_stitch_never_links_two_teams():
    ns = _load("stitch_tracks", "_team_feat")
    col = np.array([150, 128, 128, 40], np.float32)
    placed = [(0.0, [(1, 10.0, 10.0, False, col)]), (0.5, [(1, 10.5, 10.0, False, col)]),
              (2.0, [(2, 11.0, 10.0, False, col)]), (2.5, [(2, 11.5, 10.0, False, col)])]
    cal = [True] * 4
    out, info = ns["stitch_tracks"](placed, cal)
    assert info["after"] == 1                                   # sans equipe connue : recolle
    out, info = ns["stitch_tracks"](placed, cal, team_of={1: 0, 2: 1})
    assert info["after"] == 2                                   # equipes differentes : pas de recollage
    out, info = ns["stitch_tracks"](placed, cal, team_of={1: 0, 2: 0})
    assert info["after"] == 1
    out, info = ns["stitch_tracks"](placed, cal, team_of={1: 0, 2: teamsplit.OTHER})
    assert info["after"] == 2
    out, info = ns["stitch_tracks"](placed, cal, team_of={1: 0})
    assert info["after"] == 1                                   # une seule equipe connue : recolle
