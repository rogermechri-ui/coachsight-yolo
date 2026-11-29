"""Coupure des pistes quand le maillot change durablement."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teamsplit  # noqa: E402


def _player(color, size=(120, 50), shorts=None):
    """Joueur uni sur pelouse verte : image BGR et cadre."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = (40, 150, 40)                     # pelouse
    x1, y1 = 70, 40
    img[y1:y1 + size[0], x1:x1 + size[1]] = color
    if shorts is not None:                     # short : moitie basse du joueur
        img[y1 + size[0] // 2:y1 + size[0], x1:x1 + size[1]] = shorts
    return img, [x1, y1, x1 + size[1], y1 + size[0]]


WHITE, NAVY, ORANGE = (240, 240, 240), (60, 30, 20), (0, 120, 255)


def test_shirt_hist_separates_kits_and_ignores_grass():
    a = teamsplit.shirt_hist(*_player(WHITE))
    b = teamsplit.shirt_hist(*_player(NAVY))
    assert a is not None and b is not None
    assert abs(float((a ** 2).sum()) - 1.0) < 1e-5
    assert np.linalg.norm(a - b) > 1.0
    grass_only = np.zeros((200, 200, 3), np.uint8)
    grass_only[:] = (40, 150, 40)
    assert teamsplit.shirt_hist(grass_only, [70, 40, 120, 160]) is None
    assert teamsplit.shirt_hist(*_player(WHITE, size=(8, 4))) is None


def test_split_points_needs_two_stable_periods():
    t = [i / 6 for i in range(60)]
    assert teamsplit.split_points(t, [0] * 60) == []
    labs = [0] * 30 + [1] * 30
    cuts = teamsplit.split_points(t, labs)
    assert len(cuts) == 1 and abs(cuts[0] - 5.0) < 0.01
    # bruit : quelques observations isolees de l'autre equipe ne coupent pas
    noisy = [0] * 60
    for i in (10, 11, 25, 40):
        noisy[i] = 1
    assert teamsplit.split_points(t, noisy) == []
    # aller-retour durable : deux coupures
    back = [0] * 20 + [1] * 20 + [0] * 20
    assert len(teamsplit.split_points(t, back)) == 2
    # mesures absentes ou ambigues : pas de coupure
    assert teamsplit.split_points(t, [0] * 20 + [-1] * 40) == []


def _obs(seq, fps=6, h=100):
    black = (25, 25, 25)                       # les deux equipes ont le meme short
    feats = {"W": teamsplit.shirt_hist(*_player(WHITE, shorts=black)),
             "N": teamsplit.shirt_hist(*_player(NAVY, shorts=black)),
             "O": teamsplit.shirt_hist(*_player(ORANGE, shorts=(0, 200, 255)))}
    return [(i / fps, feats[c], h) for i, c in enumerate(seq)]


def test_find_cuts_on_swapped_track_only():
    obs = {1: _obs("W" * 120), 2: _obs("N" * 120), 3: _obs("W" * 60 + "N" * 60),
           4: _obs("O" * 20)}                  # 4 = arbitre : couleur loin des deux equipes
    cuts = teamsplit.find_cuts(obs, 1080)
    assert set(cuts) == {3}
    assert len(cuts[3]) == 1 and abs(cuts[3][0] - 10.0) < 0.2


def test_find_cuts_ignores_small_boxes_and_similar_kits():
    small = {1: _obs("W" * 120), 2: _obs("N" * 120), 3: _obs("W" * 60 + "N" * 60, h=30)}
    assert teamsplit.find_cuts(small, 1080) == {}
    same = {1: _obs("W" * 150), 2: _obs("W" * 150)}
    assert teamsplit.find_cuts(same, 1080) == {}
    assert teamsplit.find_cuts({1: _obs("W" * 20 + "N" * 20)}, 1080) == {}      # trop peu d'observations


def test_apply_cuts_renumbers_later_segments():
    raw = [(float(t), [(3, "a"), (7, "b"), (-1, "ballon")]) for t in range(10)]
    out, children = teamsplit.apply_cuts(raw, {3: [4.0, 8.0]}, 1000)
    ids = [pts[0][0] for _, pts in out]
    assert ids == [3, 3, 3, 3, 1000, 1000, 1000, 1000, 1001, 1001]
    assert children == {3: [1000, 1001]}
    assert all(pts[1] == (7, "b") and pts[2] == (-1, "ballon") for _, pts in out)
    assert teamsplit.apply_cuts(raw, {}, 1000) == (raw, {})
    # un instant arrondi au centieme reste du bon cote de la coupure
    out2, _ = teamsplit.apply_cuts([(1320.08, [(3, "a")])], {3: [1320.0833]}, 1000)
    assert out2[0][1][0][0] == 1000


def test_vote_team():
    assert teamsplit.vote_team([20, 1, 0, 22]) == 0
    assert teamsplit.vote_team([1, 20, 0, 22]) == 1
    assert teamsplit.vote_team([2, 0, 18, 20]) == teamsplit.OTHER      # arbitre, gardien
    assert teamsplit.vote_team([10, 9, 0, 20]) is None                 # pas de majorite nette
    assert teamsplit.vote_team([3, 0, 0, 20]) is None                  # trop peu de vues nettes
    assert teamsplit.vote_team([8, 1, 0, 20]) == 0                     # peu de vues nettes mais d'accord
    assert teamsplit.vote_team([2, 0, 0, 3]) is None                   # trop peu de vues
    assert teamsplit.vote_team(None) is None


def test_analyse_votes_per_segment():
    obs = {1: _obs("W" * 120), 2: _obs("N" * 120), 3: _obs("W" * 60 + "N" * 60), 4: _obs("O" * 20)}
    cuts, votes = teamsplit.analyse(obs, 1080, 1000)
    assert set(cuts) == {3} and teamsplit.segment_ids(cuts, 1000) == {(3, 1): 1000}
    t1, t2 = teamsplit.vote_team(votes[1]), teamsplit.vote_team(votes[2])
    assert {t1, t2} == {0, 1}
    assert teamsplit.vote_team(votes[3]) == t1 and teamsplit.vote_team(votes[1000]) == t2
    assert teamsplit.vote_team(votes[4]) == teamsplit.OTHER
    assert teamsplit.analyse(obs, 1080)[1] == {}


def test_split_between_referee_and_player():
    t = [i / 6 for i in range(60)]
    cuts = teamsplit.split_points(t, [2] * 30 + [1] * 30)
    assert len(cuts) == 1 and abs(cuts[0] - 5.0) < 0.01
    assert teamsplit.split_points(t, [2] * 60) == []
    obs = {1: _obs("W" * 120), 2: _obs("N" * 120), 3: _obs("O" * 30 + "N" * 60), 4: _obs("W" * 120), 5: _obs("N" * 120)}
    cuts, votes = teamsplit.analyse(obs, 1080, 1000)
    assert set(cuts) == {3} and abs(cuts[3][0] - 5.0) < 0.2
    assert teamsplit.vote_team(votes[3]) == teamsplit.OTHER
    assert teamsplit.vote_team(votes[1000]) == teamsplit.vote_team(votes[2])
