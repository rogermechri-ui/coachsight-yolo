"""Terrain partage (traces de football americain), masque de pelouse et reglage force."""
import ast
import json
import os

import cv2
import numpy as np

import pitch_track as pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_football_lines_are_centred_and_five_yards_apart():
    L, W = 109.73, 53.3
    polys = pt.football_polylines(L, W)
    yard_lines = [p for p in polys if abs(p[0][0] - p[1][0]) < 1e-9 and abs(p[0][0] - L / 2) <= 50 * pt.YARD + 1e-6]
    xs = sorted(p[0][0] for p in yard_lines)
    assert len(xs) == 21 and abs(xs[10] - L / 2) < 1e-9
    assert np.allclose(np.diff(xs), 5 * pt.YARD)
    assert all(abs(abs(p[0][1] - W / 2) - pt.FOOTBALL_HALF_W) < 1e-9 for p in yard_lines)


def test_default_markings_keep_the_soccer_model():
    import pitch_fit as pf
    assert pt.field_polylines(105, 68) == pf.pitch_polylines(105, 68)
    assert pt.field_polylines(105, 68, "unknown") == pf.pitch_polylines(105, 68)
    m = pt.PitchModel(105, 68, "american_football")
    assert m.samples.shape[1] == 3 and len(m.dense) == len(pt.football_polylines(105, 68))


def _green(h, w):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = cv2.cvtColor(np.uint8([[[45, 150, 110]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return img


def test_field_mask_keeps_original_method_when_bottom_is_grass():
    img = _green(360, 640)
    img[:60] = (40, 40, 40)                       # tribunes en haut
    assert np.array_equal(pt.field_mask(img), pt._field_mask_bottom(img))
    assert (pt.field_mask(img) > 0).mean() > 0.7


def test_field_mask_survives_non_grass_at_the_bottom():
    img = _green(360, 640)
    img[:60] = (40, 40, 40)
    img[290:] = (60, 60, 70)                      # bancs, grillage, public en bas
    assert (pt._field_mask_bottom(img) > 0).mean() < 0.25
    f = pt.field_mask(img)
    assert 0.55 < (f > 0).mean() < 0.7
    assert f[150, 320] == 255 and f[330, 320] == 0 and f[20, 320] == 0


def _override():
    src = open(os.path.join(ROOT, "handler.py")).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "pitch_override")
    ns = {"json": json, "PITCH_OVERRIDE": ""}
    exec(compile(ast.Module([fn], []), "handler.py", "exec"), ns)
    return ns["pitch_override"]


def test_pitch_override_matches_on_url_only():
    f = _override()
    raw = json.dumps([{"url_contains": "abc-123", "length": 109.73, "camera": [55, 80, 8],
                       "markings": "american_football", "other": 1}])
    assert f("https://x/match-videos/u/abc-123/v.mp4", raw) == {
        "length": 109.73, "camera": [55, 80, 8], "markings": "american_football"}
    assert f("https://x/match-videos/u/zzz/v.mp4", raw) == {}
    assert f("https://x/abc-123", "") == {} and f("https://x/abc-123", "not json") == {}
