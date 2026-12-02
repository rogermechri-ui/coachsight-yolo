"""Option frames_only : images pour l'IA, sans suivi des joueurs."""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "handler.py")).read()


def _load():
    tree = ast.parse(SRC)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "frames_only_result")
    ns = {}
    exec(compile(ast.Module([fn], []), "handler.py", "exec"), ns)
    return ns["frames_only_result"]


def test_result_has_same_keys_as_full_analysis_and_empty_tracking():
    f = _load()
    zip_info = {"uploaded": True, "count": 120}
    r = f(105.0, 68.0, zip_info, [(0.0, 600.0)], {"frames_s": 12.3})
    for key in ("simulated", "pitch", "tracks", "frames", "frames_zip", "frames_dense_zip", "hot_windows",
                "team_colors", "play_windows", "ball_sightings", "pitch_calibration", "tactical",
                "ball_frames", "total_frames", "timings"):
        assert key in r
    assert r["frames_only"] is True
    assert r["frames_zip"] is zip_info
    assert r["tracks"] == [] and r["frames"] == [] and r["total_frames"] == 0
    assert r["frames_dense_zip"]["uploaded"] is False
    assert r["timings"]["frames_only"] is True and r["timings"]["frames_s"] == 12.3


def test_frames_only_stops_before_tracking():
    body = SRC[SRC.index("def process(inp):"):]
    i_opt = body.index('if inp.get("frames_only"):')
    assert body.index("collect_frames(") < i_opt < body.index("track(tmp or url")
