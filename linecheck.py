"""Ecart, en metres, entre les lignes du terrain dessinees par le calage et les
lignes blanches reellement vues dans l'image.

Pour chaque point pris le long des lignes du modele (un par metre), on regarde
l'image le long de la perpendiculaire a la ligne dessinee, sur +/- `reach_m`
metres : s'il y a un trait clair, sa distance au trait dessine est l'ecart en
ce point. Resultat : ecart median en metres et part des points ou un trait a
ete trouve. Sur un trace periodique (lignes tous les 5 yards), l'ecart mesure
ne peut pas depasser la moitie du pas : un calage decale d'une ligne entiere
n'est pas vu par cette mesure.

Fonction pure (numpy, cv2), sans etat.
"""
import cv2
import numpy as np


def _project(H, P):
    q = np.column_stack([P, np.ones(len(P))]) @ np.asarray(H, float).T
    ok = q[:, 2] > 1e-9
    return q[:, :2] / np.where(ok, q[:, 2], 1.0)[:, None], ok


def line_offsets(img, H, polylines, reach_m=2.0, step_m=1.0, field=None, min_contrast=10.0):
    """Ecarts signes (metres) entre lignes dessinees et lignes vues.
    img : image BGR ; H : homographie terrain (metres) -> pixels de cette image ;
    polylines : lignes du modele en metres ; field : masque de pelouse (ou None).
    Renvoie (ecarts_m, n_points_testes)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    h, w = g.shape
    offs, tested = [], 0
    for pl in polylines:
        pl = np.asarray(pl, float)
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(2, int(np.hypot(*(b - a)) / step_m))
            d = (b - a) / np.hypot(*(b - a))
            nrm = np.array([-d[1], d[0]])
            P = a + (b - a) * (np.arange(n)[:, None] + 0.5) / n
            U, ok = _project(H, P)
            U1, ok1 = _project(H, P + nrm * 0.5)       # 0,5 m sur le cote : echelle et sens
            for k in range(n):
                if not (ok[k] and ok1[k]):
                    continue
                u = U[k]
                if not (8 <= u[0] < w - 8 and 8 <= u[1] < h - 8):
                    continue
                if field is not None and field[int(u[1]), int(u[0])] == 0:
                    continue
                v = (U1[k] - u) * 2.0                   # pixels pour 1 m, perpendiculairement
                px_m = float(np.hypot(*v))
                if px_m < 1.5:                          # trop loin : 1 m fait moins de 1,5 px
                    continue
                tested += 1
                ts = np.arange(-reach_m, reach_m + 1e-6, max(0.5 / px_m, 0.02))
                xs, ys = u[0] + ts * v[0], u[1] + ts * v[1]
                inside = (xs >= 1) & (xs < w - 2) & (ys >= 1) & (ys < h - 2)
                if inside.sum() < len(ts) * 0.8:
                    continue
                prof = cv2.remap(g, xs.astype(np.float32)[None], ys.astype(np.float32)[None],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                base = float(np.median(prof))
                i = int(np.argmax(prof))
                if prof[i] - base < min_contrast:
                    continue
                wgt = np.clip(prof - base - 0.5 * (prof[i] - base), 0, None)
                near = np.abs(ts - ts[i]) <= 0.6       # on ne moyenne que le trait trouve
                wgt = wgt * near
                offs.append(float((wgt * ts).sum() / wgt.sum()))
    return np.array(offs), tested


def calibration_error(img, H, polylines, reach_m=2.0, field=None):
    """Resume : ecart median absolu (m), ecart median signe (m), part des points
    ou un trait a ete trouve, nombre de points. None si trop peu de points."""
    offs, tested = line_offsets(img, H, polylines, reach_m=reach_m, field=field)
    if tested < 30 or len(offs) < 20:
        return None
    return {"median_abs_m": round(float(np.median(np.abs(offs))), 2),
            "median_m": round(float(np.median(offs)), 2),
            "p90_abs_m": round(float(np.percentile(np.abs(offs), 90)), 2),
            "found_share": round(len(offs) / tested, 2), "points": int(tested)}
