"""Coupure des pistes quand le maillot change durablement.

Quand deux joueurs d'equipes opposees se croisent, le suiveur echange parfois
leurs identifiants : une meme piste suit alors un joueur en blanc, puis un
joueur en fonce. L'equipe de la piste (vote sur toute sa duree) devient fausse
pour une partie du temps. Ici on decrit le maillot de chaque observation par la
repartition de ses couleurs (haut du corps et short, pelouse retiree), on
regroupe ces descriptions en deux equipes, et on coupe une piste la ou elle
passe d'une periode stable d'une equipe a une periode stable de l'autre. Le
recollage relie ensuite les morceaux d'un meme joueur.
Bibliotheques legeres seulement (numpy, opencv) : testable sans le modele.
"""
import cv2
import numpy as np

MIN_HEIGHT = 0.05        # cadre plus petit que 5 % de la hauteur de l'image : couleur non fiable
MARGIN = 0.15            # observation a egale distance des deux equipes : ignoree
WINDOW_S = 1.5           # duree d'une periode « stable »
PURITY = 0.8             # part minimale d'une meme equipe dans la periode
MIN_FILL = 0.5           # part minimale d'observations exploitables dans la periode
MIN_SEPARATION = 0.25    # equipes trop proches (maillots semblables) : on ne coupe rien
MIN_OBS = 200            # trop peu d'observations pour reperer deux equipes : on ne coupe rien


def shirt_hist(frame, box, grass_hue_min=34):
    """Repartition des couleurs du joueur (racine d'histogramme Lab, 60 valeurs),
    ou None si le cadre est trop petit ou presque entierement fait de pelouse."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 5:
        return None
    crop = frame[max(0, y1 + int(h * 0.15)):max(0, y1 + int(h * 0.75)),
                 max(0, x1 + int(w * 0.25)):max(x2 - int(w * 0.25), x1 + int(w * 0.25) + 1)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    grass = (hsv[:, 0] >= grass_hue_min) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 50) & (hsv[:, 2] > 30)
    keep = lab[~grass]
    if len(keep) < max(8, 0.3 * len(lab)):
        return None
    hist, _ = np.histogramdd(keep.astype(np.float32), bins=(5, 3, 4), range=((0, 256), (96, 160), (80, 160)))
    hist = hist.ravel()
    total = hist.sum()
    if total <= 0:
        return None
    return np.sqrt(hist / total).astype(np.float32)


def team_centres(feats):
    """Deux centres d'equipe (k-moyennes), ou None si les donnees ne s'y pretent pas."""
    if len(feats) < MIN_OBS:
        return None
    F = np.asarray(feats, np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.setRNGSeed(0)
    _, _, cen = cv2.kmeans(F, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    if float(np.linalg.norm(cen[0] - cen[1])) < MIN_SEPARATION:
        return None
    return cen


def labels(feats, cen, margin=MARGIN):
    """0 / 1 = equipe la plus proche ; -1 = pas de mesure, mesure ambigue ou
    couleur loin des deux equipes (arbitre, gardien)."""
    sep = float(np.linalg.norm(cen[0] - cen[1]))
    out = []
    for f in feats:
        if f is None:
            out.append(-1)
            continue
        d0, d1 = float(np.linalg.norm(f - cen[0])), float(np.linalg.norm(f - cen[1]))
        out.append(-1 if abs(d0 - d1) < margin * sep or min(d0, d1) > sep else int(d1 < d0))
    return out


def split_points(times, labs, window_s=WINDOW_S, purity=PURITY, min_fill=MIN_FILL):
    """Instants ou couper une piste : passage d'une periode stable d'une equipe
    a une periode stable de l'autre. times croissants (s), labs dans {0, 1, -1}."""
    t = np.asarray(times, float)
    lab = np.asarray(labs)
    n = len(t)
    if n < 4:
        return []
    dt = float(np.median(np.diff(t)))
    need = max(3, int(round(min_fill * window_s / max(dt, 1e-6))))
    state, cuts, last_i, j0 = None, [], {}, 0
    for i in range(n):                       # periode [t_i - window_s, t_i]
        while t[i] - t[j0] > window_s:
            j0 += 1
        known = lab[j0:i + 1]
        known = known[known >= 0]
        if len(known) < need:
            continue
        share = float(known.mean())
        cur = 1 if share >= purity else (0 if share <= 1 - purity else None)
        if cur is None:
            continue
        if state is not None and cur != state:
            # coupure a la premiere observation de la nouvelle equipe apres la derniere de l'ancienne
            a = last_i.get(state, j0)
            c = next((m for m in range(a + 1, i + 1) if lab[m] == cur), j0)
            cuts.append(float(t[c]))
        state = cur
        last_i[cur] = max((m for m in range(j0, i + 1) if lab[m] == cur), default=i)
    return cuts


def find_cuts(obs, frame_h):
    """obs : {piste: [(t, description ou None, hauteur du cadre en pixels), ...]}.
    Renvoie {piste: [instants de coupure]} (seulement les pistes a couper)."""
    hmin = MIN_HEIGHT * float(frame_h)
    feats = [f for v in obs.values() for _, f, h in v if f is not None and h >= hmin]
    cen = team_centres(feats)
    if cen is None:
        return {}
    out = {}
    for tid, v in obs.items():
        if len(v) < 4:
            continue
        v = sorted(v, key=lambda x: x[0])
        labs = [lb if h >= hmin else -1 for lb, (_, f, h) in zip(labels([f for _, f, _ in v], cen), v)]
        cuts = split_points([x[0] for x in v], labs)
        if cuts:
            out[tid] = cuts
    return out


def apply_cuts(raw, cuts, first_new_id):
    """Renumerote les morceaux. raw : [(t, [(piste, ...), ...]), ...]. Le premier
    morceau garde l'identifiant d'origine ; les suivants en recoivent un nouveau.
    Renvoie (raw renumerote, {piste d'origine: [nouveaux identifiants]})."""
    if not cuts:
        return raw, {}
    ids, nxt = {}, int(first_new_id)
    children = {}
    out = []
    for t, pts in raw:
        new_pts = []
        for p in pts:
            tid = p[0]
            c = cuts.get(tid)
            if c:
                seg = sum(1 for x in c if t >= x - 0.02)    # t est arrondi au centieme
                if seg > 0:
                    key = (tid, seg)
                    if key not in ids:
                        ids[key] = nxt
                        children.setdefault(tid, []).append(nxt)
                        nxt += 1
                    p = (ids[key],) + tuple(p[1:])
            new_pts.append(p)
        out.append((t, new_pts))
    return out, children
