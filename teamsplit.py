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
    # couleurs vives hors de la plage (orange, rouge, jaune fluo) : rangees dans la case du bord
    keep = np.clip(keep.astype(np.float32), (0, 96, 80), (255, 159.9, 159.9))
    hist, _ = np.histogramdd(keep, bins=(5, 3, 4), range=((0, 256), (96, 160), (80, 160)))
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


def label_codes(feats, cen, margin=MARGIN):
    """0 / 1 = equipe la plus proche ; -1 = pas de mesure ou mesure ambigue ;
    -2 = couleur loin des deux equipes (arbitre, gardien)."""
    sep = float(np.linalg.norm(cen[0] - cen[1]))
    out = []
    for f in feats:
        if f is None:
            out.append(-1)
            continue
        d0, d1 = float(np.linalg.norm(f - cen[0])), float(np.linalg.norm(f - cen[1]))
        if min(d0, d1) > sep:
            out.append(-2)
        else:
            out.append(-1 if abs(d0 - d1) < margin * sep else int(d1 < d0))
    return out


def labels(feats, cen, margin=MARGIN):
    """0 / 1 = equipe la plus proche ; -1 = observation a ignorer."""
    return [c if c >= 0 else -1 for c in label_codes(feats, cen, margin)]


def split_points(times, labs, window_s=WINDOW_S, purity=PURITY, min_fill=MIN_FILL):
    """Instants ou couper une piste : passage d'une periode stable d'une couleur
    a une periode stable d'une autre. times croissants (s) ; labs : 0 / 1 = equipe,
    2 = autre couleur (arbitre, gardien), -1 = observation a ignorer."""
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
        cur = None
        for cls in (0, 1, 2):
            if float((known == cls).mean()) >= purity:
                cur = cls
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


def segment_ids(cuts, first_new_id):
    """Identifiant de chaque morceau : {(piste, rang du morceau >= 1): identifiant}."""
    ids, nxt = {}, int(first_new_id)
    for tid in sorted(cuts):
        for seg in range(1, len(cuts[tid]) + 1):
            ids[(tid, seg)] = nxt
            nxt += 1
    return ids


def _segment(cut_times, t):
    return sum(1 for x in cut_times if t >= x - 0.02)       # t peut etre arrondi au centieme


def analyse(obs, frame_h, first_new_id=None):
    """obs : {piste: [(t, description ou None, hauteur du cadre en pixels), ...]}.
    Renvoie (coupures, votes) :
    - coupures : {piste: [instants de coupure]} (seulement les pistes a couper) ;
    - votes : {identifiant du morceau: [vues equipe 0, vues equipe 1, vues d'une
      autre couleur, vues exploitables]} (vide si first_new_id est None)."""
    hmin = MIN_HEIGHT * float(frame_h)
    feats = [f for v in obs.values() for _, f, h in v if f is not None and h >= hmin]
    cen = team_centres(feats)
    if cen is None:
        return {}, {}
    cuts, coded = {}, {}
    for tid, v in obs.items():
        v = sorted(v, key=lambda x: x[0])
        codes = [c if h >= hmin else -1 for c, (_, f, h) in zip(label_codes([f for _, f, _ in v], cen), v)]
        coded[tid] = (v, codes)
        if len(v) < 4:
            continue
        # autre couleur (-2) : classe 2, pour couper aussi arbitre <-> joueur
        c = split_points([x[0] for x in v], [2 if x == -2 else x for x in codes])
        if c:
            cuts[tid] = c
    votes = {}
    if first_new_id is not None:
        ids = segment_ids(cuts, first_new_id)
        for tid, (v, codes) in coded.items():
            ct = cuts.get(tid, [])
            for (t, f, h), c in zip(v, codes):
                seg = _segment(ct, t) if ct else 0
                w = votes.setdefault(tid if seg == 0 else ids[(tid, seg)], [0, 0, 0, 0])
                if f is not None and h >= hmin:
                    w[3] += 1
                    if c >= 0:
                        w[c] += 1
                    elif c == -2:
                        w[2] += 1
    return cuts, votes


def find_cuts(obs, frame_h):
    """{piste: [instants de coupure]} (seulement les pistes a couper)."""
    return analyse(obs, frame_h)[0]


OTHER = "other"          # couleur loin des deux equipes : arbitre, gardien


def vote_team(v, min_obs=4, far_share=0.6, fill=0.3, majority=0.7):
    """Equipe d'une piste d'apres ses votes [n0, n1, autre, exploitables] :
    0 ou 1, OTHER (arbitre, gardien), ou None (pas d'avis)."""
    if not v or v[3] < min_obs:
        return None
    if v[2] >= far_share * v[3]:
        return OTHER
    n = v[0] + v[1]
    if n >= max(min_obs, fill * v[3]) and max(v[0], v[1]) >= majority * n:
        return int(v[1] > v[0])
    return None


def apply_cuts(raw, cuts, first_new_id):
    """Renumerote les morceaux. raw : [(t, [(piste, ...), ...]), ...]. Le premier
    morceau garde l'identifiant d'origine ; les suivants en recoivent un nouveau.
    Renvoie (raw renumerote, {piste d'origine: [nouveaux identifiants]})."""
    if not cuts:
        return raw, {}
    ids = segment_ids(cuts, first_new_id)
    children = {}
    out = []
    for t, pts in raw:
        new_pts = []
        for p in pts:
            tid = p[0]
            c = cuts.get(tid)
            if c:
                seg = _segment(c, t)
                if seg > 0:
                    new = ids[(tid, seg)]
                    if new not in children.setdefault(tid, []):
                        children[tid].append(new)
                    p = (new,) + tuple(p[1:])
            new_pts.append(p)
        out.append((t, new_pts))
    return out, children
