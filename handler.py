"""CoachSight AI - moteur de detection YOLO pour RunPod Serverless.
Recoit la video d'un match, detecte joueurs et ballon, lit les numeros de
maillot quand ils sont visibles et renvoie le tout a l'application
(callback_url)."""
import io
import json
import os
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import runpod
from ultralytics import YOLO

import pitch_fit
import pitch_track
import actors
import annotation
import calibcheck
import coachteams
import pitchmask
import teamsplit
import ball as ballmod   # 'ball' est deja une variable locale du suivi
import hot
from safe import scrub, check_inputs, check_url, ffmpeg_protocols, max_video_bytes, check_size

try:
    import pytesseract
except Exception:  # OCR indisponible : le suivi continue sans numeros
    pytesseract = None

MODEL = YOLO(os.environ.get("YOLO_MODEL", "yolov8m.pt"))
# Detecteur CoachSight a 3 classes (joueur, gardien, arbitre), utilise UNIQUEMENT pour
# pre-annoter les lots d'annotation. Present seulement dans l'image du moteur de test ;
# ANNOTATION_MODEL=off le desactive. Le suivi et l'analyse gardent MODEL.
_ANN_PATH = os.environ.get("ANNOTATION_MODEL", "/app/models/coachsight-detecteur-v2.pt")
ANNOTATION_MODEL = YOLO(_ANN_PATH) if _ANN_PATH != "off" and os.path.exists(_ANN_PATH) else None
# Detecteur CoachSight v2 pour SUIVRE les personnes (a la place de yolov8m, moins bon :
# mAP50 « personne » 0,98 contre 0,83 sur un match jamais vu). Desactive par defaut :
# TRACK_DETECTOR=/app/models/coachsight-detecteur-v2.pt l'active. Le ballon reste detecte
# par MODEL (yolov8m, classe 32) ; joueur, gardien et arbitre sont suivis comme personnes.
_TRK_PATH = os.environ.get("TRACK_DETECTOR", "off")
PERSON_MODEL = YOLO(_TRK_PATH) if _TRK_PATH != "off" and os.path.exists(_TRK_PATH) else None
PITCH_L, PITCH_W = 105.0, 68.0
SAMPLE_FPS = float(os.environ.get("SAMPLE_FPS", "2"))
READ_NUMBERS = os.environ.get("READ_NUMBERS", "0") != "0"
# Lire les numeros une image sur N : suffisant pour un vote majoritaire
# fiable par piste, sans exploser la duree du traitement.
OCR_EVERY_N = int(os.environ.get("OCR_EVERY_N", "5"))
# Images envoyees a l'application pour construire stats et rapport cote
# serveur (le navigateur du coach n'a plus a relire la video).
FRAMES_EVERY_S = float(os.environ.get("FRAMES_EVERY_S", "12"))
FRAMES_WIDTH = int(os.environ.get("FRAMES_WIDTH", "960"))
FRAMES_QUALITY = int(os.environ.get("FRAMES_QUALITY", "70"))
# Nombre de lectures video en parallele pour extraire ces images.
FRAMES_WORKERS = int(os.environ.get("FRAMES_WORKERS", str(min(6, os.cpu_count() or 1))))
# Lecture continue de la video pendant le tracking (plus rapide que de
# "sauter" a chaque image). Mettre SEQUENTIAL_READ=0 pour revenir a l'ancien mode.
SEQUENTIAL_READ = os.environ.get("SEQUENTIAL_READ", "1") != "0"
# Lire la video directement depuis son lien (seul le segment demande est
# telecharge) au lieu de copier tout le fichier. STREAM_VIDEO=0 = ancien mode.
STREAM_VIDEO = os.environ.get("STREAM_VIDEO", "0") != "0"
# Reconnexion automatique si le flux video est coupe en cours de lecture.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "reconnect;1|reconnect_streamed;1|reconnect_on_network_error;1|reconnect_delay_max;10")
# Calage du terrain image par image (camera Veo fixe, voir pitch_track.py).
# Position de la camera par defaut "x,y,z" en metres (sinon envoyee par
# l'application dans pitch.camera) ; vide = pas de calage automatique.
PITCH_CAMERA = os.environ.get("PITCH_CAMERA", "").strip().lower()   # "Auto" = "auto"
# Mouvement de la camera suivi plusieurs fois par seconde (panoramiques rapides).
MOTION_FPS = float(os.environ.get("MOTION_FPS", "6"))
# Processus de calage en parallele (tranches du match).
PITCH_PROCS = int(os.environ.get("PITCH_PROCS", str(max(1, min(6, (os.cpu_count() or 2) - 1)))))
# Recalage fin sur les lignes une image analysee sur N (les autres : mouvement seul).
PITCH_FULL_EVERY = int(os.environ.get("PITCH_FULL_EVERY", "2"))
# Detection : on retire les bandes noires des videos Veo (image 16:9 dans un
# cadre 21:9) et on analyse a une taille suffisante pour voir les joueurs
# lointains (640 = taille par defaut de YOLO : la moitie des joueurs echappent).
CROP_BARS = os.environ.get("CROP_BARS", "1") != "0"
YOLO_IMGSZ = int(os.environ.get("YOLO_IMGSZ", "1280"))
# Hauteur minimale (pixels) d'un joueur pour tenter de lire son numero.
# En dessous (cas des videos panoramiques), les chiffres sont illisibles et
# la lecture ne fait que ralentir l'analyse.
OCR_MIN_HEIGHT = int(os.environ.get("OCR_MIN_HEIGHT", "90"))
# Suivi des joueurs, version 2 (audit du 10/10 : un joueur etait "perdu" au bout
# de 2 s en mediane et les equipes derivaient au fil du match, sur tous les matchs).
#  - suivi dans l'image (BoT-SORT : compensation du mouvement de la camera +
#    apparence), independant du calage du terrain ;
#  - images analysees plus souvent pour le suivi (TRACK_FPS), resultats toujours
#    rendus a 2 images/s ;
#  - recollage des morceaux de piste d'un meme joueur (position, delai, couleur) ;
#  - equipes par tranches de temps (soleil / ombre), avec la clarte du maillot
#    mesuree par rapport a la pelouse autour du joueur.
# TRACKER=v1 revient a l'ancien suivi (plus proche voisin sur le terrain, 2 i/s).
TRACKER = os.environ.get("TRACKER", "v2").strip().lower()
TRACK_FPS = float(os.environ.get("TRACK_FPS", "6"))
TRACKER_BASE_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "botsort_coachsight.yaml")
# Memoire d'une piste perdue, en secondes. Le reglage du suiveur compte en
# images : il est recalcule d'apres TRACK_FPS pour rester a la meme duree
# (10 s = 60 images a 6 i/s, 120 images a 12 i/s).
TRACK_BUFFER_S = float(os.environ.get("TRACK_BUFFER_S", "10"))


def tracker_config(base, fps, buffer_s, out_dir=None):
    """Chemin du reglage du suiveur avec track_buffer = buffer_s * fps images.
    Rend `base` tel quel si la valeur est deja la bonne ou si la ligne manque."""
    import re
    frames = max(1, int(round(buffer_s * fps)))
    with open(base) as f:
        text = f.read()
    m = re.search(r"^track_buffer:\s*(\d+)", text, flags=re.M)
    if not m or int(m.group(1)) == frames:
        return base
    text = text[:m.start()] + "track_buffer: %d" % frames + text[m.end():]
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="botsort_", dir=out_dir)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


TRACKER_CFG = tracker_config(TRACKER_BASE_CFG, TRACK_FPS, TRACK_BUFFER_S)
GMC_WIDTH = int(os.environ.get("GMC_WIDTH", "640"))       # largeur de travail de la compensation de mouvement
TRACK_STITCH_S = float(os.environ.get("TRACK_STITCH_S", "8"))       # trou maximal recolle
TRACK_STITCH_COLOR = float(os.environ.get("TRACK_STITCH_COLOR", "28"))
TEAM_WINDOW_S = float(os.environ.get("TEAM_WINDOW_S", "300"))      # tranche de temps des equipes
# Teinte de pelouse (OpenCV, 0..180) : a partir de 34 et non 30, sinon le jaune
# vif des arbitres et des chasubles etait pris pour de la pelouse et ignore.
GRASS_HUE_MIN = int(os.environ.get("GRASS_HUE_MIN", "34"))
# Ecart de teinte maximal (Lab a,b) pour appartenir a une equipe : au-dela,
# arbitre / gardien / chasuble (sans equipe). Plafonne : la limite adaptative
# (3 x mediane) laissait parfois passer l'arbitre (verification du 11/10).
TEAM_HUE_MAX = float(os.environ.get("TEAM_HUE_MAX", "30"))
# Personnes hors du jeu (bancs, remplacants, staff, public, arbitres assistants) :
# pistes qui restent le long ou au-dela d'une ligne du terrain.
OFF_PITCH_DEPTH_M = float(os.environ.get("OFF_PITCH_DEPTH_M", "3"))
# Marge hors des lignes avant d'ecarter une personne (m) ; plus large du cote
# de la camera (touche la plus proche, y > largeur), ou le calage deborde.
PITCH_MARGIN_M = float(os.environ.get("PITCH_MARGIN_M", "2"))
PITCH_NEAR_MARGIN_M = float(os.environ.get("PITCH_NEAR_MARGIN_M", "4"))
# Personnes immobiles (bancs, public, staff) reperees dans l'image, sans calage :
# le mouvement de la camera est retire, puis on mesure la vitesse propre de
# chaque piste en hauteurs de personne par seconde (1 hauteur ~ 1,8 m). Une piste
# d'au moins STATIC_MIN_S secondes dont 75 % des vitesses sont sous STATIC_SPEED
# est retiree. 0 = desactive.
STATIC_MIN_S = float(os.environ.get("STATIC_MIN_S", "20"))
STATIC_SPEED = float(os.environ.get("STATIC_SPEED", "0.25"))
# Pelouse visible : une piste dont les pieds sont rarement sur la pelouse (public,
# banc, staff) est retiree. 0 = desactive.
GRASS_FILTER = os.environ.get("GRASS_FILTER", "1") != "0"
# Coupure des pistes quand le maillot change durablement (echange de deux
# joueurs d'equipes opposees a un croisement) ; couleur mesuree TEAM_SPLIT_FPS fois par seconde.
TEAM_SPLIT = os.environ.get("TEAM_SPLIT", "1") != "0"
TEAM_SPLIT_FPS = float(os.environ.get("TEAM_SPLIT_FPS", "6"))
TEAM_SPLIT_ID_BASE = 500000000     # identifiants des morceaux crees par la coupure
# La meme mesure de couleur sert au recollage (pas de recollage entre deux
# equipes) et a l'equipe de chaque piste (elle prime sur l'ancienne mesure).
TEAM_FROM_SPLIT = os.environ.get("TEAM_FROM_SPLIT", "1") != "0"
# Equipes a partir des couleurs de maillot saisies par le coach. 0 = desactive.
COACH_COLOR_TEAMS = os.environ.get("COACH_COLOR_TEAMS", "1") != "0"
# Calage qui saute d'une image a l'autre (camera qui suit le jeu) : image declaree
# non calee quand la vitesse mediane des joueurs depasse CALIB_JUMP_MS (m/s).
# CALIB_JUMP_CHECK=0 = desactive.
CALIB_JUMP_CHECK = os.environ.get("CALIB_JUMP_CHECK", "1") != "0"
# Calage invraisemblable sur une image (voir calibcheck.calibration_plausible).
# CALIB_VIEW_CHECK=0 = desactive.
CALIB_VIEW_CHECK = os.environ.get("CALIB_VIEW_CHECK", "1") != "0"
CALIB_JUMP_MS = float(os.environ.get("CALIB_JUMP_MS", str(calibcheck.MAX_SPEED_MS)))


def shirt_color(frame, box):
    """Couleur du maillot : centre du torse, en ignorant la pelouse (verte)
    qui entoure les petits joueurs sur une video panoramique."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    cx1, cx2 = x1 + int(w * 0.25), x2 - int(w * 0.25)
    crop = frame[max(y1 + int(h * 0.18), 0):y1 + int(h * 0.48), max(cx1, 0):max(cx2, cx1 + 1)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= GRASS_HUE_MIN) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 50) & (hsv[:, 2] > 30)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = lab[~grass]
    if len(keep) < max(4, 0.15 * len(lab)):
        return None   # presque tout est de la pelouse : mesure non fiable
    # Clarte : 90e centile plutot que la mediane. Un joueur lointain en maillot
    # clair se melange aux panneaux sombres derriere lui ; sa mediane le classait
    # dans l'equipe en maillot fonce.
    light = float(np.percentile(keep[:, 0], 90))
    # 4e valeur : clarte du maillot moins celle de la pelouse autour du joueur.
    # Un maillot blanc a l'ombre reste plus clair que la pelouse a l'ombre : cette
    # difference change peu entre soleil et ombre (la clarte brute, beaucoup).
    gx1, gx2 = max(x1 - w, 0), max(x2 + w, 0)
    gy1, gy2 = max(y1 + h // 2, 0), max(y2 + h // 3, 0)
    ring = frame[gy1:gy2, gx1:gx2]
    rel = np.nan
    if ring.size:
        rh = cv2.cvtColor(ring, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        g = (rh[:, 0] >= GRASS_HUE_MIN) & (rh[:, 0] <= 90) & (rh[:, 1] > 50) & (rh[:, 2] > 30)
        if g.sum() >= 10:
            rl = cv2.cvtColor(ring, cv2.COLOR_BGR2LAB).reshape(-1, 3)[g, 0].astype(np.float32)
            rel = light - float(np.median(rl))
    return np.array([light, np.median(keep[:, 1]), np.median(keep[:, 2]), rel], dtype=np.float32)


def read_number(frame, box):
    """Tente de lire un numero de maillot (1 a 99) sur le torse ou le dos."""
    if pytesseract is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    # Trop petit pour etre lisible : on ne tente pas.
    if h < OCR_MIN_HEIGHT or w < 24:
        return None
    crop = frame[y1 + int(h * 0.10):y1 + int(h * 0.55), max(x1, 0):x2]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"
    for img in (binary, cv2.bitwise_not(binary)):
        try:
            txt = pytesseract.image_to_string(img, config=config).strip()
        except Exception:
            return None
        if txt.isdigit() and 1 <= int(txt) <= 99:
            return int(txt)
    return None


class FrameCollector:
    """Garde une petite image JPEG toutes les `every_s` secondes, puis les
    envoie en un seul zip (avec un index manifest.json) vers une URL signee."""

    def __init__(self, inp):
        self.url = inp.get("frames_upload_url")
        self.every = float(inp.get("frames_every_s", FRAMES_EVERY_S))
        self.width = int(inp.get("frames_width", FRAMES_WIDTH))
        self.quality = int(inp.get("frames_quality", FRAMES_QUALITY))
        self.buf = io.BytesIO()
        self.zip = zipfile.ZipFile(self.buf, "w", zipfile.ZIP_STORED)
        self.index = []
        self.last_t = None

    @property
    def enabled(self):
        return bool(self.url) and self.every > 0

    def maybe_add(self, t, frame):
        if not self.enabled or (self.last_t is not None and t - self.last_t < self.every - 1e-6):
            return
        self.last_t = t
        h, w = frame.shape[:2]
        if w > self.width:
            frame = cv2.resize(frame, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        self.add_jpeg(t, jpg.tobytes())

    def add_jpeg_frame(self, t, frame):
        """Ajoute l'image sans la regle d'espacement (instants deja choisis)."""
        self.last_t = None
        self.maybe_add(t, frame)

    def add_jpeg(self, t, data):
        self.last_t = t
        name = "frame_%09d.jpg" % int(round(t * 1000))
        self.zip.writestr(name, data)
        self.index.append({"t": round(t, 2), "file": name})

    def upload(self):
        """Envoie le zip. Une erreur ici ne fait jamais echouer le tracking."""
        if not self.enabled:
            return {"uploaded": False, "count": 0, "reason": "no frames_upload_url"}
        info = {"uploaded": False, "count": len(self.index), "every_s": self.every, "width": self.width}
        try:
            self.zip.writestr("manifest.json", json.dumps({"frames": self.index}))
            self.zip.close()
            data = self.buf.getvalue()
            info["bytes"] = len(data)
            r = requests.put(self.url, data=data, timeout=600,
                             headers={"Content-Type": "application/zip", "x-upsert": "true"})
            r.raise_for_status()
            info["uploaded"] = True
        except Exception as e:
            info["error"] = scrub(e, 300)
        return info


def iter_frames(cap, start, end, fps_out):
    """Donne (t, image) toutes les 1/fps_out secondes entre start et end.
    Mode continu : on se place une seule fois au debut puis on lit la video
    dans l'ordre (grab sans decodage complet des images ignorees)."""
    step = 1.0 / fps_out
    vfps = cap.get(cv2.CAP_PROP_FPS) or 0
    if not SEQUENTIAL_READ or not (1 <= vfps <= 240):
        t = start
        while t <= end:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                return
            yield t, frame
            t += step
        return
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    next_t = start
    t0 = None
    n = 0
    while True:
        if not cap.grab():
            return
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t0 is None:
            t0 = pos if pos > 0 else start
        t = pos if pos > 0 else t0 + n / vfps
        n += 1
        if t > end + 1e-6:
            return
        if t + 0.5 / vfps < next_t:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            return
        yield next_t, frame
        next_t += step


# Decodage de la video par ffmpeg, sur la carte graphique quand c'est possible
# (NVDEC) : le decodage CPU d'une video 3440 px etait le poste le plus variable
# d'une machine RunPod a l'autre (6 a 30 min par match). "auto" essaie le GPU
# puis ffmpeg CPU puis OpenCV ; "cv2" revient a l'ancienne lecture.
# Mesure du 8/10 (job 3028278c, 7 decodages NVDEC en parallele) : pas plus rapide
# que le CPU (lecture 1 780 s) et les images reduites a 1 920 px degradent la
# reconnaissance des equipes. Par defaut on garde donc OpenCV ; "auto" reste
# disponible pour de nouveaux essais.
VIDEO_DECODER = os.environ.get("VIDEO_DECODER", "cv2")
DETECT_WIDTH = int(os.environ.get("DETECT_WIDTH", "0"))      # 0 = pleine resolution pour la detection
_DECODER_OK = {}        # mode -> True/False, appris au premier essai (par processus)


def _video_size(source):
    """(largeur, hauteur, codec) de la video ; codec = 'h264', 'hevc', ... ou ''."""
    cap = cv2.VideoCapture(source)
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()
    tag = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).lower()
    codec = {"avc1": "h264", "h264": "h264", "x264": "h264", "hev1": "hevc", "hvc1": "hevc",
             "hevc": "hevc", "av01": "av1"}.get(tag.strip("\x00 "), "")
    return w, h, codec


_CUVID = {"h264": "h264_cuvid", "hevc": "hevc_cuvid", "av1": "av1_cuvid"}


def _ffmpeg_frames(source, start, end, fps, width, gpu):
    """Images (t, BGR) de `source` entre start et end a `fps`, reduites a `width`
    px de large, via ffmpeg (NVDEC + redimensionnement sur la carte si gpu)."""
    import subprocess
    w0, h0, codec = _video_size(source)
    if not w0 or not h0:
        raise RuntimeError("video size unknown")
    if width and width < w0:
        w, h = width, int(round(h0 * width / w0 / 2)) * 2
    else:
        w, h = w0, h0
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    vf = ["fps=%g:round=near" % fps]
    if gpu:
        # Decodeur NVDEC (cuvid) : il reduit lui-meme l'image (-resize), les images
        # arrivent en memoire centrale ; aucun filtre CUDA necessaire.
        if codec not in _CUVID:
            raise RuntimeError("no NVDEC decoder for codec %r" % codec)
        cmd += ["-c:v", _CUVID[codec]]
        if (w, h) != (w0, h0):
            cmd += ["-resize", "%dx%d" % (w, h)]
    elif (w, h) != (w0, h0):
        vf.append("scale=%d:%d" % (w, h))
    cmd += ["-ss", "%.3f" % start, "-t", "%.3f" % max(0.0, end - start + 0.5 / fps),
            *ffmpeg_protocols(source), "-i", source,
            "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    n_bytes = w * h * 3
    k = 0
    try:
        while True:
            parts, got = [], 0
            while got < n_bytes:              # un tube rend parfois moins que demande
                chunk = p.stdout.read(n_bytes - got)
                if not chunk:
                    break
                parts.append(chunk)
                got += len(chunk)
            buf = b"".join(parts)
            if len(buf) < n_bytes:            # fin de la video (ou erreur ffmpeg)
                if k == 0:
                    err = p.stderr.read().decode(errors="replace").strip()
                    raise RuntimeError("ffmpeg produced no frame: " + scrub(err[-300:]))
                break
            t = start + k / fps
            if t > end + 1e-6:
                break
            yield t, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            k += 1
    finally:
        # Arret avant la fin : ffmpeg peut etre bloque en ecriture ; on le tue
        # avant de fermer les tubes (sinon interblocage).
        try:
            p.kill()
        except Exception:
            pass
        try:
            p.stdout.close()
            p.stderr.close()
        except Exception:
            pass


def read_frames(source, start, end, fps, width=None):
    """Images (t, BGR) toutes les 1/fps s entre start et end : ffmpeg sur la carte
    graphique, sinon ffmpeg CPU, sinon OpenCV (ancienne lecture). Le premier mode
    qui marche est garde pour la suite du processus."""
    modes = {"auto": ["gpu", "cpu", "cv2"], "gpu": ["gpu", "cv2"], "cpu": ["cpu", "cv2"], "cv2": ["cv2"]}
    for mode in modes.get(VIDEO_DECODER, modes["auto"]):
        if _DECODER_OK.get(mode) is False:
            continue
        if mode == "cv2":
            cap = cv2.VideoCapture(source)
            try:
                for t, frame in iter_frames(cap, start, end, fps):
                    if width and frame.shape[1] > width:
                        frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])),
                                           interpolation=cv2.INTER_AREA)
                    yield t, frame
            finally:
                cap.release()
            return
        gen = _ffmpeg_frames(source, start, end, fps, width, gpu=(mode == "gpu"))
        try:
            first = next(gen)
        except Exception as e:
            if _DECODER_OK.get(mode) is None:
                print("video decoder %s unavailable: %s" % (mode, scrub(e, 200)), flush=True)
            _DECODER_OK[mode] = False
            continue
        if _DECODER_OK.get(mode) is None:
            print("video decoder: %s" % mode, flush=True)
        _DECODER_OK[mode] = True
        _DECODER_OK["used"] = mode
        yield first
        yield from gen
        return


def _grab_jpegs(source, times, width, quality):
    """Lit les images aux instants `times` (fichier local) et les compresse en
    JPEG. Chaque appel a sa propre lecture video : plusieurs appels peuvent
    tourner en parallele (OpenCV libere le verrou Python pendant le decodage)."""
    cap = cv2.VideoCapture(source)
    out = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                out.append((t, jpg.tobytes()))
    finally:
        cap.release()
    return out


def collect_frames(cap, inp, windows, source=None):
    """Passe rapide : une image toutes les `frames_every_s` secondes dans chaque
    periode de jeu (`windows`), puis envoi. Avec un fichier local (`source`),
    la lecture est repartie sur plusieurs fils en parallele (FRAMES_WORKERS)."""
    collector = FrameCollector(inp)
    if not collector.enabled:
        return collector.upload()
    times = []
    for ws, we in windows:
        t = ws
        while t <= we:
            times.append(t)
            t += collector.every
    if source and FRAMES_WORKERS > 1 and times:
        n = min(FRAMES_WORKERS, len(times))
        size = -(-len(times) // n)   # parts contigues, une par fil
        parts = [times[i:i + size] for i in range(0, len(times), size)]
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            results = list(pool.map(lambda p: _grab_jpegs(source, p, collector.width, collector.quality), parts))
        for part, res in zip(parts, results):
            for t, jpg in res:
                collector.add_jpeg(t, jpg)
            if len(res) < len(part):
                break   # fin de video atteinte dans cette partie : on s'arrete la
        return collector.upload()
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        collector.add_jpeg_frame(t, frame)
    return collector.upload()


def download(url, attempts=5):
    """Copie locale de la video. Si la connexion coupe en cours de route (gros
    fichiers de plusieurs Go), on reprend la ou on s'etait arrete (en-tete Range)
    au lieu d'echouer."""
    check_url(url, "video address")
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    try:
        return _download_to(url, tmp, attempts)
    except BaseException:
        # Echec ou video trop grosse : on ne laisse pas un fichier partiel sur le disque.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _download_to(url, tmp, attempts):
    done, total = 0, None
    limit = max_video_bytes()
    for k in range(attempts):
        headers = {"Range": "bytes=%d-" % done} if done else {}
        try:
            with requests.get(url, stream=True, timeout=600, headers=headers) as r:
                r.raise_for_status()
                if done and r.status_code != 206:      # le serveur ignore Range : on repart de zero
                    done = 0
                if total is None:
                    size = r.headers.get("Content-Length")
                    total = (int(size) + done) if size else None
                    check_size(total, limit, "video")      # taille annoncee : refus avant de telecharger
                with open(tmp, "ab" if done else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        check_size(done, limit, "video")   # taille reelle (serveur sans Content-Length)
            if total is None or done >= total:
                return tmp
        except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            print("download interrupted at %d bytes (%s), retry %d" % (done, type(e).__name__, k + 1), flush=True)
        time.sleep(2 + 3 * k)
    raise RuntimeError("video download failed after %d attempts (%d bytes of %s)" % (attempts, done, total))


def open_video(url, start):
    """Ouvre la video en lecture directe depuis son lien si possible (seul le
    segment utile transite), sinon la telecharge entierement (ancien mode).
    Renvoie (cap, fichier_temporaire_ou_None, mode, raison_si_echec)."""
    why = None   # lecture directe desactivee : rien a signaler
    if STREAM_VIDEO:
        clock = time.time()
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
                ok, _ = cap.read()
                if ok:
                    return cap, None, "stream", None
                why = "opened but first read failed"
            else:
                why = "could not open link"
            cap.release()
        except Exception as e:
            why = "error: %s" % scrub(e, 120)
        why += " (%.1f s)" % (time.time() - clock)
    tmp = download(url)
    return cv2.VideoCapture(tmp), tmp, "download", why


def video_end(cap):
    """Duree de la video en secondes (None si inconnue)."""
    n, vfps = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap.get(cv2.CAP_PROP_FPS) or 0
    return n / vfps if n > 0 and vfps > 0 else None


def _pitch_slice(camera, L, W, source, slices, fps_out, k, out, markings=None):
    """Processus de calage d'une tranche du match : il lit lui-meme sa partie de
    la video (decodage en parallele) et renvoie l'homographie de chaque image
    analysee, reperee par son instant t (memes instants que la detection)."""
    cv2.setNumThreads(1)
    tracker = pitch_track.PitchTracker(camera, L, W, markings=markings)
    H, size, err, n_full = {}, None, None, 0
    t0 = time.time()
    try:
        last_w = None
        for ws, we, wid, a, b in slices:
            if last_w is not None and wid != last_w:      # nouvelle periode : la camera a pu bouger
                tracker.p = None
                tracker.feat = None
            last_w = wid
            for j, (t, frame) in enumerate(read_frames(source, ws, we, fps_out * k, width=pitch_track.WORK_W)):
                img = pitch_track.to_work(frame)
                size = (img.shape[1], img.shape[0])
                if j % k:
                    tracker.motion(img)
                    continue
                if n_full % PITCH_FULL_EVERY == 0 or tracker.p is None:
                    h, s = tracker.full(img)
                else:
                    tracker.motion(img)
                    h, s = tracker.current(), None
                n_full += 1
                if a - 1e-6 <= t <= b + 1e-6:      # les secondes d'avant ne servent qu'a demarrer
                    H[round(t, 2)] = (None if h is None else h.tolist(), s)
    except Exception as e:  # le calage ne doit jamais faire echouer l'analyse
        err = "%s: %s" % (type(e).__name__, scrub(e, 200))
    st = dict(tracker.stats)
    st["wall_s"] = time.time() - t0
    out.put({"H": H, "size": size, "error": err, "stats": st})


class PitchWorker:
    """Calage du terrain en parallele de la detection des joueurs (GPU).
    Le match est coupe en PITCH_PROCS tranches de temps de jeu ; chaque processus
    relit sa tranche de la video et la cale seul (il se cale au debut de sa
    tranche). Resultat : l'homographie terrain -> image de chaque image analysee."""

    def __init__(self, camera, L, W, windows, source, fps_out, markings=None):
        import multiprocessing as mp
        ctx = mp.get_context("fork")     # pas "spawn" : il rechargerait tout le moteur
        total = sum(we - ws for ws, we in windows)
        n = max(1, min(PITCH_PROCS, int(total // 120) or 1))    # au moins 2 min par tranche
        k = max(1, int(round(MOTION_FPS / fps_out)))
        step = total / n
        # Tranches : chaque processus recoit des morceaux (debut lecture, fin lecture,
        # periode, debut garde, fin garde). La lecture commence 3 s avant le debut
        # garde pour que le mouvement de la camera soit deja suivi.
        slices = [[] for _ in range(n)]
        played = 0.0
        for wid, (ws, we) in enumerate(windows):
            for c in range(n):
                a_play, b_play = c * step, (c + 1) * step
                lo, hi = max(a_play, played), min(b_play, played + (we - ws))
                if hi - lo > 1e-6:
                    a, b = ws + (lo - played), ws + (hi - played)
                    slices[c].append((max(ws, a - 3.0) if a > ws else ws, b, wid, a, b))
            played += we - ws
        # Les instants analyses doivent etre ceux de la detection : on lit chaque
        # morceau depuis le debut de sa periode n'est pas necessaire, iter_frames
        # part de ws ; on aligne donc le debut de lecture sur la grille 1/fps_out.
        grid = 1.0 / (fps_out * k)
        aligned = []
        for sl in slices:
            al = []
            for ws_read, b, wid, a, bb in sl:
                w0 = windows[wid][0]
                ws_read = w0 + np.floor((ws_read - w0) / (1.0 / fps_out) + 1e-9) * (1.0 / fps_out)
                al.append((ws_read, b, wid, a, bb))
            aligned.append(al)
        self.out = ctx.Queue()
        self.procs = [ctx.Process(target=_pitch_slice, args=(camera, L, W, source, sl, fps_out, k, self.out, markings),
                                  daemon=True) for sl in aligned if sl]
        for pr in self.procs:
            pr.start()
        self.H, self.size, self.error, self.stats = {}, None, None, {}

    def finish(self):
        errors = []
        walls = []
        for _ in self.procs:
            try:
                r = self.out.get(timeout=3600)
            except Exception:
                errors.append("pitch process lost")
                continue
            self.H.update({t: (None if h is None else np.array(h), s) for t, (h, s) in r["H"].items()})
            self.size = self.size or r["size"]
            if r["error"]:
                errors.append(r["error"])
            st = r["stats"]
            walls.append(st.pop("wall_s", 0))
            for key, v in st.items():
                self.stats[key] = self.stats.get(key, 0) + v
        for pr in self.procs:
            pr.join(timeout=10)
        self.error = "; ".join(errors) or None
        self.stats["processes"] = len(self.procs)
        self.stats["slowest_s"] = round(max(walls), 1) if walls else 0
        return self.H


def track(source, windows, fps_out, timings):
    """Detection + suivi des joueurs et du ballon dans chaque periode de jeu.
    Les positions sont gardees en coordonnees d'image normalisees (0..1) :
    la conversion en metres se fait ensuite (calage du terrain si fourni).
    pitch : PitchWorker optionnel, alimente avec les images (analysees et
    intermediaires) pour caler le terrain image par image."""
    raw = []      # (t, [(trackId, u, v, ball, color, box)]) ; box = [x1, y1, x2, y2] image 0..1
    votes = {}    # trackId -> numeros lus (vote majoritaire en fin de traitement)
    frame_i = 0
    t_read = t_detect = t_color = t_ocr = 0.0
    n_zoom = 0       # ballons trouves par la deuxieme passe (BALL_ZOOM)
    t_yolo = 0.0     # part du modele (preparation + reseau + tri) dans t_detect ; le reste = suivi
    MODEL.predictor = None   # repart d'un suivi vierge (cas d'une 2e tentative)
    if PERSON_MODEL is not None:
        PERSON_MODEL.predictor = None
    crop = None     # zone utile de l'image (sans les bandes noires), fixee a la 1re image
    v2 = TRACKER == "v2"
    # v2 : images lues TRACK_FPS fois par seconde pour le suivi ; seules celles
    # de la grille a fps_out (2/s) sont gardees dans les resultats.
    ratio = max(1, int(round(TRACK_FPS / fps_out))) if v2 else 1
    warps = []        # mouvements de camera (2x3) depuis la derniere image gardee
    gmc_failed = [0]  # images ou la compensation du mouvement de camera a echoue
    motion = {}       # piste -> [(t, x, y stabilises, hauteur)] pour reperer les immobiles
    on_grass = {}     # piste -> [pieds sur la pelouse ? par image] (filtre pelouse)
    split_obs = {}    # piste -> [(t, repartition des couleurs du maillot, hauteur du cadre)]
    split_step = max(1, int(round(TRACK_FPS / max(TEAM_SPLIT_FPS, 0.1)))) if v2 else 1
    t_split = 0.0
    frame_h = 0
    for wi, (ws, we) in enumerate(windows):
        clock = time.time()
        if v2:
            MODEL.predictor = None       # suivi vierge a chaque periode (mi-temps)
            if PERSON_MODEL is not None:
                PERSON_MODEL.predictor = None
        G = np.eye(3)    # image de reference de la periode -> image courante
        warps.clear()
        k = -1
        for t, frame in read_frames(source, ws, we, fps_out * ratio, width=DETECT_WIDTH):
            k += 1
            keep_frame = k % ratio == 0
            t_read += time.time() - clock
            h, w = frame.shape[:2]
            c = time.time()
            if crop is None:
                crop = pitch_fit.content_box(frame) if CROP_BARS else (0, 0, w, h)
                if crop[2] - crop[0] < w // 2 or crop[3] - crop[1] < h // 2:
                    crop = None          # image noire (debut de video) : on reessaiera
            x0, y0, x1, y1 = crop or (0, 0, w, h)
            if v2:
                # Suivi BoT-SORT dans l'image : la compensation du mouvement de la
                # camera et l'apparence gardent l'identite d'un joueur entre images.
                trk = PERSON_MODEL if PERSON_MODEL is not None else MODEL
                res = trk.track(frame[y0:y1, x0:x1], classes=[0, 1, 2] if PERSON_MODEL is not None else [0, 32],
                                conf=0.1, persist=True,
                                tracker=TRACKER_CFG, imgsz=YOLO_IMGSZ, verbose=False)[0]
                try:     # compensation du mouvement sur une image reduite (~640 px) : rapide
                    gmc = trk.predictor.trackers[0].gmc
                    set_gmc_downscale(gmc, max(2, (x1 - x0) // GMC_WIDTH))
                    if not getattr(gmc, "_cs_logged", False):
                        # on garde aussi le mouvement de camera calcule par le suivi
                        def _apply(img, dets=None, _orig=gmc.apply):
                            try:
                                W_ = _orig(img, dets)
                            except Exception:
                                gmc_failed[0] += 1    # le suiveur retombe sur « camera fixe »
                                raise
                            warps.append(np.asarray(W_, dtype=float))
                            return W_
                        gmc.apply = _apply
                        gmc._cs_logged = True
                except Exception:
                    pass
            else:
                # Detection seule (le suivi integre de YOLO a 2 images/s avec une
                # camera qui bouge ne garde que quelques joueurs). Les identifiants
                # sont attribues ensuite, sur le terrain (assign_ids).
                res = MODEL.predict(frame[y0:y1, x0:x1], classes=[0, 32], conf=0.25,
                                    imgsz=YOLO_IMGSZ, verbose=False)[0]
            ball_res = None
            if v2 and PERSON_MODEL is not None and keep_frame:
                # le detecteur CoachSight n'a pas de classe ballon : on garde celui de MODEL
                ball_res = MODEL.predict(frame[y0:y1, x0:x1], classes=[32], conf=0.1,
                                         imgsz=YOLO_IMGSZ, verbose=False)[0]
            t_detect += time.time() - c
            t_yolo += sum((getattr(res, "speed", None) or {}).values()) / 1000.0
            if ball_res is not None:
                t_yolo += sum((getattr(ball_res, "speed", None) or {}).values()) / 1000.0
            if v2 and TEAM_SPLIT and k % split_step == 0 and res.boxes is not None and res.boxes.id is not None:
                c = time.time()
                frame_h = h
                for box, tid in zip(res.boxes.xyxy.tolist(), res.boxes.id.tolist()):
                    box = [box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0]
                    split_obs.setdefault(int(tid) + wi * 1000000, []).append(
                        (t, teamsplit.shirt_hist(frame, box, GRASS_HUE_MIN), box[3] - box[1]))
                t_split += time.time() - c
            if not keep_frame:
                clock = time.time()
                continue
            pts = []
            gmask = ghull = None
            if GRASS_FILTER and v2:
                try:
                    gmask, ghull = pitchmask.grass_mask(frame)
                except Exception:
                    gmask = ghull = None
            if v2:
                for W_ in warps:
                    if W_.shape == (2, 3) and np.all(np.isfinite(W_)):
                        G = np.vstack([W_, [0, 0, 1]]) @ G
                warps.clear()
                try:
                    Ginv = np.linalg.inv(G)
                except np.linalg.LinAlgError:
                    G, Ginv = np.eye(3), np.eye(3)
            dets = []
            if res.boxes is not None:
                ids = res.boxes.id.tolist() if res.boxes.id is not None else [None] * len(res.boxes)
                for box, cls, tid in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), ids):
                    # joueur / gardien / arbitre (detecteur CoachSight) = personne (classe 0)
                    dets.append((box, 0 if PERSON_MODEL is not None else cls, tid))
            if ball_res is not None and ball_res.boxes is not None and len(ball_res.boxes) > 0:
                # un seul ballon par image : le plus sur (la detection seule en renvoie
                # plusieurs candidats, le suivi integre de MODEL n'en gardait presque aucun)
                bi = int(np.argmax(ball_res.boxes.conf.tolist()))
                dets.append((ball_res.boxes.xyxy.tolist()[bi], 32, None))
            if dets:
                for box, cls, tid in dets:
                    box = [box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0]
                    ball = int(cls) == 32
                    cx, cy = (box[0] + box[2]) / 2, box[3] if not ball else (box[1] + box[3]) / 2
                    c = time.time()
                    col = None if ball else shirt_color(frame, box)
                    t_color += time.time() - c
                    # identifiants uniques d'une periode a l'autre
                    tid_i = int(tid) + wi * 1000000 if (tid is not None and not ball) else -1
                    if v2 and tid_i >= 0 and STATIC_MIN_S > 0:
                        sx, sy, sw = Ginv @ np.array([cx - x0, cy - y0, 1.0])
                        motion.setdefault(tid_i, []).append((t, sx / sw, sy / sw, max(1.0, box[3] - box[1]), cx / w, cy / h))
                    if (not ball and READ_NUMBERS and pytesseract is not None
                            and tid_i >= 0 and frame_i % OCR_EVERY_N == 0):
                        c = time.time()
                        n = read_number(frame, box)
                        t_ocr += time.time() - c
                        if n is not None:
                            votes.setdefault(tid_i, Counter()).update([n])
                    if ghull is not None and tid_i >= 0:
                        on_grass.setdefault(tid_i, []).append(bool(pitchmask.foot_on_pitch(gmask, ghull, box, (w, h))))
                    bx = [round(box[0] / w, 4), round(box[1] / h, 4), round(box[2] / w, 4), round(box[3] / h, 4)]
                    pts.append((tid_i, cx / w, cy / h, ball, col, bx))
            if ballmod.BALL_ZOOM and not any(p[3] for p in pts):
                # Deuxieme passe ballon a pleine resolution autour du bloc de joueurs.
                c = time.time()
                zb = ballmod.zoom_detect(MODEL, frame, [[p[5][0] * w, p[5][1] * h, p[5][2] * w, p[5][3] * h] for p in pts])
                t_detect += time.time() - c
                if zb is not None:
                    n_zoom += 1
                    bx = [round(zb[0] / w, 4), round(zb[1] / h, 4), round(zb[2] / w, 4), round(zb[3] / h, 4)]
                    pts.append((-1, (zb[0] + zb[2]) / 2 / w, (zb[1] + zb[3]) / 2 / h, True, None, bx))
            raw.append((round(t, 2), pts))
            frame_i += 1
            clock = time.time()
    static = set()
    sample = []
    for tid, ms in motion.items():
        if len(ms) < 2 or ms[-1][0] - ms[0][0] < STATIC_MIN_S:
            continue
        sp = [np.hypot(b[1] - a[1], b[2] - a[2]) / ((a[3] + b[3]) / 2) / max(0.1, b[0] - a[0])
              for a, b in zip(ms, ms[1:]) if b[0] - a[0] <= 3.0]
        if len(sp) >= 10 and float(np.percentile(sp, 75)) < STATIC_SPEED:
            static.add(tid)
            if len(sample) < 300:      # pour la verification a l'oeil
                sample.append([round(ms[0][0], 1), round(ms[-1][0], 1), round(ms[0][4], 3), round(ms[0][5], 3)])
    off_grass = pitchmask.off_pitch_tracks(on_grass) if GRASS_FILTER else set()
    static |= off_grass
    n_cut_tracks = n_cuts = 0
    split_votes = {}
    if v2 and TEAM_SPLIT and split_obs:
        c = time.time()
        try:
            cuts, split_votes = teamsplit.analyse(split_obs, frame_h, TEAM_SPLIT_ID_BASE)
            raw, children = teamsplit.apply_cuts(raw, cuts, TEAM_SPLIT_ID_BASE)
            n_cut_tracks, n_cuts = len(cuts), sum(len(v) for v in cuts.values())
            for tid, kids in children.items():
                if tid in static:          # banc, public : les morceaux le restent
                    static.update(kids)
        except Exception as e:             # jamais bloquant
            timings["team_split_error"] = scrub(e, 200)
        t_split += time.time() - c
    timings.update(team_split_tracks=n_cut_tracks, team_split_cuts=n_cuts, team_split_s=round(t_split, 1))
    timings.update(static_tracks=len(static), static_sample=sample, off_grass_tracks=len(off_grass))
    timings.update(read_s=round(t_read, 1), detect_s=round(t_detect, 1), ball_zoom_hits=n_zoom,
                   yolo_s=round(t_yolo, 1), tracker_s=round(t_detect - t_yolo, 1), track_fps=fps_out * ratio, track_buffer_s=TRACK_BUFFER_S,
                   gmc_failed_frames=gmc_failed[0],
                   color_s=round(t_color, 1), ocr_s=round(t_ocr, 1),
                   numbers_read=sum(sum(c.values()) for c in votes.values()))
    return raw, votes, static, split_votes


def play_windows(inp, start, end):
    """Periodes de jeu demandees (ex. [[30, 3430], [4430, 5400]]) limitees au
    segment ; sans periodes, tout le segment. La mi-temps n'est pas analysee."""
    out = []
    for w in inp.get("play_windows") or []:
        try:
            ws, we = max(float(w[0]), start), min(float(w[1]), end)
        except (TypeError, ValueError, IndexError):
            continue
        if we - ws >= 1:
            out.append([ws, we])
    out.sort()
    return out or [[start, end]]


def build_homography(calib):
    """Calage du terrain : au moins 4 reperes {"image": [u, v] (0..1),
    "pitch": [x, y] (metres)}. Renvoie (H, erreur moyenne en metres)."""
    pts = (calib or {}).get("points") or []
    if len(pts) < 4:
        return None, None
    img = np.float32([p["image"] for p in pts])
    pit = np.float32([p["pitch"] for p in pts])
    H, _ = cv2.findHomography(img, pit, 0)
    if H is None:
        return None, None
    proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, float(np.mean(np.linalg.norm(proj - pit, axis=1)))


def apply_split_teams(track_team, votes, min_common=6):
    """Equipe de chaque piste d'apres la repartition des couleurs du maillot
    (teamsplit), qui prime sur l'ancienne mesure. Les deux groupes de teamsplit
    n'ont pas d'ordre : on les relie aux equipes 0 / 1 deja trouvees par accord
    majoritaire sur les pistes communes. Trop peu de pistes communes : rien ne
    change. Renvoie (track_team, compteurs pour timings)."""
    split = {tid: teamsplit.vote_team(v) for tid, v in votes.items()}
    same = sum(1 for tid, tm in split.items() if tm in (0, 1) and track_team.get(tid) == tm)
    diff = sum(1 for tid, tm in split.items() if tm in (0, 1) and track_team.get(tid) == 1 - tm)
    info = {"teams_split_common": same + diff, "teams_split_changed": 0, "teams_split_other": 0}
    if same + diff < min_common or same == diff:
        return track_team, info
    flip = diff > same
    out = dict(track_team)
    for tid, tm in split.items():
        if tm in (0, 1):
            new = 1 - tm if flip else tm
            if out.get(tid) != new:
                info["teams_split_changed"] += 1
            out[tid] = new
        elif tm == teamsplit.OTHER:
            if out.get(tid) is not None:
                info["teams_split_other"] += 1
            out[tid] = None
    return out, info


def compact_track_ids(placed):
    """{numero interne: 1, 2, 3...} dans l'ordre d'apparition des joueurs
    (ballon et points sans piste exclus)."""
    out = {}
    for _, pts in placed:
        for p in pts:
            tid, ball = p[0], p[3]
            if not ball and tid >= 0 and tid not in out:
                out[tid] = len(out) + 1
    return out


def set_gmc_downscale(gmc, want):
    """Regle la reduction d'image de la compensation du mouvement de camera.
    Le suiveur garde l'image precedente a l'ancienne taille : si on change la
    reduction sans l'oublier, la comparaison des deux images echoue a chaque
    image (tailles differentes), le suiveur retombe en silence sur « camera
    fixe » et perd les joueurs pendant les panoramiques. On repart donc de zero
    quand la valeur change. Renvoie True si elle a change."""
    if getattr(gmc, "downscale", None) == want:
        return False
    gmc.downscale = want
    reset = getattr(gmc, "reset_params", None)
    if callable(reset):
        reset()
    return True


def _to_pitch_or_none(Hf, u, v, size):
    """Position sur le terrain d'un point de l'image, ou None si le calcul echoue."""
    try:
        xy = pitch_track.image_to_pitch(Hf, u, v, *size)
    except np.linalg.LinAlgError:
        return None
    if xy is None or not np.all(np.isfinite(xy)):
        return None
    return float(xy[0]), float(xy[1])


def to_pitch(H, u, v, L, W):
    if H is None:   # sans calage : approximation lineaire (ancien comportement)
        return u * L, v * W
    p = H @ np.array([u, v, 1.0])
    return p[0] / p[2], p[1] / p[2]


CAMERA_SEGMENTS = int(os.environ.get("CAMERA_SEGMENTS", "4"))      # passages de la video etudies
CAMERA_SEGMENT_S = float(os.environ.get("CAMERA_SEGMENT_S", "30"))  # duree de chaque passage
CAMERA_FPS = 6.0


def camera_frames(source, windows, n=CAMERA_SEGMENTS, dur=CAMERA_SEGMENT_S, fps=CAMERA_FPS):
    """Images (6/s) de n passages de `dur` secondes repartis dans les periodes de
    jeu, pour estimer la position de la camera (vues variees : panoramiques, zooms)."""
    total = sum(we - ws for ws, we in windows)
    if total <= 0:
        return
    marks = [total * (k + 0.5) / n for k in range(n)]
    for m in marks:
        acc = 0.0
        for ws, we in windows:
            if acc + (we - ws) > m:
                a = min(ws + (m - acc), max(ws, we - dur))
                for _, frame in read_frames(source, a, min(we, a + dur), fps, width=pitch_track.WORK_W):
                    yield frame
                break
            acc += we - ws


def estimate_camera(source, windows, L, W):
    """Position de la camera estimee sur la video elle-meme (camera fixe type Veo)."""
    return pitch_track.estimate_camera(camera_frames(source, windows), L, W,
                                       log=lambda s: print(s, flush=True))


# Essai (moteur de test) : reglages du terrain forces pour une video donnee, sans
# passer par le site. PITCH_OVERRIDE = liste JSON de
# {"url_contains": "...", "length": .., "width": .., "camera": [x, y, z], "markings": "american_football"}.
PITCH_OVERRIDE = os.environ.get("PITCH_OVERRIDE", "")


def pitch_override(url, raw=None):
    """Champs de `pitch` forces pour cette video (dict), ou {}. Jamais bloquant."""
    raw = PITCH_OVERRIDE if raw is None else raw
    if not raw:
        return {}
    try:
        for rule in json.loads(raw):
            key = rule.get("url_contains")
            if key and key in str(url):
                return {k: rule[k] for k in ("length", "width", "camera", "markings") if k in rule}
    except (ValueError, TypeError, AttributeError):
        return {}
    return {}


def pitch_camera(inp):
    """Position de la camera (metres) : pitch.camera envoye par l'application
    ({x, y, z} ou [x, y, z]), sinon PITCH_CAMERA ; None = pas de calage auto.
    "auto" (ou rien du tout) : a estimer sur la video."""
    cam = (inp.get("pitch") or {}).get("camera")
    if cam == "auto":
        return "auto"
    try:
        if isinstance(cam, dict):
            return np.array([float(cam["x"]), float(cam["y"]), float(cam["z"])])
        if isinstance(cam, (list, tuple)) and len(cam) == 3:
            return np.array([float(c) for c in cam])
        if PITCH_CAMERA == "auto":
            return "auto"
        if PITCH_CAMERA:
            return np.array([float(c) for c in PITCH_CAMERA.split(",")])
    except (KeyError, TypeError, ValueError):
        return None
    return "auto" if cam is None and AUTO_CAMERA else None


AUTO_CAMERA = os.environ.get("AUTO_CAMERA", "1") == "1"   # sans position connue : estimer sur la video


# Memoire des joueurs sortis de l'image (camera Veo qui suit le ballon : on ne
# voit qu'une partie du terrain a chaque instant).
MEMORY_S = float(os.environ.get("PLAYER_MEMORY_S", "6"))
TACTICAL_MIN_PLAYERS = int(os.environ.get("TACTICAL_MIN_PLAYERS", "8"))
TEAM_HUE_MIN = float(os.environ.get("TEAM_HUE_MIN", "20"))   # ecart de teinte (Lab a,b) accepte


def assign_ids(placed, gate=4.0, max_gap_s=1.5):
    """Identifiants de joueurs d'une image a l'autre, par plus proche voisin sur
    le terrain (metres) : insensible aux mouvements de la camera. placed : liste
    de (t, [(tid, x, y, ball, col)]) ; renvoie la meme liste avec les tid."""
    from scipy.optimize import linear_sum_assignment
    tracks = {}      # id -> (t, x, y)
    next_id = 0
    out = []
    for t, pts in placed:
        players = [i for i, p in enumerate(pts) if not p[3]]
        live = [k for k, (lt, _, _) in tracks.items() if t - lt <= max_gap_s]
        ids = [None] * len(pts)
        if players and live:
            D = np.array([[np.hypot(pts[i][1] - tracks[k][1], pts[i][2] - tracks[k][2]) for k in live]
                          for i in players])
            r, c = linear_sum_assignment(D)
            for a, b in zip(r, c):
                if D[a, b] <= gate * max(1.0, (t - tracks[live[b]][0]) / 0.5):
                    ids[players[a]] = live[b]
        new = []
        for i, p in enumerate(pts):
            if p[3]:
                new.append((-1,) + tuple(p[1:]))
                continue
            if ids[i] is None:
                ids[i] = next_id
                next_id += 1
            tracks[ids[i]] = (t, p[1], p[2])
            new.append((ids[i],) + tuple(p[1:]))
        out.append((t, new))
    return out


def _team_feat(col):
    """Couleur servant aux equipes : clarte relative a la pelouse (sinon brute), a, b."""
    rel = col[3] if len(col) > 3 and np.isfinite(col[3]) else None
    return np.array([rel if rel is not None else col[0] - 100.0, col[1], col[2]], dtype=np.float32)


def stitch_tracks(placed, cal_flags, max_gap_s=TRACK_STITCH_S, speed=8.0, slack=3.0,
                  col_max=TRACK_STITCH_COLOR, team_of=None):
    """Recolle les morceaux de piste d'un meme joueur (perdu derriere un autre,
    sorti puis revenu dans l'image) : un morceau qui se termine et un autre qui
    commence peu apres, a une distance atteignable en courant, avec un maillot de
    couleur proche. Appariement glouton du plus sur au moins sur, un successeur
    et un predecesseur au plus par morceau. Positions en metres (calage) ou en
    approximation lineaire de l'image sinon ; on ne recolle pas un morceau cale
    avec un morceau non cale."""
    info = {}
    for i, (t, pts) in enumerate(placed):
        cal = bool(cal_flags[i]) if i < len(cal_flags) else False
        for tid, x, y, ball, col, *rest in pts:
            if ball or tid < 0:
                continue
            d = info.get(tid)
            if d is None:
                d = info[tid] = {"t0": t, "p0": (x, y), "c0": cal, "cols": []}
            d["t1"], d["p1"], d["c1"] = t, (x, y), cal
            if col is not None:
                d["cols"].append(_team_feat(col))
    feat = {tid: (np.median(np.array(d["cols"]), axis=0) if d["cols"] else None) for tid, d in info.items()}
    by_start = sorted(info, key=lambda k: info[k]["t0"])
    starts = [info[k]["t0"] for k in by_start]
    import bisect
    cand = []
    for a, da in info.items():
        lo = bisect.bisect_right(starts, da["t1"])
        hi = bisect.bisect_right(starts, da["t1"] + max_gap_s)
        for b in by_start[lo:hi]:
            db = info[b]
            if da["c1"] != db["c0"]:
                continue
            if team_of:      # equipes connues et differentes : jamais le meme joueur
                ta, tb = team_of.get(a), team_of.get(b)
                if ta is not None and tb is not None and ta != tb:
                    continue
            gap = db["t0"] - da["t1"]
            reach = slack + speed * gap
            dist = float(np.hypot(da["p1"][0] - db["p0"][0], da["p1"][1] - db["p0"][1]))
            if dist > reach:
                continue
            if feat[a] is not None and feat[b] is not None:
                cd = float(np.linalg.norm(feat[a] - feat[b]))
                if cd > col_max:
                    continue
            else:
                cd = col_max / 2
            cand.append((dist / reach + cd / col_max + gap / max_gap_s, a, b))
    cand.sort()
    succ, pred = {}, {}
    for _, a, b in cand:
        if a in succ or b in pred:
            continue
        succ[a], pred[b] = b, a
    root = {}
    for tid in by_start:
        root[tid] = root[pred[tid]] if tid in pred else tid
    out = [(t, [((root.get(p[0], p[0]),) + tuple(p[1:])) if p[0] >= 0 else p for p in pts])
           for t, pts in placed]
    return out, {"before": len(info), "after": len(set(root.values())), "map": root}


def drop_off_pitch(placed, cal_flags, L, W, depth_m=OFF_PITCH_DEPTH_M, min_pts=6):
    """Retire les personnes qui ne jouent pas : remplacants et staff sur les
    bancs, public, arbitres assistants. Un joueur entre dans le terrain ; eux
    restent le long ou au-dela d'une ligne (touche, ligne de but) pendant toute
    leur piste. Regle par piste (apres recollage), sur les images calees :
    - 90 % du temps a moins de depth_m de la ligne la plus proche, et peu de
      deplacement le long de la ligne (< 10 m : banc, public) ; ou
    - 90 % du temps a moins de depth_m / 2 de la ligne (arbitre assistant qui
      court le long de la touche).
    Sans calage (pas de positions en metres), rien n'est retire."""
    pos = {}
    for i, (t, pts) in enumerate(placed):
        if i >= len(cal_flags) or not cal_flags[i]:
            continue
        for tid, x, y, ball, col, *rest in pts:
            if not ball and tid >= 0:
                pos.setdefault(tid, []).append((x, y))
    off = set()
    for tid, ps in pos.items():
        if len(ps) < min_pts:
            continue
        a = np.array(ps)
        depth = np.minimum.reduce([a[:, 0], L - a[:, 0], a[:, 1], W - a[:, 1]])
        d90 = float(np.percentile(depth, 90))
        spread = max(float(np.percentile(a[:, 0], 90) - np.percentile(a[:, 0], 10)),
                     float(np.percentile(a[:, 1], 90) - np.percentile(a[:, 1], 10)))
        if (d90 < depth_m and spread < 10.0) or d90 < depth_m / 2:
            off.add(tid)
    out = [(t, [p for p in pts if p[3] or p[0] not in off]) for t, pts in placed]
    return out, len(off)


def teams_whole_match(placed):
    """Equipes v1 : un seul regroupement des couleurs pour tout le match."""
    cols = np.array([p[4][:3] for _, pts in placed for p in pts if p[4] is not None], dtype=np.float32)
    if len(cols) < 4:
        return {}, (lambda col: None), None
    _, labels, centers = cv2.kmeans(cols, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    # Arbitres (jaune fluo), gardiens et remplacants en chasuble : teinte tres
    # differente des deux maillots -> sans equipe (sinon ils gonflent une equipe).
    hue_d = np.linalg.norm(cols[:, 1:] - centers[labels.ravel()][:, 1:], axis=1)
    hue_limit = max(TEAM_HUE_MIN, 3.0 * float(np.median(hue_d)))

    def color_team(col):
        if col is None:
            return None
        col = np.asarray(col)[:3]
        k = int(np.argmin(np.linalg.norm(centers - col, axis=1)))
        return k if np.linalg.norm(col[1:] - centers[k][1:]) <= hue_limit else None

    # Equipe de chaque piste : vote sur toutes ses images.
    team_votes = {}
    for _, pts in placed:
        for tid, x, y, ball, col, *rest in pts:
            if not ball and tid >= 0 and col is not None:
                team_votes.setdefault(tid, Counter())[color_team(col)] += 1
    track_team = {tid: c.most_common(1)[0][0] for tid, c in team_votes.items()}
    return track_team, color_team, centers


def teams_by_window(placed, window_s=TEAM_WINDOW_S):
    """Equipes v2. La lumiere change pendant un match (soleil, ombre des tribunes,
    eclairage du soir) : un seul regroupement des couleurs pour tout le match
    faisait passer des equipes entieres d'un cote a l'autre. Ici :
    - couleur de chaque piste par tranche de temps (clarte relative a la pelouse) ;
    - deux groupes par tranche, relies a ceux de la tranche precedente (les
      couleurs evoluent lentement) ;
    - arbitres / gardiens (teinte loin des deux maillots) sans equipe ;
    - equipe d'une piste = vote sur toutes ses tranches."""
    per = {}
    for t, pts in placed:
        w = int(t // window_s)
        for tid, x, y, ball, col, *rest in pts:
            if ball or tid < 0 or col is None:
                continue
            per.setdefault((tid, w), []).append(col)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    prev = None
    votes = {}
    abs_cols = {0: [], 1: []}
    all_centers = []
    for w in sorted({k[1] for k in per}):
        keys = [k for k in per if k[1] == w and len(per[k]) >= 2]
        if len(keys) < 6:
            continue
        cols = [np.array(per[k]) for k in keys]
        feats = np.array([np.median(np.array([_team_feat(c) for c in cs]), axis=0) for cs in cols], np.float32)
        _, labels, centers = cv2.kmeans(feats, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        if prev is not None:
            same = np.linalg.norm(centers[0] - prev[0]) + np.linalg.norm(centers[1] - prev[1])
            swap = np.linalg.norm(centers[0] - prev[1]) + np.linalg.norm(centers[1] - prev[0])
            if swap < same:
                centers = centers[::-1].copy()
                labels = 1 - labels
        prev = centers if prev is None else 0.5 * prev + 0.5 * centers
        all_centers.append(centers)
        hue_d = np.linalg.norm(feats[:, 1:] - centers[labels][:, 1:], axis=1)
        hue_limit = min(TEAM_HUE_MAX, max(TEAM_HUE_MIN, 3.0 * float(np.median(hue_d))))
        for k, lab, hd, cs in zip(keys, labels, hue_d, cols):
            team = int(lab) if hd <= hue_limit else None
            votes.setdefault(k[0], Counter())[team] += len(cs)
            if team is not None:
                abs_cols[team].extend(c[:3] for c in cs)
    track_team = {tid: c.most_common(1)[0][0] for tid, c in votes.items()}
    team_rgb = None
    if abs_cols[0] and abs_cols[1]:
        team_rgb = np.array([np.median(np.array(abs_cols[i]), axis=0) for i in (0, 1)], np.float32)
    return track_team, (lambda col: None), team_rgb


def with_memory(frames, per_frame_H, size, memory_s=MEMORY_S):
    """Pour chaque image calee, ajoute aux joueurs visibles la derniere position
    connue (moins de memory_s secondes) de ceux qui sont sortis du champ de la
    camera. Un joueur memorise dont la position tombe dans la partie visible du
    terrain est oublie : s'il etait encore la, il serait detecte (ou il a change
    de numero de piste). Renvoie une nouvelle liste d'images (pour les mesures
    tactiques uniquement)."""
    out = []
    mem = {}     # trackId -> (t, x, y, team)
    w, h = size or (0, 0)
    for i, f in enumerate(frames):
        Hf = per_frame_H.get(i, (None, None))[0]
        if not f.get("calibrated") or Hf is None:
            out.append(f)
            continue
        t = f["t"]
        seen = set()
        pts = list(f["points"])
        for p in pts:
            if not p["ball"] and p["trackId"] >= 0 and p["team"] is not None:
                mem[p["trackId"]] = (t, p["x"], p["y"], p["team"])
                seen.add(p["trackId"])
        for tid in list(mem):
            mt, x, y, team = mem[tid]
            if t - mt > memory_s or t < mt:
                del mem[tid]
                continue
            if tid in seen:
                continue
            q = Hf @ np.array([x, y, 1.0])
            if q[2] > 0 and 0 <= q[0] / q[2] < w and 0 <= q[1] / q[2] < h:
                del mem[tid]          # devrait etre visible : position perimee
                continue
            pts.append({"trackId": tid, "team": team, "x": x, "y": y, "ball": False,
                        "number": None, "remembered": True})
        out.append({"t": t, "points": pts, "calibrated": True})
    return out


KEEPER_GAP_M = 8.0
SIDE_SWITCH_MIN_S = 50 * 60     # une periode plus longue contient sans doute les deux mi-temps
MIN_SPREAD_M = 6.0              # six joueurs ou plus tiennent toujours dans plus de 6 m x 6 m


def positions_plausible(pts):
    """Faux quand le calage de l'image est degenere : au moins six joueurs
    projetes dans un carre de MIN_SPREAD_M de cote (tous au meme endroit).
    Observe sur l'original 3440 px : des tranches entieres avec 10 a 18 joueurs
    a x = 53 m, qui tiraient la ligne defensive vers le milieu du terrain."""
    if len(pts) < 6:
        return True
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(xs) - min(xs) >= MIN_SPREAD_M or max(ys) - min(ys) >= MIN_SPREAD_M


def ball_sightings(frames, max_dist_m=6.0):
    """Second avis d'equipe (chantier 2) : a chaque image ou le ballon est vu,
    l'equipe (groupe 0 ou 1) du joueur le plus proche du ballon, avec la
    distance et le nombre de joueurs de chaque groupe a moins de `max_dist_m`.
    L'application s'en sert pour verifier l'equipe d'un moment IA a quelques
    secondes pres : le ballon n'est vu que dans une petite part des images,
    une tolerance de +/- 5 s est donc attendue cote site. Positions dans les
    unites des images (metres si calees), la distance est relative a la taille
    du terrain quand l'image n'est pas calee : on ne renvoie alors pas de
    distance en metres mais le rang reste utile."""
    out = []
    # Vues reelles + positions interpolees entre deux vues proches (ball.py) :
    # `seen` dit au site si le ballon etait vraiment dans l'image.
    track = {t: (x, y, seen) for t, x, y, seen in ballmod.interpolate(frames)}
    for f in frames:
        b = track.get(float(f["t"]))
        if b is None:
            continue
        bx, by, seen = b
        players = [p for p in f["points"] if not p["ball"] and p.get("team") in (0, 1)]
        if not players:
            continue
        d = sorted(((float(np.hypot(p["x"] - bx, p["y"] - by)), p["team"]) for p in players), key=lambda q: q[0])
        nearest_d, nearest_team = d[0]
        near0 = sum(1 for dist, tm in d if tm == 0 and dist <= max_dist_m)
        near1 = sum(1 for dist, tm in d if tm == 1 and dist <= max_dist_m)
        # Second joueur de l'autre equipe : un duel si les deux sont pres du ballon.
        other = next((dist for dist, tm in d if tm != nearest_team), None)
        out.append({"t": round(float(f["t"]), 2), "team": int(nearest_team),
                    "dist": round(nearest_d, 1) if f.get("calibrated") else None,
                    "contested": bool(f.get("calibrated") and other is not None and other <= nearest_d + 2.0 and other <= max_dist_m),
                    "near": [near0, near1], "seen": bool(seen)})
    return out


def split_at_side_switch(frames, windows):
    """Les equipes changent de cote a la mi-temps. Une periode de plus de 50 min
    (match entier envoye d'un bloc) est coupee au moment ou l'ordre gauche/droite
    des deux equipes s'inverse durablement ; sinon elle reste entiere."""
    out = []
    for ws, we in windows:
        if we - ws < SIDE_SWITCH_MIN_S:
            out.append([ws, we])
            continue
        ts, sides = [], []
        for f in frames:
            if not ws <= f["t"] <= we:
                continue
            xs = {tm: [p["x"] for p in f["points"] if not p["ball"] and p["team"] == tm] for tm in (0, 1)}
            if len(xs[0]) >= 4 and len(xs[1]) >= 4:
                ts.append(f["t"])
                sides.append(1 if np.mean(xs[0]) < np.mean(xs[1]) else -1)
        if len(sides) < 200:
            out.append([ws, we])
            continue
        s = np.array(sides)
        before = np.cumsum(s)                      # somme des signes jusqu'a i inclus
        total = before[-1]
        # Accord si l'on coupe apres i : |somme avant| + |somme apres|.
        gain = np.abs(before[:-1]) + np.abs(total - before[:-1])
        lo, hi = int(0.15 * len(s)), int(0.85 * len(s))
        i = lo + int(np.argmax(gain[lo:hi]))
        n1, n2 = i + 1, len(s) - i - 1
        s1, s2 = before[i], total - before[i]
        # Coupure retenue si les deux parties ont chacune un cote net et oppose :
        # au moins 60 % d'accord et un ecart bien au-dela du hasard (3 sigmas).
        # (Mesure sur ce match : 83 % en 1re mi-temps, 68 % en 2e.)
        if (s1 * s2 < 0 and abs(s1) / n1 >= 0.2 and abs(s2) / n2 >= 0.2
                and abs(s1) >= 3 * np.sqrt(n1) and abs(s2) >= 3 * np.sqrt(n2)):
            cut = round((ts[i] + ts[i + 1]) / 2, 1)
            out += [[ws, cut], [cut, we]]
        else:
            out.append([ws, we])
    return out


def tactical_metrics(frames, windows, L, W, min_players=6):
    """Indicateurs par periode et par equipe (groupes 0 et 1), a partir des
    positions en metres (necessite un terrain cale) :
    hauteur de la ligne defensive, largeur du bloc, longueur du bloc (compacite)
    et part du jeu dans chaque tiers. Le gardien (joueur le plus proche de son
    but) est exclu des mesures de bloc."""
    out = []
    periods = []
    for ws, we in split_at_side_switch(frames, windows):
        fr = [f for f in frames if ws <= f["t"] <= we]
        per_team = {0: [], 1: []}
        votes = []          # par image ou les deux equipes sont visibles : equipe 0 a gauche ?
        for f in fr:
            if not positions_plausible([(p["x"], p["y"]) for p in f["points"] if not p["ball"]]):
                continue        # calage degenere : tous les joueurs au meme endroit
            xs = {team: [(p["x"], p["y"]) for p in f["points"] if not p["ball"] and p["team"] == team] for team in (0, 1)}
            for team in (0, 1):
                if len(xs[team]) >= min_players:
                    per_team[team].append(xs[team])
            if len(xs[0]) >= 4 and len(xs[1]) >= 4:
                votes.append(np.mean([p[0] for p in xs[0]]) < np.mean([p[0] for p in xs[1]]))
        periods.append((ws, we, per_team, votes))
    sides = side_per_period(periods)
    for (ws, we, per_team, votes), (left, conf) in zip(periods, sides):
        if not per_team[0] or not per_team[1]:
            out.append({"window": [ws, we], "frames_used": 0, "teams": {}})
            continue
        teams = {}
        for team in (0, 1):
            own_left = team == left
            lines, widths, lengths, thirds = [], [], [], [0, 0, 0]
            for xs in per_team[team]:
                d = sorted(((x if own_left else L - x), y) for x, y in xs)   # distance a son propre but
                # Gardien : joueur le plus en retrait, nettement detache du suivant
                # (le gardien en maillot different est deja sans equipe).
                outfield = d[1:] if d[1][0] - d[0][0] >= KEEPER_GAP_M else d
                lines.append(float(np.mean([p[0] for p in outfield[:3]])))
                ys = [p[1] for p in outfield]
                widths.append(max(ys) - min(ys))
                lengths.append(outfield[-1][0] - outfield[0][0])
                c = float(np.mean([p[0] for p in outfield]))                    # centre du bloc
                thirds[min(2, max(0, int(c / (L / 3))))] += 1
            n = len(per_team[team])
            teams[str(team)] = {
                "frames": n,
                "defensive_line_m": round(float(np.median(lines)), 1),
                "block_width_m": round(float(np.median(widths)), 1),
                "block_length_m": round(float(np.median(lengths)), 1),
                "block_in_thirds_pct": {"defensive": round(100 * thirds[0] / n), "middle": round(100 * thirds[1] / n),
                                         "attacking": round(100 * thirds[2] / n)},
                "defends": "left" if own_left else "right",
            }
        out.append({"window": [ws, we], "frames_used": min(len(per_team[0]), len(per_team[1])), "teams": teams,
                    "side_confidence_pct": round(100 * abs(conf)),
                    "side_source": "other_half" if conf < 0 else "frames"})
    return out


def side_per_period(periods):
    """Quel but defend l'equipe 0 dans chaque periode. Vote image par image (les
    deux equipes visibles) ; confiance = part des images d'accord. Les equipes
    changent de cote a la mi-temps : la periode la plus sure fixe les autres,
    en alternant a chaque coupure de plus de HALF_GAP_S (pause). Renvoie
    [(equipe a gauche, confiance)] ; sans vote fiable, cote tire des positions
    moyennes."""
    res = []
    for ws, we, per_team, votes in periods:
        if len(votes) >= 50:
            share = float(np.mean(votes))
            res.append([0 if share >= 0.5 else 1, abs(share - 0.5) * 2])
        elif per_team[0] and per_team[1]:
            mean_x = {t: float(np.mean([np.mean([p[0] for p in xs]) for xs in per_team[t]])) for t in (0, 1)}
            res.append([0 if mean_x[0] <= mean_x[1] else 1, 0.0])
        else:
            res.append([0, 0.0])
    if len(periods) < 2:
        return [tuple(r) for r in res]
    # Numero de mi-temps de chaque periode (change apres une pause).
    half = [0]
    for (_, prev_end, _, _), (ws, _, _, _) in zip(periods, periods[1:]):
        # Pause longue, ou coupure posee par split_at_side_switch (periodes jointives).
        half.append(half[-1] + (1 if ws - prev_end >= HALF_GAP_S or ws == prev_end else 0))
    best = int(np.argmax([r[1] for r in res]))
    if res[best][1] >= SIDE_MIN_CONF:
        for i, r in enumerate(res):
            if r[1] < SIDE_MIN_CONF:
                flip = (half[i] - half[best]) % 2
                r[0] = res[best][0] ^ flip
                r[1] = -res[best][1]        # negatif : cote deduit de l'autre mi-temps
    return [tuple(r) for r in res]


HALF_GAP_S = 5 * 60       # coupure entre deux periodes consideree comme une mi-temps
SIDE_MIN_CONF = 0.4       # 70 % des images d'accord


def frames_only_result(L, W, frames_zip, windows, timings):
    """Resultat d'une analyse « images seules » : memes cles qu'une analyse
    complete, suivi vide, pour que le site n'ait aucun cas particulier a gerer."""
    timings = dict(timings, frames_only=True)
    return {"simulated": False, "frames_only": True, "pitch": {"length": L, "width": W},
            "tracks": [], "frames": [], "frames_zip": frames_zip,
            "frames_dense_zip": {"hot_windows": [], "uploaded": False, "count": 0, "skipped": "frames_only"},
            "hot_windows": [], "team_colors": None, "play_windows": windows,
            "ball_sightings": [], "pitch_calibration": None, "tactical": None,
            "ball_frames": 0, "total_frames": 0, "timings": timings}


def process(inp):
    url, start, end = inp["video_url"], float(inp.get("start_s", 0)), float(inp["end_s"])
    fps_out = min(float(inp.get("fps", SAMPLE_FPS)), SAMPLE_FPS)
    override = pitch_override(url)
    if override:
        inp = dict(inp, pitch=dict(inp.get("pitch") or {}, **override))
    pitch = inp.get("pitch") or {}
    L, W = float(pitch.get("length", PITCH_L)), float(pitch.get("width", PITCH_W))
    markings = pitch.get("markings") if pitch.get("markings") in ("american_football",) else None
    H, calib_err = build_homography(inp.get("pitch_calibration"))
    timings = {}
    if override:
        timings["pitch_override"] = sorted(override)
    if markings:
        timings["pitch_markings"] = markings
    clock = job_clock = time.time()
    cap, tmp, mode, why = open_video(url, start)
    timings["open_s"] = round(time.time() - clock, 1)
    timings["cpus"] = os.cpu_count()
    timings["video_mode"] = mode
    if why:
        timings["stream_fallback"] = "direct read not used: " + why
    h0, w0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    timings["video_size"] = "%dx%d" % (w0, h0)
    dur = video_end(cap)
    if dur:
        end = min(end, dur)
    windows = play_windows(inp, start, end)
    timings["analyzed_s"] = round(sum(we - ws for ws, we in windows), 1)
    # Images pour stats/rapport : extraites et envoyees AVANT le tracking,
    # pour que le lien d'envoi (valable ~2 h) ne soit jamais expire.
    clock = time.time()
    frames_zip = collect_frames(cap, inp, windows, source=tmp)
    timings["frames_s"] = round(time.time() - clock, 1)
    if inp.get("early_frames_callback") and frames_zip.get("uploaded"):
        notify(inp, status="frames_ready", frames_zip=frames_zip, timings=dict(timings))
    if inp.get("frames_only"):
        # Images seules (analyses lancees par un coach) : pas de suivi des
        # joueurs, pas de calage, pas de passage dense. Le site recoit les
        # images pour l'IA et un resultat vide pour le suivi.
        cap.release()
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
        timings["total_s"] = round(time.time() - job_clock, 1)
        print("ANALYSIS_SUMMARY " + json.dumps({"timings": timings, "frames_only": True}), flush=True)
        return frames_only_result(L, W, frames_zip, windows, timings)
    camera = pitch_camera(inp)
    camera_info = {"source": "given"} if camera is not None else {"source": "none"}
    if isinstance(camera, str):          # "auto" : position estimee sur la video
        clock = time.time()
        camera, cinfo = estimate_camera(tmp or url, windows, L, W)
        camera_info = {"source": "auto", **cinfo}
        timings["camera_s"] = round(time.time() - clock, 1)
    clock = time.time()
    worker = PitchWorker(camera, L, W, windows, tmp or url, fps_out, markings) if camera is not None else None
    raw, votes, static, split_votes = track(tmp or url, windows, fps_out, timings)
    expected = int(sum(we - ws for ws, we in windows) * fps_out) + len(windows)
    # Lecture directe interrompue (coupure reseau) : on recommence a partir
    # d'une copie complete de la video pour ne rien perdre.
    if mode == "stream" and len(raw) < 0.95 * expected:
        timings["stream_fallback"] = "%d/%d images lues" % (len(raw), expected)
        cap.release()
        tmp = download(url)
        cap = cv2.VideoCapture(tmp)
        timings["video_mode"] = "download"
        if worker:
            worker.finish()
            worker = PitchWorker(camera, L, W, windows, tmp, fps_out, markings)
        raw, votes, static, split_votes = track(tmp or url, windows, fps_out, timings)
    timings["tracking_s"] = round(time.time() - clock, 1)
    timings["video_decoder"] = _DECODER_OK.get("used", "cv2")
    per_frame_H, pitch_info = {}, None
    if worker:
        c = time.time()
        by_t = worker.finish()
        per_frame_H = {i: by_t.get(round(t, 2), (None, None)) for i, (t, _) in enumerate(raw)}
        timings["pitch_wait_s"] = round(time.time() - c, 1)     # attente du calage apres le suivi
        timings["pitch_slowest_s"] = worker.stats.get("slowest_s")
        st = worker.stats
        timings["pitch_s"] = round(st.get("time_s", 0), 1)          # temps de calcul cumule (toutes tranches)
        timings["pitch_global_s"] = round(st.get("global_s", 0), 1)
        timings["pitch_processes"] = st.get("processes", 0)
        n_cal = sum(1 for H, _ in per_frame_H.values() if H is not None)
        pitch_info = {"method": "camera_tracking", "camera": [round(float(x), 2) for x in camera],
                      "frames": len(raw), "frames_calibrated": n_cal,
                      "frames_calibrated_pct": round(100.0 * n_cal / max(1, len(raw)), 1),
                      "global_searches": st.get("global_searches", 0), "relocks": st.get("relocks", 0),
                      "motion_failed": st.get("motion_failed", 0), "error": worker.error}
    cap.release()
    # La copie locale de la video est gardee jusqu'au passage dense (etape B),
    # qui relit des images dans les fenetres chaudes ; elle est supprimee plus bas.

    # Positions en metres ; avec calage, tout ce qui est hors du terrain
    # (public, bancs, arbitres de touche) est ecarte. Cote camera, le calage
    # place les joueurs proches de la touche 2 a 4 m trop loin (joueur reel
    # efface sur Warren) : marge plus large de ce cote seulement.
    margin = PITCH_MARGIN_M
    near_margin = max(PITCH_MARGIN_M, PITCH_NEAR_MARGIN_M)
    placed = []
    cal_flags = []
    rejected = 0
    for i, (tt, pts) in enumerate(raw):
        Hf = per_frame_H.get(i, (None, None))[0]
        proj = None
        if Hf is not None:
            # Calage invraisemblable (camera qui ne regarde pas le terrain, ou la
            # plupart des personnes hors du terrain) : l'image est traitee comme
            # non calee, et personne n'est ecarte.
            proj = [_to_pitch_or_none(Hf, u, v, worker.size) for _, u, v, *_ in pts]
            # personnes en jeu seulement : ni ballon, ni pistes immobiles ou hors pelouse
            persons = [xy for xy, p in zip(proj, pts) if not p[3] and p[0] not in static]
            center = _to_pitch_or_none(Hf, 0.5, 0.6, worker.size)
            if CALIB_VIEW_CHECK and not calibcheck.calibration_plausible(center, persons, L, W):
                per_frame_H[i] = (None, None)
                Hf, proj = None, None
                rejected += 1
        keep = []
        for k, (tid, u, v, ball, col, *rest) in enumerate(pts):
            if Hf is not None:
                xy = proj[k]
                if xy is None:
                    continue
                x, y = xy
            else:
                x, y = to_pitch(H, u, v, L, W)
            if (Hf is not None or H is not None) and not (-margin <= x <= L + margin and -margin <= y <= W + near_margin):
                continue
            keep.append((tid, x, y, ball, col) + tuple(rest[:1]))
        placed.append((tt, keep))
        cal_flags.append(Hf is not None or H is not None)
    timings["calib_rejected_frames"] = rejected
    if pitch_info:
        n_cal = sum(1 for Hx, _ in per_frame_H.values() if Hx is not None)
        pitch_info.update(frames_calibrated=n_cal, frames_rejected=rejected,
                          frames_calibrated_pct=round(100.0 * n_cal / max(1, len(raw)), 1))

    if TRACKER == "v2":
        # personnes immobiles (bancs, public) retirees avant le recollage
        placed = [(t, [p for p in pts if p[0] not in static]) for t, pts in placed]
        split_team = {}
        if TEAM_FROM_SPLIT and split_votes:
            split_team = {tid: tm for tid, tm in ((tid, teamsplit.vote_team(v)) for tid, v in split_votes.items())
                          if tm is not None}
        placed, stitch = stitch_tracks(placed, cal_flags, team_of=split_team or None)
        timings["tracks_before_stitch"] = stitch["before"]
        timings["tracks_after_stitch"] = stitch["after"]
        merged = {}
        for tid, c in votes.items():
            merged.setdefault(stitch["map"].get(tid, tid), Counter()).update(c)
        votes = merged
        coach = None
        if COACH_COLOR_TEAMS:
            try:
                coach = coachteams.teams_from_coach_colors(placed, inp.get("team_kit_color"), inp.get("opponent_kit_color"))
            except Exception:
                coach = None
        timings["teams_from"] = "coach_colors" if coach else "auto"
        track_team, color_team, team_rgb = coach or teams_by_window(placed)
        if TEAM_FROM_SPLIT and split_votes:
            try:
                merged_votes = {}
                for tid, v in split_votes.items():
                    w = merged_votes.setdefault(stitch["map"].get(tid, tid), [0, 0, 0, 0])
                    for j in range(4):
                        w[j] += v[j]
                track_team, info = apply_split_teams(track_team, merged_votes)
                timings.update(info)
            except Exception as e:     # jamais bloquant
                timings["teams_split_error"] = scrub(e, 200)
    else:
        placed = assign_ids(placed)
        track_team, color_team, team_rgb = teams_whole_match(placed)
    # Numero retenu par piste : celui le plus souvent lu (vote majoritaire).
    numbers = {tid: c.most_common(1)[0][0] for tid, c in votes.items()}
    # Vue de chaque image pour les dessins tactiques cote site : homographie
    # terrain (metres) -> image (0..1), 9 nombres, H[2][2] = 1 ; None sans calage.
    def view_of(i):
        Hv = per_frame_H.get(i, (None, None))[0] if per_frame_H else None
        if Hv is not None:
            w, h = worker.size
            Hv = np.diag([1.0 / w, 1.0 / h, 1.0]) @ np.asarray(Hv, dtype=float)
        elif H is not None:
            try:
                Hv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                return None
        else:
            return None
        if not np.all(np.isfinite(Hv)) or abs(Hv[2, 2]) < 1e-12:
            return None
        Hv = Hv / Hv[2, 2]
        return [float("%.6g" % v) for v in Hv.ravel()]

    tracks = []
    seen = {}
    frames = []
    # Numeros affiches 1, 2, 3... dans l'ordre d'apparition (les numeros
    # internes du suiveur et des morceaux coupes sont grands et illisibles).
    compact = compact_track_ids(placed)
    for i, ((tt, pts), cal) in enumerate(zip(placed, cal_flags)):
        out = []
        for tid, x, y, ball, col, *rest in pts:
            team = track_team.get(tid) if tid >= 0 else color_team(col)
            num = None if ball else numbers.get(tid)
            pt = {
                "trackId": compact.get(tid, tid), "team": team,
                "x": round(float(x), 2), "y": round(float(y), 2),
                "ball": ball,
                "number": num,
            }
            if rest and rest[0] is not None:
                # cadre du joueur dans l'image (0..1, video entiere) : le site
                # entoure le joueur sur la video quand on clique sur son point
                pt["box"] = rest[0]
            out.append(pt)
            if not ball and tid >= 0 and tid not in seen:
                seen[tid] = True
                tracks.append({"track_id": compact.get(tid, tid), "team": team, "number": num})
        # Calage degenere (tous les joueurs projetes au meme endroit) : image
        # marquee non calee, pour le site comme pour les mesures tactiques.
        ok = bool(cal) and positions_plausible([(p["x"], p["y"]) for p in out if not p["ball"]])
        frames.append({"t": tt, "points": out, "calibrated": ok, "view": view_of(i) if ok else None})
    # Calage qui saute (camera qui suit le jeu) : l'image est marquee non calee,
    # donc masquee sur le schema et ignoree des mesures tactiques. Jamais bloquant.
    jump_hidden = 0
    if CALIB_JUMP_CHECK and pitch_info:
        try:
            for i in calibcheck.jump_frames(frames, max_speed=CALIB_JUMP_MS):
                frames[i]["calibrated"] = False
                frames[i]["view"] = None
                jump_hidden += 1
        except Exception as e:
            timings["calib_jump_error"] = scrub(e, 200)
    timings["calib_jump_frames"] = jump_hidden
    # Couleur moyenne du maillot de chaque groupe (0 et 1), pour que
    # l'application relie chaque groupe a l'equipe du coach ou a l'adversaire.
    team_colors = []
    for i, lab in enumerate([] if team_rgb is None else team_rgb):
        px = np.uint8([[np.clip(lab, 0, 255)]])
        b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0][0]
        team_colors.append({"team": i, "hex": "#%02x%02x%02x" % (r, g, b)})
    calibration = {"calibrated": H is not None, "points": len((inp.get("pitch_calibration") or {}).get("points") or []),
                   "mean_error_m": round(calib_err, 2) if calib_err is not None else None}
    calibration["camera_estimate"] = camera_info
    if pitch_info:
        calibration.update(pitch_info)
        calibration["calibrated"] = calibration["calibrated"] or pitch_info["frames_calibrated"] > 0
        calibration["jump_frames_hidden"] = jump_hidden
    elif camera_info.get("source") == "auto":
        calibration["method"] = "camera_tracking"
        calibration["error"] = camera_info.get("error", "camera position not found")
    if pitch_info:
        # Camera qui suit le jeu : equipes reconstituees avec la memoire des joueurs
        # hors champ, et mesures seulement quand l'equipe est presque entiere.
        mframes = [f for f in with_memory(frames, per_frame_H, worker.size) if f["calibrated"]]
        tactical = tactical_metrics(mframes, windows, L, W, min_players=TACTICAL_MIN_PLAYERS) if mframes else []
        counts = [sum(1 for p in f["points"] if not p["ball"] and p["team"] == tm) for f in mframes for tm in (0, 1)]
        if counts:
            calibration["players_per_team_median"] = float(np.median(counts))
    else:
        cal_frames = [f for f in frames if f["calibrated"]]
        tactical = tactical_metrics(cal_frames, windows, L, W) if cal_frames else []
    # Etape B (oublis de l'IA) : fenetres chaudes d'apres le suivi, et images
    # denses dans ces fenetres si le site a fourni une adresse d'envoi.
    # Jamais bloquant : sans adresse, seules les fenetres sont renvoyees.
    clock = time.time()
    try:
        dense = hot.collect_dense_frames(tmp, frames, windows, inp, _grab_jpegs, workers=max(1, min(4, FRAMES_WORKERS)))
    except Exception as e:
        dense = {"hot_windows": [], "uploaded": False, "count": 0, "error": scrub(e, 300)}
    timings["dense_s"] = round(time.time() - clock, 1)
    if tmp and os.path.exists(tmp):
        os.remove(tmp)
    if dense.get("uploaded"):
        notify(inp, status="frames_dense_ready", frames_dense_zip=dense, timings=dict(timings))
    timings["total_s"] = round(time.time() - job_clock, 1)
    ball_frames = sum(1 for f in frames if any(p["ball"] for p in f["points"]))
    try:
        sightings = ball_sightings(frames)
    except Exception as e:                      # jamais bloquant
        sightings = []
        timings["ball_sightings_error"] = scrub(e, 200)
    # Trace dans les journaux RunPod (onglet Logs) : temps et calage de chaque analyse.
    print("ANALYSIS_SUMMARY " + json.dumps({"timings": timings, "pitch_calibration": calibration}), flush=True)
    return {"simulated": False, "pitch": {"length": L, "width": W}, "tracks": tracks, "frames": frames,
            "frames_zip": frames_zip, "frames_dense_zip": dense, "hot_windows": dense.get("hot_windows", []),
            "team_colors": team_colors, "play_windows": windows,
            "ball_sightings": sightings,
            "pitch_calibration": calibration, "tactical": tactical,
            "ball_frames": ball_frames, "total_frames": len(frames), "timings": timings}


# --- Test de detection automatique du terrain (calage image par image) ------
# Gabarit de terrain a 32 reperes (identifiants 0..31 des modeles publics de
# reperes de terrain), construit a la taille reelle du terrain du match :
# longueur et largeur variables, marquages aux tailles du reglement.
_PBW, _PBL, _GBW, _GBL, _CCR, _PSD = 40.32, 16.5, 18.32, 5.5, 9.15, 11.0


def pitch_keypoints(_PL=PITCH_L, _PW=PITCH_W):
    return [
        (0, 0), (0, (_PW - _PBW) / 2), (0, (_PW - _GBW) / 2), (0, (_PW + _GBW) / 2), (0, (_PW + _PBW) / 2), (0, _PW),
        (_GBL, (_PW - _GBW) / 2), (_GBL, (_PW + _GBW) / 2), (_PSD, _PW / 2),
        (_PBL, (_PW - _PBW) / 2), (_PBL, (_PW - _GBW) / 2), (_PBL, (_PW + _GBW) / 2), (_PBL, (_PW + _PBW) / 2),
        (_PL / 2, 0), (_PL / 2, _PW / 2 - _CCR), (_PL / 2, _PW / 2 + _CCR), (_PL / 2, _PW),
        (_PL - _PBL, (_PW - _PBW) / 2), (_PL - _PBL, (_PW - _GBW) / 2), (_PL - _PBL, (_PW + _GBW) / 2), (_PL - _PBL, (_PW + _PBW) / 2),
        (_PL - _PSD, _PW / 2), (_PL - _GBL, (_PW - _GBW) / 2), (_PL - _GBL, (_PW + _GBW) / 2),
        (_PL, 0), (_PL, (_PW - _PBW) / 2), (_PL, (_PW - _GBW) / 2), (_PL, (_PW + _GBW) / 2), (_PL, (_PW + _PBW) / 2), (_PL, _PW),
        (_PL / 2 - _CCR, _PW / 2), (_PL / 2 + _CCR, _PW / 2),
    ]


PITCH_KEYPOINTS = pitch_keypoints()


def pitch_size(inp):
    """Taille du terrain du match (metres), 105 x 68 par defaut."""
    pitch = inp.get("pitch") or {}
    return float(pitch.get("length", PITCH_L)), float(pitch.get("width", PITCH_W))


# Lignes du terrain (paires de reperes) pour dessiner le controle visuel.
PITCH_EDGES = [(0, 5), (0, 24), (5, 29), (24, 29), (13, 16), (1, 9), (9, 12), (12, 4), (2, 6), (6, 7), (7, 3),
               (25, 17), (17, 20), (20, 28), (26, 22), (22, 23), (23, 27)]


def _roboflow_keypoints(img, model, key):
    """Appelle le service en ligne Roboflow sur une image ; renvoie
    [(classe, x, y, confiance)] en pixels de `img`."""
    import base64
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    r = requests.post("https://detect.roboflow.com/%s" % model, params={"api_key": key},
                      data=base64.b64encode(jpg.tobytes()),
                      headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=60)
    r.raise_for_status()
    out = []
    for det in r.json().get("predictions", []):
        for kp in det.get("keypoints", []):
            out.append((int(kp.get("class_id", -1)), float(kp["x"]), float(kp["y"]), float(kp.get("confidence", 0))))
    return out


def pitch_probe(inp):
    """Sur quelques images du match : detecte les reperes du terrain, calcule le
    calage de chaque image et renvoie la qualite obtenue + une image de controle
    (lignes du terrain redessinees a partir du calage)."""
    import base64
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise RuntimeError("ROBOFLOW_API_KEY is not set on this endpoint")
    model = inp.get("model", os.environ.get("PITCH_MODEL", "football-field-detection-f07vi/14"))
    min_conf = float(inp.get("min_confidence", 0.5))
    L, W = pitch_size(inp)
    src = download(inp["video_url"])
    cap = cv2.VideoCapture(src)
    results = []
    try:
        for t in inp.get("times") or []:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            ok, frame = cap.read()
            if not ok:
                results.append({"t": t, "error": "frame not readable"})
                continue
            h, w = frame.shape[:2]
            scale = 1280.0 / w if w > 1280 else 1.0
            img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
            item = {"t": t}
            try:
                kps = _roboflow_keypoints(img, model, key)
            except Exception as e:
                item["error"] = "roboflow: %s" % scrub(e, 200)
                results.append(item)
                continue
            good = [k for k in kps if k[3] >= min_conf and 0 <= k[0] < len(PITCH_KEYPOINTS)]
            item.update(keypoints_detected=len(kps), keypoints_confident=len(good))
            vis = img.copy()
            for c, x, y, conf in good:
                cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), -1)
            auto = auto_fit(img, good, L, W) if len(good) >= 4 else None
            if auto:
                H, score = auto
                item.update(calibrated=bool(score["line_hit"] >= AUTO_FIT_GOOD), line_hit=score["line_hit"],
                            mean_error_m=None, mean_dist_px=score["mean_dist_px"])
                vis = pitch_fit.draw_overlay(vis, H, length=L, width=W)
            else:
                item["calibrated"] = False
            small = cv2.resize(vis, (960, int(vis.shape[0] * 960 / vis.shape[1])))
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            item["preview_jpg_base64"] = base64.b64encode(jpg.tobytes()).decode()
            results.append(item)
    finally:
        cap.release()
        os.remove(src)
    done = [r for r in results if r.get("calibrated")]
    return {"task": "pitch_probe", "model": model, "frames": len(results), "calibrated_frames": len(done),
            "median_error_m": None,
            "median_line_hit": round(float(np.median([r["line_hit"] for r in results if r.get("line_hit") is not None])), 3)
            if any(r.get("line_hit") is not None for r in results) else None,
            "results": results}


AUTO_FIT_GOOD = float(os.environ.get("AUTO_FIT_GOOD", "0.8"))


def auto_fit(frame, kps, L=PITCH_L, W=PITCH_W):
    """Calage automatique d'une image : homographie de depart a partir des
    reperes (au moins 4 fiables), puis ajustement sur les lignes blanches.
    Renvoie (H terrain -> image, score) ou None."""
    H0, inliers = pitch_fit.homography_from_keypoints(kps, pitch_keypoints(L, W))
    if H0 is None:
        return None
    try:
        return pitch_fit.fit_best(frame, H0, length=L, width=W)
    except Exception:
        return None


def label_batch(inp):
    """Prepare un lot d'images a corriger a la main (entrainement de notre
    propre modele de reperes du terrain) : images reparties sur les periodes
    de jeu, chacune avec les reperes suggeres (si une cle Roboflow est
    configuree). Tout est depose en un zip (images + manifest.json) a
    l'adresse signee frames_upload_url."""
    key = os.environ.get("ROBOFLOW_API_KEY")
    model = inp.get("model", os.environ.get("PITCH_MODEL", "football-field-detection-f07vi/14"))
    count = int(inp.get("count", 50))
    L, W = pitch_size(inp)
    template_kp = pitch_keypoints(L, W)
    src = download(inp["video_url"])
    cap = cv2.VideoCapture(src)
    dur = video_end(cap) or 0
    windows = play_windows(inp, 0.0, dur) if dur else [[0.0, 0.0]]
    total = sum(we - ws for ws, we in windows)
    # Instants regulierement espaces sur le temps de jeu (jamais deux images voisines).
    # Decalage propre a chaque lot : deux lots sur le meme match ne prennent
    # jamais les memes instants (sinon on etiquetterait deux fois les memes images).
    import random
    phase = float(inp["phase"]) if inp.get("phase") is not None else random.random()
    times = []
    for k in range(count):
        pos = (k + phase) * total / count
        for ws, we in windows:
            if pos <= we - ws:
                times.append(round(ws + pos, 2))
                break
            pos -= we - ws
    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED)
    items = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > 1280:
                frame = cv2.resize(frame, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
            fh, fw = frame.shape[:2]
            suggestions, err = [], None
            if key:
                try:
                    for c, x, y, conf in _roboflow_keypoints(frame, model, key):
                        if 0 <= c < len(PITCH_KEYPOINTS):
                            suggestions.append({"id": c, "u": round(x / fw, 4), "v": round(y / fh, 4),
                                                "confidence": round(conf, 3)})
                except Exception as e:
                    err = scrub(e, 200)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            name = "label_%09d.jpg" % int(round(t * 1000))
            zf.writestr(name, jpg.tobytes())
            item = {"t": t, "file": name, "width": fw, "height": fh,
                    "suggestions": suggestions, "suggestion_error": err}
            # Calage automatique : depart grossier (reperes suggeres) puis
            # ajustement precis sur les lignes blanches de la pelouse.
            auto = auto_fit(frame, [(s["id"], s["u"] * fw, s["v"] * fh, s["confidence"]) for s in suggestions], L, W)
            if auto:
                H, score = auto
                kp = cv2.perspectiveTransform(np.float32([template_kp]), H)[0]
                item["auto"] = {
                    "line_hit": score["line_hit"], "mean_dist_px": score["mean_dist_px"],
                    "good": score["line_hit"] >= AUTO_FIT_GOOD,
                    "keypoints": [{"id": i, "u": round(float(x) / fw, 4), "v": round(float(y) / fh, 4),
                                   "visible": bool(0 <= x < fw and 0 <= y < fh)} for i, (x, y) in enumerate(kp)],
                }
                prev = pitch_fit.draw_overlay(frame, H, length=L, width=W)
                ok, pj = cv2.imencode(".jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 80])
                item["auto"]["preview_file"] = name.replace(".jpg", "_fit.jpg")
                zf.writestr(item["auto"]["preview_file"], pj.tobytes())
            items.append(item)
    finally:
        cap.release()
        os.remove(src)
    template = [{"id": i, "pitch": [x, y]} for i, (x, y) in enumerate(template_kp)]
    zf.writestr("manifest.json", json.dumps({"pitch_template_m": {"length": L, "width": W},
                                             "keypoints": template, "items": items}))
    zf.close()
    data = buf.getvalue()
    r = requests.put(inp["frames_upload_url"], data=data, timeout=600,
                     headers={"Content-Type": "application/zip", "x-upsert": "true"})
    r.raise_for_status()
    return {"task": "label_batch", "count": len(items), "bytes": len(data), "phase": round(phase, 3),
            "auto_fitted": sum(1 for i in items if i.get("auto")),
            "auto_good": sum(1 for i in items if (i.get("auto") or {}).get("good")),
            "with_suggestions": sum(1 for i in items if i["suggestions"])}


PROXY_WIDTH = int(os.environ.get("PROXY_WIDTH", "1920"))
PROXY_FPS = int(os.environ.get("PROXY_FPS", "15"))
# L'image de base contient un ffmpeg minimal (sans encodeur H.264) en tete du
# PATH : on utilise celui du systeme, installe par apt, s'il existe.
FFMPEG = os.environ.get("FFMPEG_BIN") or ("/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else "ffmpeg")


PROXY_CQ = int(os.environ.get("PROXY_CQ", "22"))   # qualite NVENC (plus petit = meilleur) ; 28 effacait les lignes lointaines


from export import _ffprobe_size  # noqa: E402  (ffprobe partage avec le moteur d'export)

def _ffmpeg_encode(src, dst, width, fps, encoder, cq=PROXY_CQ, gpu_decode=True):
    """Re-encode la video en plus petit (largeur `width`, `fps` images/s, sans son).
    Avec gpu_decode, la video source est decodee par la puce video (NVDEC) : un
    seul flux, c'est la ou le decodage GPU fait gagner du temps (le decodage CPU
    de la video 3440 px prenait 30 a 40 min sur les machines a peu de coeurs)."""
    import subprocess
    pre = []
    if encoder == "h264_nvenc" and gpu_decode:
        # Decodage NVDEC generique (-hwaccel cuda) : marche aussi quand la source est
        # lue a distance et que ses dimensions ne sont pas connues d'avance ; le
        # redimensionnement se fait ensuite sur le processeur (bon marche).
        pre = ["-hwaccel", "cuda"]
    vf = "scale='min(%d,iw)':-2,fps=%d" % (width, fps)
    if encoder == "h264_nvenc":
        codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
    else:
        codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq)]
    net = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10"] if src.startswith("http") else []
    cmd = [FFMPEG, "-y", "-loglevel", "error", *net, *pre, *ffmpeg_protocols(src), "-i", src, "-vf", vf, "-an",
           *codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = scrub(r.stderr.strip()[-300:])
        if "No space left" in err:
            raise RuntimeError("%s: %s" % (encoder, err))     # inutile de reessayer autrement
        if pre:     # le decodage GPU a echoue (carte, codec) : on reessaie sur le processeur
            return _ffmpeg_encode(src, dst, width, fps, encoder, cq, gpu_decode=False)
        raise RuntimeError("%s: %s" % (encoder, err))


def prepare(inp):
    """Tache unique apres l'envoi : cree une copie allegee de la video
    (1920 de large, 15 images/s, sans son) et l'envoie a l'adresse signee
    `proxy_upload_url`. Toutes les analyses suivantes peuvent utiliser cette
    copie : telechargement, lecture et extraction bien plus rapides."""
    timings = {}
    clock = job_clock = time.time()
    # La video source est lue directement a son adresse (pas de copie locale) :
    # le disque d'un moteur RunPod (5 Go) ne tient pas l'original + la copie.
    src = inp["video_url"]
    if not src.startswith("http") or inp.get("proxy_download_source"):
        src = download(src)
        timings["download_s"] = round(time.time() - clock, 1)
    cap = cv2.VideoCapture(src)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = video_end(cap)
    cap.release()
    if w <= 0:
        w, h, duration = _ffprobe_size(src)
    width = int(inp.get("proxy_width", PROXY_WIDTH))
    fps = int(inp.get("proxy_fps", PROXY_FPS))
    cq = int(inp.get("proxy_cq", PROXY_CQ))
    if w and w <= width:
        # Video deja a la taille de la copie (ou plus petite) : la re-encoder la
        # rendrait plus lourde sans rien gagner. Les analyses gardent l'original.
        if not src.startswith("http"):
            os.remove(src)
        raise RuntimeError("proxy not needed: video is already %dx%d (copy width %d)" % (w, h, width))
    dst = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    clock = time.time()
    encoder, errors = None, []
    for enc in ("h264_nvenc", "libx264"):   # puce video du GPU d'abord, sinon processeur
        try:
            _ffmpeg_encode(src, dst, width, fps, enc, cq)
            encoder = enc
            break
        except Exception as e:
            errors.append(scrub(e, 200))
            if "No space left" in str(e):
                break
    timings["encode_s"] = round(time.time() - clock, 1)
    local_src = not src.startswith("http")
    if encoder is None:
        if local_src:
            os.remove(src)
        if os.path.exists(dst):
            os.remove(dst)
        raise RuntimeError("proxy encoding failed: " + " | ".join(errors))
    cap = cv2.VideoCapture(dst)
    pw, ph = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    size_out = os.path.getsize(dst)
    if local_src:
        size_in = os.path.getsize(src)
        os.remove(src)
    else:
        try:
            size_in = int(requests.head(src, timeout=60, allow_redirects=True).headers.get("Content-Length", 0))
        except Exception:
            size_in = None
    if size_in and size_out >= 0.9 * size_in:
        # Copie a peine plus legere (ou plus lourde) que l'original : inutile.
        os.remove(dst)
        raise RuntimeError("proxy not needed: copy %.2f GB is not smaller than the original %.2f GB"
                           % (size_out / 1e9, size_in / 1e9))
    clock = time.time()
    with open(dst, "rb") as f:
        r = requests.put(inp["proxy_upload_url"], data=f, timeout=1800,
                         headers={"Content-Type": "video/mp4", "x-upsert": "true"})
    r.raise_for_status()
    timings["upload_s"] = round(time.time() - clock, 1)
    os.remove(dst)
    timings["total_s"] = round(time.time() - job_clock, 1)
    return {"task": "prepare", "encoder": encoder, "original": {"width": w, "height": h, "bytes": size_in},
            "proxy": {"width": pw, "height": ph, "fps": fps, "cq": cq, "bytes": size_out},
            "duration_s": round(duration, 2) if duration else None, "timings": timings}


from export import (EXPORT_HEIGHT, EXPORT_FPS, EXPORT_CRF, EXPORT_TITLE_S, EXPORT_MAX_CLIPS,  # noqa: E402
                    EXPORT_MAX_CLIP_S, EXPORT_FONT)

from export import _run_ffmpeg, _export_segment, _export_title, export_clips  # noqa: E402,F401


def notify(inp, **fields):
    """Message intermediaire vers l'application (n'interrompt jamais le travail)."""
    if not inp.get("callback_url"):
        return
    try:
        body = {"job_id": inp["job_id"], "callback_token": inp["callback_token"]}
        body.update(fields)
        requests.post(inp["callback_url"], json=body, timeout=60)
    except Exception:
        pass


def summarize(result):
    """Resume d'une analyse (sans les positions image par image), pour un test
    lance directement depuis la console RunPod, sans l'application."""
    # Par tranche de 5 min : part des images ou l'equipe 0 est a gauche de
    # l'equipe 1 (controle du changement de cote a la mi-temps).
    side = {}
    for f in result.get("frames", []):
        xs = {tm: [p["x"] for p in f["points"] if not p["ball"] and p["team"] == tm] for tm in (0, 1)}
        if f.get("calibrated") and len(xs[0]) >= 4 and len(xs[1]) >= 4:
            side.setdefault(int(f["t"] // 300) * 5, []).append(np.mean(xs[0]) < np.mean(xs[1]))
    timeline = {"%d min" % k: "%d%% (%d)" % (round(100 * np.mean(v)), len(v)) for k, v in sorted(side.items())}
    # Diagnostic par tranche de 5 min et par equipe : images avec >= 6 joueurs,
    # nombre median de joueurs, x median des 3 joueurs les plus a gauche / a
    # droite (gardien exclu) et x median du bloc. Sert a comparer deux analyses
    # (original / copie allegee) quand un indicateur tactique differe.
    pos = {}
    for f in result.get("frames", []):
        if not f.get("calibrated"):
            continue
        collapsed = not positions_plausible([(p["x"], p["y"]) for p in f["points"] if not p["ball"]])
        for tm in (0, 1):
            xs = sorted(p["x"] for p in f["points"] if not p["ball"] and p["team"] == tm)
            if len(xs) < 6:
                continue
            lo = xs[1:] if xs[1] - xs[0] >= KEEPER_GAP_M else xs
            hi = xs[:-1] if xs[-1] - xs[-2] >= KEEPER_GAP_M else xs
            pos.setdefault((int(f["t"] // 300) * 5, tm), []).append((len(xs), np.mean(lo[:3]), np.mean(hi[-3:]), np.mean(xs), collapsed))
    positions = {}
    for (k, tm), v in sorted(pos.items()):
        a = np.array(v)
        positions.setdefault("%d min" % k, {})["team%d" % tm] = {
            "frames": len(v), "collapsed": int(a[:, 4].sum()), "players": float(np.median(a[:, 0])),
            "left3_x": round(float(np.median(a[:, 1])), 1), "right3_x": round(float(np.median(a[:, 2])), 1),
            "mean_x": round(float(np.median(a[:, 3])), 1)}
    return {"team0_left_by_5min": timeline, "positions_by_5min": positions,
            "timings": result.get("timings"), "pitch_calibration": result.get("pitch_calibration"),
            "tactical": result.get("tactical"), "total_frames": result.get("total_frames"),
            "tracks": len(result.get("tracks", [])), "ball_frames": result.get("ball_frames"),
            "players_per_frame_median": float(np.median([len(f["points"]) for f in result.get("frames", [])] or [0]))}


_FAILED_STATUS = {"label_batch": "label_batch_failed", "pitch_probe": "probe_failed", "export_clips": "export_failed",
                  "actor_crops": "actor_crops_failed", "annotation_batch": "annotation_batch_failed",
                  "prepare": "proxy_failed"}


def _annotation_batch(inp):
    return annotation.annotation_batch(inp, ANNOTATION_MODEL or MODEL, download, YOLO_IMGSZ, play_windows, video_end, scrub)


def handler(job):
    inp = job["input"]
    bad = check_inputs(inp)
    if bad:
        # Adresse refusee (pas https, hote prive ou hors liste) : rien n'est telecharge ni envoye.
        status = _FAILED_STATUS.get(inp.get("task"), "failed")
        print("INPUT_REFUSED " + scrub(bad), flush=True)
        if inp.get("callback_url") and not bad.startswith("input callback_url "):
            try:
                requests.post(inp["callback_url"], json={"job_id": inp.get("job_id"), "callback_token": inp.get("callback_token"),
                                                         "status": status, "error": scrub(bad, 900)}, timeout=60)
            except Exception:
                pass
        return {"status": status, "error": scrub(bad, 900)}
    if not inp.get("callback_url"):
        # Test direct (console RunPod) : pas d'application a prevenir, on renvoie un resume.
        if inp.get("task") == "prepare":
            try:
                return {"status": "proxy_ready", "result": prepare(inp)}
            except Exception as e:
                return {"status": "proxy_failed", "error": scrub(e, 900)}
        if inp.get("task") == "export_clips":
            try:
                return {"status": "export_ready", "result": export_clips(inp)}
            except Exception as e:
                return {"status": "export_failed", "error": scrub(e, 900)}
        if inp.get("task") == "actor_crops":
            try:
                return {"status": "actor_crops_ready", "result": actors.actor_crops(inp, MODEL, shirt_color, download, YOLO_IMGSZ)}
            except Exception as e:
                return {"status": "actor_crops_failed", "error": scrub(e, 900)}
        if inp.get("task") == "annotation_batch":
            try:
                return {"status": "annotation_batch_ready", "result": _annotation_batch(inp)}
            except Exception as e:
                return {"status": "annotation_batch_failed", "error": scrub(e, 900)}
        if inp.get("task"):
            return {"status": "failed", "error": "direct test supports the default analysis, prepare, export_clips, actor_crops and annotation_batch only"}
        try:
            return {"status": "completed", "summary": summarize(process(inp))}
        except Exception as e:
            return {"status": "failed", "error": scrub(e, 900)}
    cb = {"job_id": inp["job_id"], "callback_token": inp["callback_token"]}
    if inp.get("task") == "label_batch":
        try:
            cb.update(status="label_batch_ready", result=label_batch(inp))
        except Exception as e:
            cb.update(status="label_batch_failed", error=scrub(e, 900))
        requests.post(inp["callback_url"], json=cb, timeout=120)
        return {"status": cb["status"]}
    if inp.get("task") == "annotation_batch":
        try:
            cb.update(status="annotation_batch_ready", result=_annotation_batch(inp))
        except Exception as e:
            cb.update(status="annotation_batch_failed", error=scrub(e, 900))
        requests.post(inp["callback_url"], json=cb, timeout=120)
        return {"status": cb["status"]}
    if inp.get("task") == "pitch_probe":
        # Test de detection automatique du terrain : message de retour distinct.
        try:
            cb.update(status="probe_ready", result=pitch_probe(inp))
        except Exception as e:
            cb.update(status="probe_failed", error=scrub(e, 900))
        requests.post(inp["callback_url"], json=cb, timeout=120)
        return {"status": cb["status"]}
    if inp.get("task") == "export_clips":
        # Export video de clips : message de retour distinct ("export_ready" / "export_failed").
        try:
            cb.update(status="export_ready", result=export_clips(inp))
        except Exception as e:
            cb.update(status="export_failed", error=scrub(e, 900))
        requests.post(inp["callback_url"], json=cb, timeout=120)
        return {"status": cb["status"]}
    if inp.get("task") == "actor_crops":
        # Vignettes des joueurs autour de chaque action (identification du joueur par l'application).
        try:
            cb.update(status="actor_crops_ready", result=actors.actor_crops(inp, MODEL, shirt_color, download, YOLO_IMGSZ))
        except Exception as e:
            cb.update(status="actor_crops_failed", error=scrub(e, 900))
        requests.post(inp["callback_url"], json=cb, timeout=120)
        return {"status": cb["status"]}
    if inp.get("task") == "prepare":
        # Copie allegee : message de retour distinct ("proxy_ready" / "proxy_failed")
        # pour ne jamais etre confondu avec la fin d'une analyse.
        try:
            result = prepare(inp)
            cb.update(status="proxy_ready", result=result)
        except Exception as e:
            cb.update(status="proxy_failed", error=scrub(e, 900))
        requests.post(inp["callback_url"], json=cb, timeout=120)
        return {"status": cb["status"]}
    try:
        result = process(inp)
        cb.update(status="completed", result=result, stats={"frames": len(result["frames"]), "tracks": len(result.get("tracks", []))})
    except Exception as e:
        import traceback
        print("ANALYSIS_FAILED " + scrub(traceback.format_exc()), flush=True)   # visible dans les journaux RunPod
        cb.update(status="failed", error=scrub(e, 900))
    requests.post(inp["callback_url"], json=cb, timeout=120)
    return {"status": cb["status"], "frames": len(cb.get("result", {}).get("frames", []))}


runpod.serverless.start({"handler": handler})
