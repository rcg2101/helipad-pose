"""Os dois detetores do H com a mesma interface:

    detect_h = make_detector("classico")            # ou make_detector("yolo", device)
    pts, conf = detect_h(imagem_bgr)

pts  (12, 2) float32, px, vértices 0-11 como nas anotações (NaN = sem ponto)
conf (12,)   float32; o PnP só usa os pontos com conf >= 0.5

Não desenham nem leem ficheiros por frame, por isso servem num nó ROS ou num RPi.
A pose sai depois de pose_h_lib.estimate_pose(pts, conf, K, dist).
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "classical"), str(ROOT / "src" / "pnp")]
WEIGHTS = ROOT / "src" / "yolo" / "runs" / "train" / "y26n-2-db-3" / "weights" / "best.pt"


def _sem_pontos():
    return np.full((12, 2), np.nan, np.float32), np.zeros(12, np.float32)


def make_detector(nome, device="cpu"):
    """nome: "classico" (3 máscaras), "classico-1-mascara" (Adaptativa larga) ou "yolo"."""
    if nome in ("classico", "classico-1-mascara"):
        # Os mesmos passos e limiares do classical_analise.py, sem os desenhos
        from classical_analise import threshold_masks, _analyse_mask

        def detect_h(image):
            gray = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (0, 0), 1.0)
            only = "Adaptativa larga" if nome == "classico-1-mascara" else None
            fits = [_analyse_mask(mask, 24, 60)["fit"]
                    for _, mask in threshold_masks(gray, only=only)]
            fit = max((f for f in fits if f), key=lambda f: f["iou"], default=None)
            pts, conf = _sem_pontos()
            if fit and fit["iou"] >= 0.80:
                pts[:], conf[:] = fit["points"], 1.0     # não há confiança por ponto
            return pts, conf
        return detect_h

    if nome != "yolo":
        raise ValueError(f"Detetor desconhecido: {nome}")
    from ultralytics import YOLO      # import aqui: o clássico não carrega o torch
    model = YOLO(str(WEIGHTS))

    def detect_h(image):
        # Mesmos parâmetros do pose_webcam.py
        res = model.predict(image, imgsz=640, conf=0.25, device=device, verbose=False)[0]
        pts, conf = _sem_pontos()
        if res.keypoints is not None and len(res.boxes) > 0:
            i = int(res.boxes.conf.argmax())             # deteção com maior confiança
            pts = res.keypoints.xy[i].cpu().numpy().astype(np.float32)
            conf = res.keypoints.conf[i].cpu().numpy()
        return pts, conf
    return detect_h
