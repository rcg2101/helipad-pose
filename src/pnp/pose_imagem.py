import numpy as np
import cv2 as cv
from pathlib import Path
from ultralytics import YOLO
from pose_h_lib import estimate_pose

# --- Configuração: modelo a usar (nome da pasta em runs/train) ---
MODELO = "y26n-2-db-3"
CAMERA_NAME = "camera.npz"   # ficheiro de calibração em src/pnp (gerado pelo calibrar_camara.py)
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
MODEL_PATH = ROOT / "runs" / "train" / MODELO / "weights" / "best.pt"
CAMERA_PATH = BASE / CAMERA_NAME
IMAGE_PATH = ROOT / "data" / "teste_beta" / "H_teste_1.png"   # imagem a analisar

for path in (CAMERA_PATH, MODEL_PATH, IMAGE_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Não encontrei: {path}")

cam = np.load(CAMERA_PATH)
K, dist = cam["K"], cam["dist"]

model = YOLO(str(MODEL_PATH))
print("tarefa:", model.task)
print("keypoints (n, dim):", model.model.kpt_shape)
print("classes:", model.names)
img = cv.imread(str(IMAGE_PATH))
if img is None:
    raise OSError(f"Não foi possível ler a imagem: {IMAGE_PATH}")
h, w = img.shape[:2]
cw, ch = (int(v) for v in cam["size"])
if (w, h) != (cw, ch):
    print(f"AVISO: imagem {w}x{h}, mas o {CAMERA_NAME} foi calibrado a {cw}x{ch}")

res = model(img, verbose=False)[0]
if res.keypoints is None or len(res.boxes) == 0:
    raise SystemExit("Nenhuma deteção")

# deteção com maior confiança da caixa
i = int(res.boxes.conf.argmax())
pts = res.keypoints.xy[i].cpu().numpy().astype(np.float32)     # (12, 2), px da imagem original
kc = res.keypoints.conf
conf = (kc[i].cpu().numpy() if kc is not None
        else np.ones(len(pts), np.float32))
# sem visibilidade, o YOLO mete (0,0) nos pontos em falta
missing = (pts == 0).all(axis=1)
pts[missing], conf[missing] = np.nan, 0.0

print("pontos válidos:", int((conf >= 0.5).sum()), "/ 12")

out = estimate_pose(pts, conf, K, dist)
print({k: v for k, v in out.items() if k in
       ("success", "n_valid", "reproj_px", "alt_reproj_px")})

# ---- desenho: pontos numerados + eixos ----
for n, (p, c) in enumerate(zip(pts, conf), start=1):
    if np.isfinite(p).all():
        cv.circle(img, tuple(int(v) for v in p), 5,
                  (0, 255, 0) if c >= 0.5 else (0, 0, 255), -1)
        cv.putText(img, str(n), (int(p[0]) + 6, int(p[1]) - 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

if out["success"]:
    cv.drawFrameAxes(img, K, dist, out["rvec"], out["tvec"], 0.03)   # eixos de 3 cm
    print("t (m):", out["tvec"])
    print("roll, pitch, yaw (°):", out["euler_deg"])

cv.imwrite(str(BASE / "out_yolo.jpg"), img)