import numpy as np
import cv2 as cv
from pathlib import Path
from ultralytics import YOLO
from pose_h_lib import estimate_pose, draw_ned_axes

# --- Configuração: modelo a usar (nome da pasta em src/yolo/runs/train) ---
MODELO = "y26n-2-db-3"
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
MODEL_PATH = ROOT / "src" / "yolo" / "runs" / "train" / MODELO / "weights" / "best.pt"
CAMERA_NAME = "pc_bea.npz"   # calibração da câmara que tirou a imagem (em src/pnp, gerado pelo calibrar_camara.py)
CAMERA_PATH = BASE / CAMERA_NAME
IMAGE_PATH = ROOT / "data" / "teste_beta" / "H_teste_1.png"   # imagem a analisar
OUT_PATH = BASE / "out_yolo.jpg"                               # imagem com o resultado desenhado
MOSTRAR = True               # abre uma janela com o resultado (fecha com qualquer tecla)

for path in (MODEL_PATH, CAMERA_PATH, IMAGE_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Não encontrei: {path}")

# Carrega o modelo YOLO
model = YOLO(str(MODEL_PATH))

# Parâmetros da câmara calibrada (gerados pelo calibrar_camara.py)
cam = np.load(CAMERA_PATH)
K, dist = cam["K"], cam["dist"]
w, h = (int(v) for v in cam["size"])   # resolução da calibração (largura, altura)

img = cv.imread(str(IMAGE_PATH))
if img is None:
    raise OSError(f"Não foi possível ler a imagem: {IMAGE_PATH}")
if (img.shape[1], img.shape[0]) != (w, h):
    print(f"AVISO: imagem {img.shape[1]}x{img.shape[0]}, mas o {CAMERA_NAME} foi calibrado a "
          f"{w}x{h} -> o K não corresponde")

def put(img, text, row, color=(255, 255, 255)):
    y = 30 + 28 * row
    cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# YOLO: mesmos parâmetros do pose_webcam.py
res = model.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]   # "cpu" ou 0 (GPU, precisa de torch com CUDA)
out = {"success": False, "espelhada": None}

if res.keypoints is not None and len(res.boxes) > 0:
    i = int(res.boxes.conf.argmax())                                   # deteção com maior confiança
    pts = res.keypoints.xy[i].cpu().numpy().astype(np.float32)          # (12, 2), px da imagem original
    kc = res.keypoints.conf
    conf = kc[i].cpu().numpy() if kc is not None else np.ones(12, np.float32)
    miss = (pts == 0).all(axis=1)                                       # o YOLO mete (0,0) nos pontos em falta
    pts[miss], conf[miss] = np.nan, 0.0

    # Desenha os 12 keypoints numerados
    for n, (p, c) in enumerate(zip(pts, conf)):   # índices 0-11, como nas anotações
        if np.isfinite(p).all():
            cv.circle(img, tuple(int(v) for v in p), 4, (0, 255, 0) if c >= 0.5 else (0, 0, 255), -1)
            cv.putText(img, str(n), (int(p[0]) + 5, int(p[1]) - 5),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # Imagem isolada: sem Viterbi, escolhe a solução do IPPE com menor erro de reprojeção
    out = estimate_pose(pts, conf, K, dist)

# Informação textual (igual ao pose_webcam.py) + terminal
if out["success"]:
    draw_ned_axes(img, K, dist, out["rvec"], out["tvec"], 0.03)   # eixos N/E/D de 3 cm

    # Pose da câmara em relação ao heliponto (NED) e atitude da câmara (FRD)
    n_, e_, d_ = out["position_ned_m"]
    roll, pitch, yaw = out["attitude_deg"]
    linhas = [f"N {n_*100:+7.1f}  E {e_*100:+7.1f}  D {d_*100:+7.1f} cm   Alt {out['altitude_m']*100:5.1f} cm",
              f"Roll {roll:+6.1f}  Pitch {pitch:+6.1f}  Yaw {yaw:+6.1f} (graus)",
              f"Reproj {out['reproj_px']:.2f} px   Pontos {out['n_valid']}/12"]
    for row, txt in enumerate(linhas):
        put(img, txt, row)
        print(txt)

    alt = out["alt_reproj_px"]
    if alt is not None and alt < 1.2 * out["reproj_px"]:
        put(img, "POSE AMBIGUA", 3, (0, 165, 255))
        print(f"POSE AMBIGUA (solução alternativa com {alt:.2f} px)")
else:
    put(img, "H nao detetado", 0, (0, 0, 255))
    print("H não detetado")
if out["espelhada"]:
    # Nenhuma pose com a câmara acima do H explica estes pontos (seria a câmara 'atrás' do papel)
    put(img, "NUMERACAO ESPELHADA (YOLO) - pose rejeitada", 4, (0, 0, 255))
    print("NUMERACAO ESPELHADA (YOLO) - pose rejeitada")

cv.imwrite(str(OUT_PATH), img)
print("guardado em:", OUT_PATH)
if MOSTRAR:
    cv.imshow("Pose do H (imagem)", img)
    cv.waitKey(0)
    cv.destroyAllWindows()
