import time
import threading
import numpy as np
import cv2 as cv
from pathlib import Path
from ultralytics import YOLO
from collections import deque
from pose_h_lib import get_candidates, track_viterbi, draw_ned_axes, numeracao_espelhada

# --- Configuração: modelo a usar (nome da pasta em src/yolo/runs/train) ---
MODELO = "y26n-2-db-3"
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
MODEL_PATH = ROOT / "src" / "yolo" / "runs" / "train" / MODELO / "weights" / "best.pt"
CAMERA_NAME = "pc_rodrigo.npz"   # ficheiro de calibração em src/pnp (gerado pelo calibrar_camara.py)
CAMERA_PATH = BASE / CAMERA_NAME
WEBCAM_INDEX = 0  # 0 é a webcam interna do pc
DEVICE = 0 # GPU (0) ou CPU ("cpu") para o YOLO; se não houver GPU, usar "cpu"

for path in (MODEL_PATH, CAMERA_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Não encontrei: {path}")

# --- Captura da webcam numa thread: o ciclo principal lê sempre o frame mais recente ---
class WebcamStream:
    def __init__(self, src, width, height):
        self.stream = cv.VideoCapture(src, cv.CAP_MSMF)  # CAP_DSHOW (muito lento!!) ou CAP_MSMF (muito melhor) no Windows, CAP_V4L2 no Linux
        self.stream.set(cv.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv.CAP_PROP_FRAME_HEIGHT, height)
        _, self.frame = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            grabbed, frame = self.stream.read()
            if not grabbed:
                self.stop()
                break
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.stopped = True
        self.stream.release()

# Carrega o modelo YOLO
model = YOLO(str(MODEL_PATH))

# Parâmetros da câmara calibrada (gerados pelo calibrar_camara.py)
cam = np.load(CAMERA_PATH)
K, dist = cam["K"], cam["dist"]
w, h = (int(v) for v in cam["size"])   # resolução da calibração (largura, altura)

# Inicia a câmara em background com multithreading, à resolução da calibração
cap_stream = WebcamStream(WEBCAM_INDEX, w, h).start()
time.sleep(1.0)

real = (int(cap_stream.stream.get(cv.CAP_PROP_FRAME_WIDTH)),
        int(cap_stream.stream.get(cv.CAP_PROP_FRAME_HEIGHT)))
if real != (w, h):
    print(f"AVISO: pedi {w}x{h} (do {CAMERA_NAME}) mas a webcam deu "
          f"{real[0]}x{real[1]} -> o K não corresponde")

def put(img, text, row, color=(255, 255, 255)):
    y = 30 + 28 * row
    cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

fps = 0.0
window = deque(maxlen=10)    # Janela deslizante de 10 frames para o Viterbi

while True:
    t0 = time.perf_counter()
    frame = cap_stream.read()
    if frame is None:
        break

    # YOLO: imgsz=640 = mais preciso (~47 ms em CPU); 320 = ~2x mais rápido mas keypoints piores
    res = model.predict(frame, imgsz=640, conf=0.25, device=DEVICE, verbose=False)[0]   # "cpu" ou 0 (GPU, precisa de torch com CUDA)
    out = {"success": False}
    espelhada = None             # True se o YOLO numerou os 12 pontos ao espelho

    if res.keypoints is not None and len(res.boxes) > 0:
        i = int(res.boxes.conf.argmax())
        pts = res.keypoints.xy[i].cpu().numpy().astype(np.float32)
        kc = res.keypoints.conf
        conf = kc[i].cpu().numpy() if kc is not None else np.ones(12, np.float32)
        miss = (pts == 0).all(axis=1)
        pts[miss], conf[miss] = np.nan, 0.0
        espelhada = numeracao_espelhada(np.where((conf >= 0.5)[:, None], pts, np.nan))

        # Desenha os 12 keypoints numerados
        for n, (p, c) in enumerate(zip(pts, conf)):   # índices 0-11, como nas anotações
            if np.isfinite(p).all():
                cv.circle(frame, tuple(int(v) for v in p), 4, (0, 255, 0) if c >= 0.5 else (0, 0, 255), -1)
                cv.putText(frame, str(n), (int(p[0]) + 5, int(p[1]) - 5),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # Adiciona os candidatos à janela deslizante
        window.append(get_candidates(pts, conf, K, dist))

        # Viterbi na janela: escolhe a sequência de soluções com menos reprojeção e saltos
        ch = track_viterbi(list(window), lam=1.0) # penalização por grau de salto
        k = ch[-1] if ch else None
        
        if k is not None and window[-1]:
            c = window[-1][k]
            others = [o["reproj_px"] for j, o in enumerate(window[-1]) if j != k]
            out = {
                **c,                     # rvec, tvec, R, attitude_deg, position_ned_m, altitude_m
                "success": True,
                "alt_reproj_px": others[0] if others else None,
                "n_valid": int(np.sum(np.isfinite(pts).all(axis=1) & (conf >= 0.5)))
            }
    else:
        window.clear()

    # Informação textual no painel superior
    if out["success"]:
        draw_ned_axes(frame, K, dist, out["rvec"], out["tvec"], 5*0.0165) #  5*0.0165 é o raio exterior, tamanho de referencial em metros 

        # Pose da câmara em relação ao heliponto (NED) e atitude da câmara (FRD)
        n_, e_, d_ = out["position_ned_m"]
        roll, pitch, yaw = out["attitude_deg"]
        put(frame, f"N {n_*100:+7.1f}  E {e_*100:+7.1f}  D {d_*100:+7.1f} cm   Alt {out['altitude_m']*100:5.1f} cm", 0)
        put(frame, f"Roll {roll:+6.1f}  Pitch {pitch:+6.1f}  Yaw {yaw:+6.1f} (graus)", 1)
        put(frame, f"Reproj {out['reproj_px']:.2f} px   Pontos {out['n_valid']}/12", 2)
        
        alt = out["alt_reproj_px"]
        if alt is not None and alt < 1.2 * out["reproj_px"]:   
            put(frame, "POSE AMBIGUA", 3, (0, 165, 255))
    else:
        put(frame, "H nao detetado", 0, (0, 0, 255))
    if espelhada:
        # Nenhuma pose com a câmara acima do H explica estes pontos (seria a câmara 'atrás' do papel)
        put(frame, "NUMERACAO ESPELHADA (YOLO) - pose rejeitada", 4, (0, 0, 255))

    put(frame, f"{fps:.0f} FPS   |   [q] Sair", 5, (0, 255, 255))

    cv.imshow("Pose do H", frame)
    
    if cv.waitKey(1) & 0xFF == ord("q"):
        break
        
    fps = 0.9 * fps + 0.1 / max(time.perf_counter() - t0, 1e-6)

cap_stream.stop()
cv.destroyAllWindows()