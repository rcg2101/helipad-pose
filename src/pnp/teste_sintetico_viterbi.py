import numpy as np, cv2 as cv
from pathlib import Path
from pose_h_lib import H_MODEL, get_candidates, track_viterbi, rot_error_deg

# Nome do ficheiro de calibração (em src/pnp, gerado pelo calibrar_camara.py)
CAMERA_NAME = "pc_bea.npz"

# Carrega os parâmetros da câmara calibrada guardados anteriormente
cam = np.load(Path(__file__).resolve().parent / CAMERA_NAME)
K, dist = cam["K"], cam["dist"]

# Funções auxiliares para criar rotações nos eixos X, Y e Z
def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])

# Configuração da simulação: 20 trajetórias, 100 frames por trajetória, ruído de 1 píxel
rng = np.random.default_rng(1)
N_TRAJ, N_FR, SIGMA = 20, 100, 1.0
LAMS = [0.02, 0.1, 1.0] # Pesos de suavização para o Viterbi (o pose_webcam.py usa 1.0)

# Contadores para medir falhas de cada método
total = 0
f_base = 0
f_vit = {lam: 0 for lam in LAMS}

# Simula várias trajetórias no espaço 3D
for _ in range(N_TRAJ):
    cands_seq, R_gts = [], []
    
    # Cada trajetória tem uma sequência de frames (movimento contínuo)
    for k in range(N_FR):
        s = k / (N_FR - 1)
        # Rotação e translação reais do alvo em cada instante de tempo
        R_gt = (Rz(np.radians(30 * s)) @ Rx(np.radians(25 * np.sin(2*np.pi*s)))
                @ Ry(np.radians(20 * np.cos(2*np.pi*s))))
        t_gt = np.array([0.05*np.sin(2*np.pi*s), 0.02, 1.5 - 0.9*s])
        rvec_gt, _ = cv.Rodrigues(R_gt)

        # Projeta os pontos 3D para 2D e adiciona ruído realista
        proj, _ = cv.projectPoints(H_MODEL, rvec_gt, t_gt, K, dist)
        pts = proj.reshape(-1, 2) + rng.normal(0, SIGMA, (12, 2))
        conf = np.ones(12, np.float32)
        
        # Simula falhas aleatórias de deteção (pontos apagados / NaN) em até 2 cantos
        for i in rng.choice(12, rng.integers(0, 3), replace=False):
            pts[i], conf[i] = np.nan, 0.0

        # Recolhe todas as soluções candidatas (IPPE) para testar o Viterbi global
        c = get_candidates(pts, conf, K, dist)
        cands_seq.append(c)
        R_gts.append(R_gt)
        total += 1

        # Método 1: Baseline (escolhe sempre a menor reprojeção frame a frame, sem memória)
        if not c:
            f_base += 1
        else:
            b = min(c, key=lambda x: x["reproj_px"])
            f_base += rot_error_deg(R_gt, b["R"]) > 10

    # Método 2: Algoritmo de Viterbi (otimização global para toda a sequência de frames)
    for lam in LAMS:
        ch = track_viterbi(cands_seq, lam)
        for c, k, R_gt in zip(cands_seq, ch, R_gts):
            f_vit[lam] += (k is None) or rot_error_deg(R_gt, c[k]["R"]) > 10

# Mostra os resultados finais de erros e falhas (>10° de desvio) para cada método
print(f"baseline (reproj, frame a frame): {f_base}/{total} ({100*f_base/total:.1f}%)")
for lam in LAMS:
    print(f"Viterbi lam={lam:<5}:               {f_vit[lam]}/{total} ({100*f_vit[lam]/total:.1f}%)")
