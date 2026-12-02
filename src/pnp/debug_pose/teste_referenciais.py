"""Confirma que o PnP (pose_h_lib.py) devolve a pose da câmara em NED/FRD, como as anotações do v5.

A "verdade" é construída de raiz só com as definições de aviação, sem usar a matriz M
nem nenhuma função do pose_h_lib ou do gerador:
  - heliponto NED: N = topo do H, E = direita do H, D = para o chão;
  - câmara FRD: F = topo da imagem, R = direita da imagem, D = eixo ótico;
  - atitude 3-2-1: R_NED<-FRD = Rz(yaw) Ry(pitch) Rx(roll).

Corre sem argumentos:  python src/pnp/debug_pose/teste_referenciais.py
Imagens de debug em src/pnp/debug_pose/out/referenciais/.
"""
import math
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
sys.path.insert(0, str(BASE.parent))                                  # src/pnp
import pose_h_lib as P

# ------------------------------- Configuração -------------------------------
N_ALEATORIAS = 3000          # poses aleatórias na parte 2
SEED = 0
GUARDAR_IMAGENS = True
OUT_DIR = BASE / "out" / "referenciais"
WIDTH, HEIGHT, HFOV = 1280, 720, 70.0     # câmara sintética (igual ao gerador v5)
TOL_ANG, TOL_POS_MM = 0.01, 0.1           # tolerâncias para PASSA/FALHA
TOL_POS_REL = 1e-4                        # erro de posição / distância (o PnP usa float32)
# -----------------------------------------------------------------------------

f = (WIDTH / 2) / math.tan(math.radians(HFOV) / 2)
K = np.array([[f, 0, WIDTH / 2], [0, f, HEIGHT / 2], [0, 0, 1.0]])
DIST = np.zeros(5)


# --------------------- verdade independente (aviação) ------------------------
def rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def R_ned_frd(roll, pitch, yaw):
    return rz(math.radians(yaw)) @ ry(math.radians(pitch)) @ rx(math.radians(roll))

# câmara OpenCV a partir de FRD: x = Direita, y = -Frente (baixo na imagem), z = Baixo
CAM_FROM_FRD = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)

# vértices do H em NED: no desenho (P.H_MODEL) x = direita, y = baixo  ->  N = -y, E = x
H_NED = np.c_[-P.H_MODEL[:, 1], P.H_MODEL[:, 0], np.zeros(12)].astype(float)


def projetar(att, pos_ned, numeracao=None):
    """Pontos 2D dos 12 vértices para a câmara em pos_ned (NED, m) com atitude att (graus)."""
    Rnb = R_ned_frd(*att)
    Xc = (CAM_FROM_FRD @ Rnb.T @ (H_NED - np.asarray(pos_ned, float)).T).T
    uv = (K @ Xc.T).T
    uv = uv[:, :2] / uv[:, 2:]
    return uv if numeracao is None else uv[numeracao]


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def angulo_topo_imagem(uv):
    """Ângulo do topo do H (vértices 0,1,4,5) na imagem: 0 = para cima, + = rodado para a direita."""
    d = uv[[0, 1, 4, 5]].mean(0) - uv[[6, 7, 10, 11]].mean(0)
    return math.degrees(math.atan2(d[0], -d[1]))


def desenhar(nome, uv, out, texto):
    """H projetado com os vértices numerados, eixos do PnP e texto."""
    img = np.full((HEIGHT, WIDTH, 3), 235, np.uint8)
    cv.fillPoly(img, [np.round(uv).astype(np.int32)], (40, 40, 40))
    for i, p in enumerate(uv):
        q = tuple(int(round(v)) for v in p)
        cv.circle(img, q, 5, (0, 200, 255), -1)
        cv.putText(img, str(i), (q[0] + 6, q[1] - 6), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 255), 2)
    if out.get("success"):
        P.draw_ned_axes(img, K, DIST, out["rvec"], out["tvec"], 0.04)
    for k, line in enumerate(texto):
        cv.putText(img, line, (10, 28 + 26 * k), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv.putText(img, "eixos do PnP: N vermelho, E verde, D azul | topo da imagem = frente (F)",
               (10, HEIGHT - 12), cv.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(OUT_DIR / f"{nome}.png"), img)


def comparar(att, pos, uv):
    """PnP sobre os pontos projetados; devolve o resultado e os erros máximos de atitude (°) e posição (mm)."""
    out = P.estimate_pose(uv, np.ones(12), K, DIST)
    if not out["success"]:
        return out, np.inf, np.inf
    e_att = float(np.abs(wrap180(out["attitude_deg"] - np.asarray(att))).max())
    e_pos = float(np.abs(out["position_ned_m"] - np.asarray(pos)).max() * 1000)
    return out, e_att, e_pos


falhas = 0
def check(ok, msg):
    global falhas
    falhas += not ok
    print(f"  [{'PASSA' if ok else 'FALHA'}] {msg}")


# =========================== 1) casos com sentido físico ===========================
print("1) Casos de sentido físico (imagem 1280x720, centro = (640, 360))")
cx, cy = WIDTH / 2, HEIGHT / 2
casos = [
    # nome, (roll, pitch, yaw), posição NED da câmara, teste sobre a imagem, descrição do esperado
    ("nivelado_yaw0", (0, 0, 0), (0, 0, -0.25),
     lambda uv: abs(uv.mean(0)[0] - cx) < 1 and abs(uv.mean(0)[1] - cy) < 1 and abs(angulo_topo_imagem(uv)) < 0.1,
     "H no centro, topo do H para cima"),
    ("yaw+30_nariz_para_E", (0, 0, 30), (0, 0, -0.25),
     lambda uv: abs(angulo_topo_imagem(uv) + 30) < 0.1, "topo do H roda -30° (o mundo roda ao contrário)"),
    ("camara_a_Sul", (0, 0, 0), (-0.08, 0, -0.25),
     lambda uv: uv.mean(0)[1] < cy - 50, "H acima do centro (está à frente/Norte)"),
    ("camara_a_Este", (0, 0, 0), (0, 0.08, -0.25),
     lambda uv: uv.mean(0)[0] < cx - 50, "H à esquerda (está a Oeste)"),
    ("pitch+20_nariz_para_cima", (0, 20, 0), (0, 0, -0.25),
     lambda uv: uv.mean(0)[1] > cy + 50, "H abaixo do centro (a câmara olha para a frente)"),
    ("roll+20_asa_dir_em_baixo", (20, 0, 0), (0, 0, -0.25),
     lambda uv: uv.mean(0)[0] > cx + 50, "H à direita (a câmara olha para a esquerda)"),
    ("misto", (10, -15, 40), (0.03, 0.06, -0.24), lambda uv: True, "(só compara com o PnP)"),
]
# Para cada caso: a imagem faz sentido? o PnP recupera a atitude, a posição e a altitude?
for nome, att, pos, teste, esperado in casos:
    uv = projetar(att, pos)
    out, e_att, e_pos = comparar(att, pos, uv)
    print(f"- {nome}: atitude {att}, posição NED {pos}")
    check(teste(uv), f"imagem: {esperado}")
    check(e_att < TOL_ANG and e_pos < TOL_POS_MM,
          f"PnP: atitude {np.round(out.get('attitude_deg', np.nan), 2)}, posição {np.round(out.get('position_ned_m', np.nan), 4)}"
          f"  (erro {e_att:.1e}°, {e_pos:.1e} mm)")
    check(abs(out["altitude_m"] - (-pos[2])) * 1000 < TOL_POS_MM, f"altitude {out['altitude_m']:.4f} m")
    if GUARDAR_IMAGENS:
        desenhar(nome, uv, out, [f"verdade: roll {att[0]} pitch {att[1]} yaw {att[2]} | NED {pos}",
                                 f"PnP:     rpy {np.round(out['attitude_deg'], 1)} | NED {np.round(out['position_ned_m'], 3)}"])

# =========================== 2) poses aleatórias ===========================
print(f"\n2) {N_ALEATORIAS} poses aleatórias (|roll|,|pitch| <= 55°, |yaw| < 90°, tilt <= 65°, 0.2-6 m)")
rng = np.random.default_rng(SEED)
e_att_max = e_pos_max = e_alt_max = 0.0
n = 0
while n < N_ALEATORIAS:
    # Atitude aleatória (rejeita inclinação > 65°) e distância uniforme em log
    att = (rng.uniform(-55, 55), rng.uniform(-55, 55), rng.uniform(-89, 89))
    Rnb = R_ned_frd(*att)
    if math.degrees(math.acos(Rnb[2, 2])) > 65:
        continue
    d = math.exp(rng.uniform(math.log(0.2), math.log(6)))
    # o H aparece num ponto aleatório da imagem: posição = -d * (direção do raio em NED)
    ray_cam = np.linalg.inv(K) @ [rng.uniform(0.15, 0.85) * WIDTH, rng.uniform(0.15, 0.85) * HEIGHT, 1]
    ray_ned = Rnb @ CAM_FROM_FRD.T @ (ray_cam / np.linalg.norm(ray_cam))
    pos = -d * ray_ned
    if pos[2] >= -0.05:                     # câmara tem de estar acima do chão
        continue
    # Guarda o pior erro de todas as poses
    uv = projetar(att, pos)
    out, e_att, e_pos = comparar(att, pos, uv)
    e_att_max = max(e_att_max, e_att)
    e_pos_max = max(e_pos_max, e_pos / 1000 / d)                     # relativo à distância
    e_alt_max = max(e_alt_max, abs(out["altitude_m"] + pos[2]) / d)
    n += 1
check(e_att_max < TOL_ANG, f"erro máximo de atitude: {e_att_max:.2e}°")
check(e_pos_max < TOL_POS_REL, f"erro máximo de posição NED: {e_pos_max * 1000:.2e} mm por metro de distância")
check(e_alt_max < TOL_POS_REL, f"erro máximo de altitude: {e_alt_max * 1000:.2e} mm por metro de distância")

# mesma verdade, agora contra as funções do gerador v5 (se estiver disponível)
try:
    sys.path.insert(0, str(ROOT / "data" / "generate_dataset_v5"))
    import gen_synthetic_v5 as G
    e = max(np.abs(G.att_to_R(*a) - P.M @ R_ned_frd(*a).T @ P.M.T).max()
            for a in rng.uniform(-80, 80, (500, 3)))
    check(e < 1e-12, f"gerador v5: att_to_R igual à definição de aviação (máx |dif| = {e:.1e})")
except ImportError as exc:
    print(f"  (gerador v5 não importado: {exc})")

# =========================== 3) numeração perto de yaw ±90° ===========================
print("\n3) Numeração perto de yaw = ±90° (o H rodado 180° é igual a si próprio)")
print("   Regra das anotações v5: a numeração corresponde a |yaw| <= 90° (o gerador só usa |yaw| <= 80°).")
print("   Regra do classical: o topo do H fica a menos de 90° da vertical NA IMAGEM.")
print("   Rodar o H 180° troca o vértice i pelo (i + 6) % 12.\n")
RODA_180 = (np.arange(12) + 6) % 12
print(f"   {'atitude (r, p, y)':<20}{'yaw PnP (regra v5)':>20}{'topo na imagem':>17}{'classical = v5?':>17}")
for rp, yaws in (((0, 0), (80, 88, 92, 100, 120)), ((0, 40), (80, 92)), ((40, 0), (80, 92)),
                          ((-40, 40), (80, 100)), ((45, -45), (80, 100))):
    roll, pitch = rp
    for yaw in yaws:
        uv_true = projetar((roll, pitch, yaw), (0, 0, -0.25))
        # numeração segundo a regra v5: se |yaw| > 90, a anotação seria a do H rodado 180°
        uv_v5 = uv_true[RODA_180] if abs(wrap180(yaw)) > 90 else uv_true
        out = P.estimate_pose(uv_v5, np.ones(12), K, DIST)
        ang = angulo_topo_imagem(uv_v5)
        igual = abs(ang) <= 90
        print(f"   {str((roll, pitch, yaw)):<20}{out['attitude_deg'][2]:>20.1f}{ang:>16.1f}°{('sim' if igual else 'NÃO'):>17}")
        if GUARDAR_IMAGENS:
            desenhar(f"yaw_r{roll}_p{pitch}_y{yaw}", uv_v5, out,
                     [f"verdade: roll {roll} pitch {pitch} yaw {yaw}  (numeração regra v5)",
                      f"PnP yaw {out['attitude_deg'][2]:.1f}  | topo do H na imagem {ang:.1f}"])
print("\n   Com a regra v5, o yaw do PnP salta de +90° para -90° (a pose devolvida é a do H rodado 180°).")
print("   'NÃO' = o classical numeraria rodado 180° em relação à anotação (só com a câmara inclinada).")

# =========================== 4) numeração espelhada ===========================
print("\n4) Numeração espelhada (esquerda <-> direita, flip_idx): o H visto 'por trás' do papel")
FLIP = [5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6]
rng = np.random.default_rng(SEED + 1)
n_flag_certa = n_flag_esp = n_aceite_esp = 0
N4 = 500
# Numeração certa nunca deve ser marcada; a espelhada deve ser sempre marcada e rejeitada
for _ in range(N4):
    att = (rng.uniform(-45, 45), rng.uniform(-45, 45), rng.uniform(-89, 89))
    uv = projetar(att, -0.4 * (R_ned_frd(*att) @ CAM_FROM_FRD.T @ np.array([0, 0, 1.0])))
    n_flag_certa += bool(P.numeracao_espelhada(uv))
    n_flag_esp += bool(P.numeracao_espelhada(uv[FLIP]))
    n_aceite_esp += P.estimate_pose(uv[FLIP], np.ones(12), K, DIST)["success"]
check(n_flag_certa == 0, f"numeração certa nunca é marcada como espelhada ({n_flag_certa}/{N4})")
check(n_flag_esp == N4, f"numeração espelhada é sempre detetada ({n_flag_esp}/{N4})")
check(n_aceite_esp == 0, f"o PnP rejeita a pose 'atrás do papel' (aceites: {n_aceite_esp}/{N4})")
if GUARDAR_IMAGENS:
    desenhar("numeracao_espelhada_pitch-20", projetar((0, -20, 0), (0, 0, -0.25))[FLIP], {"success": False},
             ["verdade: pitch -20, mas os pontos vêm numerados ao espelho (flip_idx)",
              "PnP: rejeitada (só encaixava com a câmara atrás do papel: pitch +20, roll 180)"])

print(f"\n{'TUDO OK' if falhas == 0 else f'{falhas} FALHA(S)'}"
      + (f" | imagens em {OUT_DIR}" if GUARDAR_IMAGENS else ""))
sys.exit(1 if falhas else 0)
