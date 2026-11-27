"""Biblioteca de pose do H: modelo 3D, PnP (IPPE), conversão para NED/FRD e Viterbi.

Referenciais (os mesmos do gerador data/generate_dataset_v5/gen_synthetic_v5.py):
  - Heliponto NED: N = topo do H, E = direita do H, D = para o chão.
  - Alvo T (usado no PnP/OpenCV): X = E, Y = -N, Z = D   ->  X_T = M @ X_NED.
  - Câmara OpenCV: x = direita da imagem, y = baixo da imagem, z = eixo ótico.
  - Corpo da câmara FRD: F = topo da imagem, R = direita da imagem, D = eixo ótico
    (câmara a nadir, topo da imagem = frente)  ->  X_cam = M @ X_FRD.
  - PnP: X_cam = R @ X_T + t.
  - Atitude: 3-2-1, R_NED<-FRD = Rz(yaw) Ry(pitch) Rx(roll) = M.T @ R.T @ M.
  - Posição da câmara no heliponto (NED, m): M.T @ (-R.T @ t). Altitude = -D.
"""
import numpy as np
import cv2 as cv

# NED -> T e FRD -> câmara OpenCV (a mesma matriz nos dois casos)
M = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# ---------- Modelo 3D do H (medido no alvo impresso, em metros) ----------
W, HT, T, C = 0.066, 0.0825, 0.0165, 0.0165

def h_model(W=W, HT=HT, T=T, C=C):
    """Cria os 12 pontos 3D do H no referencial T (Z=0; X=E, Y=-N).
    Ordem dos cantos: do canto sup. esq. no sentido horário (igual às anotações)."""
    w, h, c = W / 2, HT / 2, C / 2
    pts = [(-w, -h), (-w + T, -h), (-w + T, -c), (w - T, -c),
           (w - T, -h), (w, -h), (w, h), (w - T, h),
           (w - T, c), (-w + T, c), (-w + T, h), (-w, h)]
    return np.array([(x, y, 0.0) for x, y in pts], np.float32)

H_MODEL = h_model()

# ---------- Funções Auxiliares ----------
def rot_error_deg(Ra, Rb):
    """Calcula o ângulo de erro de rotação entre duas matrizes."""
    cosang = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))

def attitude_deg(R):
    """Atitude da câmara (FRD) em relação ao heliponto (NED): [roll, pitch, yaw] em graus, 3-2-1."""
    Rnb = M.T @ R.T @ M                                   # R_NED<-FRD
    roll = np.arctan2(Rnb[2, 1], Rnb[2, 2])
    pitch = -np.arcsin(np.clip(Rnb[2, 0], -1.0, 1.0))
    yaw = np.arctan2(Rnb[1, 0], Rnb[0, 0])
    return np.degrees([roll, pitch, yaw])

def position_ned(R, t):
    """Posição da câmara no referencial NED do heliponto, em metros."""
    return M.T @ (-R.T @ np.asarray(t, float).reshape(3))

def pose_ned(R, t):
    """Grandezas da pose no formato das anotações (poses/*.json do gerador)."""
    p = position_ned(R, t)
    return {"attitude_deg": attitude_deg(R),    # roll, pitch, yaw da câmara (FRD) vs NED
            "position_ned_m": p,                # N, E, D da câmara
            "altitude_m": float(-p[2])}

def _signed_area(xy):
    x, y = np.asarray(xy, float)[:, 0], np.asarray(xy, float)[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

_AREA_REF = _signed_area(h_model()[:, :2])     # sinal da numeração vista de frente (x dir., y baixo)

def numeracao_espelhada(pts2d):
    """True se os 12 pontos estiverem numerados ao espelho (esquerda <-> direita).

    Uma câmara que vê o H de frente nunca inverte o sentido da numeração na imagem. Se
    estiver invertido, nenhuma pose com a câmara acima do heliponto explica os pontos:
    o PnP só os encaixa com a câmara 'atrás' do papel (altitude < 0, roll ~180°).
    Devolve None se faltar algum dos 12 pontos.
    """
    pts2d = np.asarray(pts2d, float).reshape(-1, 2)
    if len(pts2d) != 12 or not np.isfinite(pts2d).all():
        return None
    return bool(np.sign(_signed_area(pts2d)) != np.sign(_AREA_REF))

def draw_ned_axes(img, K, dist, rvec, tvec, length=0.03):
    """Desenha os eixos N (vermelho), E (verde) e D (azul) do heliponto na imagem."""
    pts = np.array([[0, 0, 0], [0, -length, 0], [length, 0, 0], [0, 0, length]], np.float32)  # em T
    uv, _ = cv.projectPoints(pts, np.asarray(rvec, float), np.asarray(tvec, float), K, dist)
    o, n, e, d = [tuple(int(round(v)) for v in q) for q in uv.reshape(-1, 2)]
    for q, col, lbl in ((n, (0, 0, 255), "N"), (e, (0, 255, 0), "E"), (d, (255, 0, 0), "D")):
        cv.arrowedLine(img, o, q, col, 2, cv.LINE_AA, tipLength=0.15)
        cv.putText(img, lbl, (q[0] + 4, q[1] - 4), cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

def _fisicamente_valida(rvec, tvec):
    """O H tem de estar à frente da câmara (t_z > 0) e a câmara acima do heliponto (altitude > 0).

    Uma solução com altitude < 0 é a câmara 'atrás' do papel: acontece quando a numeração
    dos pontos vem espelhada, e dá o pitch com o sinal trocado e o eixo D virado para a câmara.
    """
    t = np.asarray(tvec, float).ravel()
    R = cv.Rodrigues(np.asarray(rvec, float))[0]
    return t[2] > 0 and position_ned(R, t)[2] < 0

def _reproj_rmse(obj, img, rvec, tvec, K, dist):
    """Calcula o erro médio de reprojeção em pixéis."""
    proj, _ = cv.projectPoints(obj, rvec, tvec, K, dist)
    d = proj.reshape(-1, 2) - img
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))

# ---------- Função principal de estimativa de pose ----------
def estimate_pose(pts2d, conf, K, dist, prev=None, obj=None,
                  conf_thr=0.5, min_pts=4):
    """Estima a pose 3D do alvo a partir dos pontos 2D detetados e respetivas confianças."""
    obj = H_MODEL if obj is None else obj
    pts2d = np.asarray(pts2d, np.float32).reshape(-1, 2)
    conf = np.asarray(conf, np.float32).reshape(-1)

    # Filtrar apenas pontos válidos que cumprem o limiar de confiança
    valid = (np.isfinite(pts2d).all(axis=1) & np.isfinite(conf)
             & (conf >= conf_thr))
    out = {"success": False, "n_valid": int(valid.sum()),
           "espelhada": numeracao_espelhada(np.where(valid[:, None], pts2d, np.nan))}
    if valid.sum() < min_pts:
        return out

    o = np.ascontiguousarray(obj[valid])
    p = np.ascontiguousarray(pts2d[valid])

    # 1) O IPPE devolve duas soluções possíveis para alvos planos
    n, rvecs, tvecs, _ = cv.solvePnPGeneric(o, p, K, dist,
                                            flags=cv.SOLVEPNP_IPPE)
    if n == 0:
        return out

    # 2) Refinar cada solução candidata e calcular o erro de reprojeção
    cands = []
    for r, t in zip(rvecs, tvecs):
        r, t = cv.solvePnPRefineLM(o, p, K, dist, r.copy(), t.copy())
        if _fisicamente_valida(r, t):              # alvo à frente da câmara e câmara acima do chão
            cands.append((r, t, _reproj_rmse(o, p, r, t, K, dist)))
    if not cands:
        return out

    # 3) Escolher a melhor: menor erro ou mais próxima do frame anterior (suavização temporal)
    best = min(range(len(cands)), key=lambda i: cands[i][2])
    if prev is not None and prev.get("success") and len(cands) > 1:
        Rp = prev["R"]
        near = min(range(len(cands)),
                   key=lambda i: rot_error_deg(Rp, cv.Rodrigues(cands[i][0])[0]))
        # Aceita a solução vizinha se o erro de reprojeção não for muito pior
        if cands[near][2] <= 2 * cands[best][2] + 1.0:
            best = near

    r, t, rp = cands[best]
    R, _ = cv.Rodrigues(r)
    alt = [c[2] for i, c in enumerate(cands) if i != best]
    out.update(success=True, rvec=r.ravel(), tvec=t.ravel(), R=R,
               **pose_ned(R, t),                      # atitude, posição NED e altitude
               reproj_px=rp,
               alt_reproj_px=alt[0] if alt else None)  # Erro da solução alternativa (indica ambiguidade se perto)
    return out

def get_candidates(pts2d, conf, K, dist, obj=None, conf_thr=0.5, min_pts=4):
    """Devolve todas as soluções candidatas refinadas do IPPE, sem escolher a melhor."""
    obj = H_MODEL if obj is None else obj
    pts2d = np.asarray(pts2d, np.float32).reshape(-1, 2)
    conf = np.asarray(conf, np.float32).reshape(-1)
    valid = (np.isfinite(pts2d).all(axis=1) & np.isfinite(conf)
             & (conf >= conf_thr))
    if valid.sum() < min_pts:
        return []
    o = np.ascontiguousarray(obj[valid])
    p = np.ascontiguousarray(pts2d[valid])
    n, rvecs, tvecs, _ = cv.solvePnPGeneric(o, p, K, dist,
                                            flags=cv.SOLVEPNP_IPPE)
    cands = []
    for r, t in zip(rvecs, tvecs):
        r, t = cv.solvePnPRefineLM(o, p, K, dist, r.copy(), t.copy())
        if _fisicamente_valida(r, t):
            R = cv.Rodrigues(r)[0]
            cands.append({"rvec": r.ravel(), "tvec": t.ravel(), "R": R,
                          **pose_ned(R, t),
                          "reproj_px": _reproj_rmse(o, p, r, t, K, dist)})
    return cands

def track_viterbi(cands_seq, lam=0.02):
    """Aplica o algoritmo de Viterbi para escolher a melhor sequência de poses
    ao longo do tempo, minimizando o erro de reprojeção e saltos bruscos de rotação."""
    idx = [i for i, c in enumerate(cands_seq) if c]
    choice = [None] * len(cands_seq)
    if not idx:
        return choice
    cost = [c["reproj_px"] for c in cands_seq[idx[0]]]
    back = []
    for a, b in zip(idx[:-1], idx[1:]):
        new, bp = [], []
        for cb in cands_seq[b]:
            tr = [cost[j] + lam * rot_error_deg(ca["R"], cb["R"])
                  for j, ca in enumerate(cands_seq[a])]
            j = int(np.argmin(tr))
            bp.append(j)
            new.append(tr[j] + cb["reproj_px"])
        cost = new
        back.append(bp)
    k = int(np.argmin(cost))
    for f in range(len(idx) - 1, -1, -1):
        choice[idx[f]] = k
        if f > 0:
            k = back[f - 1][k]
    return choice