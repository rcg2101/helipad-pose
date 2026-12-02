"""Corre o PnP (pose_h_lib.py) sobre os keypoints ANOTADOS de um dataset e compara com as poses anotadas.

Formato esperado (o do gerador v5):
    <DATASET>/meta.json                    K e image_size (se não existir, usa CAMERA_NAME)
    <DATASET>/labels/<SPLIT>/<nome>.txt    linha YOLO-pose: classe cx cy w h + 12 x (x y v), normalizado
    <DATASET>/poses/<SPLIT>/<nome>.json    attitude_deg, position_ned_m, altitude_m, R, t_m (opcional)
    <DATASET>/images/<SPLIT>/<nome>.jpg    só para as imagens de debug (opcional)

Sem poses/ (por exemplo, um /test real sem pose de referência), mostra só o erro de reprojeção
e as imagens de debug.

Corre sem argumentos:  python src/pnp/debug_pose/teste_dataset.py
Imagens de debug em src/pnp/debug_pose/out/<dataset>_<split>/.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
sys.path.insert(0, str(BASE.parent))                                  # src/pnp
import pose_h_lib as P

# ------------------------------- Configuração -------------------------------
DATASET = ROOT / "data" / "dataset_v5"
SPLIT = "train"
CAMERA_NAME = "pc_bea.npz"   # só usado se o dataset não tiver meta.json (fica em src/pnp)
MAX_IMAGENS = None           # None = todas
N_DEBUG = 30                 # nº de imagens de debug a gravar (as piores primeiro)
MIN_PONTOS = 4               # mínimo de keypoints anotados (v > 0) para correr o PnP
AMBIGUA_DEG = 5.0            # erro de rotação acima disto = PnP escolheu a outra solução do IPPE
# -----------------------------------------------------------------------------


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def carregar_camara():
    meta = DATASET / "meta.json"
    if meta.is_file():
        m = json.loads(meta.read_text(encoding="utf-8"))
        return np.array(m["K"], float), np.zeros(5), tuple(m["image_size"]), "meta.json"
    cam = np.load(BASE.parent / CAMERA_NAME)
    return cam["K"], cam["dist"], tuple(int(v) for v in cam["size"]), CAMERA_NAME


def ler_label(path, iw, ih):
    linhas = [l for l in path.read_text().splitlines() if l.strip()]
    if not linhas:
        return None, None
    v = np.array(linhas[0].split(), float)
    kp = v[5:].reshape(-1, 3)
    return kp[:, :2] * [iw, ih], kp[:, 2]


def desenhar(nome, pts, vis, out, gt, K, dist, iw, ih, destino):
    """Imagem de debug: keypoints anotados, eixos NED do PnP e texto PnP vs anotação."""
    img_path = next((DATASET / "images" / SPLIT).glob(f"{nome}.*"), None)
    img = cv.imread(str(img_path)) if img_path else None
    if img is None:
        img = np.full((ih, iw, 3), 200, np.uint8)
    for i, (p, v) in enumerate(zip(pts, vis)):
        if v > 0:
            q = tuple(int(round(c)) for c in p)
            cv.circle(img, q, 4, (0, 255, 0) if v == 2 else (0, 165, 255), -1)
            cv.putText(img, str(i), (q[0] + 5, q[1] - 5), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    linhas = [f"{nome}"]
    if out["success"]:
        P.draw_ned_axes(img, K, dist, out["rvec"], out["tvec"], 0.03)
        linhas.append(f"PnP:  rpy {np.round(out['attitude_deg'], 1)}  NED {np.round(out['position_ned_m'], 3)}")
    if gt is not None:
        linhas.append(f"anot: rpy {np.round(gt['attitude'], 1)}  NED {np.round(gt['pos'], 3)}")
    for k, l in enumerate(linhas):
        cv.putText(img, l, (10, 24 + 24 * k), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv.putText(img, l, (10, 24 + 24 * k), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv.imwrite(str(destino / f"{nome}.jpg"), img)


def resumo(nome, x, unidade):
    # Uma linha com mediana, p95 e máximo (ignora NaN)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return
    print(f"  {nome:<28} mediana {np.median(x):10.4f}   p95 {np.percentile(x, 95):10.4f}"
          f"   máx {x.max():10.4f} {unidade}")


def main():
    labels = sorted((DATASET / "labels" / SPLIT).glob("*.txt"))
    if not labels:
        raise FileNotFoundError(f"Sem labels em {DATASET / 'labels' / SPLIT}")
    if MAX_IMAGENS:
        labels = labels[:MAX_IMAGENS]
    K, dist, (iw, ih), origem_K = carregar_camara()
    tem_poses = (DATASET / "poses" / SPLIT).is_dir()
    print(f"dataset: {DATASET} [{SPLIT}]  |  {len(labels)} labels  |  K de {origem_K}"
          f"  |  poses anotadas: {'sim' if tem_poses else 'não'}")

    # PnP sobre os keypoints anotados de cada label e comparação com a pose real (se houver)
    linhas = []
    for lp in labels:
        pts, vis = ler_label(lp, iw, ih)
        if pts is None or (vis > 0).sum() < MIN_PONTOS:
            continue
        out = P.estimate_pose(pts, (vis > 0).astype(np.float32), K, dist)
        if not out["success"]:
            continue
        r = {"nome": lp.stem, "pts": pts, "vis": vis, "out": out, "reproj": out["reproj_px"], "gt": None}
        pj = DATASET / "poses" / SPLIT / f"{lp.stem}.json"
        if pj.is_file():
            js = json.loads(pj.read_text(encoding="utf-8"))
            att = np.array([js["attitude_deg"][k] for k in ("roll", "pitch", "yaw")])
            pos = np.array(js["position_ned_m"])
            r["gt"] = {"attitude": att, "pos": pos}
            r["e_rot"] = P.rot_error_deg(np.array(js["R"]), out["R"])
            r["e_att"] = np.abs(wrap180(out["attitude_deg"] - att))
            r["e_pos_mm"] = np.abs(out["position_ned_m"] - pos) * 1000
            r["e_alt_mm"] = abs(out["altitude_m"] - js["altitude_m"]) * 1000
            r["dist"] = float(js["distance_m"])
        linhas.append(r)

    print(f"PnP com sucesso em {len(linhas)} imagens (>= {MIN_PONTOS} keypoints anotados)\n")
    resumo("reprojeção", [r["reproj"] for r in linhas], "px")
    # Erros só nas não ambíguas; as ambíguas (IPPE escolheu a outra solução) listam-se à parte
    com_gt = [r for r in linhas if r["gt"] is not None]
    if com_gt:
        amb = [r for r in com_gt if r["e_rot"] > AMBIGUA_DEG]
        ok = [r for r in com_gt if r["e_rot"] <= AMBIGUA_DEG]
        print(f"\n  comparação com poses/*.json ({len(com_gt)} imagens; {len(amb)} com a solução ambígua do IPPE"
              f" — erro de rotação > {AMBIGUA_DEG}°):")
        for nome, k, u in (("roll", 0, "°"), ("pitch", 1, "°"), ("yaw", 2, "°")):
            resumo(f"|erro {nome}|", [r["e_att"][k] for r in ok], u)
        for nome, k in (("N", 0), ("E", 1), ("D", 2)):
            resumo(f"|erro {nome}|", [r["e_pos_mm"][k] for r in ok], "mm")
        resumo("|erro altitude|", [r["e_alt_mm"] for r in ok], "mm")
        resumo("|erro pos.| / distância", [r["e_pos_mm"].max() / 10 / r["dist"] for r in ok], "%")
        if amb:
            print(f"\n  ambíguas (o IPPE escolheu a outra solução; normal com o H pequeno ou quase de frente):")
            for r in sorted(amb, key=lambda r: -r["e_rot"])[:10]:
                print(f"    {r['nome']}: erro rotação {r['e_rot']:.1f}°, distância {r['dist']:.2f} m,"
                      f" reproj {r['reproj']:.3f} px, alt. {r['out']['alt_reproj_px']:.3f} px")

    # Guarda as N_DEBUG piores (maior erro de rotação, depois reprojeção)
    if N_DEBUG:
        destino = BASE / "out" / f"{DATASET.name}_{SPLIT}"
        destino.mkdir(parents=True, exist_ok=True)
        ordem = sorted(linhas, key=lambda r: -(r.get("e_rot", 0) * 1000 + r["reproj"]))
        for r in ordem[:N_DEBUG]:
            desenhar(r["nome"], r["pts"], r["vis"], r["out"], r["gt"], K, dist, iw, ih, destino)
        print(f"\nimagens de debug (as {min(N_DEBUG, len(ordem))} piores) em {destino}")


if __name__ == "__main__":
    main()
