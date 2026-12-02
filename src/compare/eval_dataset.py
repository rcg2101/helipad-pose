"""Métricas 1-3 no split de teste sintético, para Clássico+PnP e YOLO+PnP:
precisão da pose 3D, distância máxima de deteção e robustez a blur e oclusão.
A linha "anotado" corre o PnP nos keypoints anotados, que são exatos (sem ruído): serve para confirmar
os referenciais e o PnP, não para medir a precisão que se teria com pontos detetados.

Cada imagem com H fica numa de quatro classes:
    correta        posição <= 5% da distância e orientação <= 5°
    so_posicao     posição certa, orientação errada
    posicao_errada há pose, mas a posição está errada
    sem_pose       não detetou, ou o PnP falhou
"Posição" é o vetor câmara -> H (tvec), que não depende da orientação estimada. A posição NED da
câmara (e_ned) depende dela e é reportada à parte.

Corre sem argumentos (antes: make_test_split.py):  python src/compare/eval_dataset.py
Saídas em src/compare/results/: dataset.csv, dataset.txt e dataset.png.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detectors import ROOT, make_detector
from pose_h_lib import T as TRACO_M, W as LARGURA_H_M, estimate_pose, get_candidates, rot_error_deg

sys.path.insert(0, str(ROOT / "data" / "generate_dataset_v5"))
from gen_synthetic_v5 import motion_kernel

# ------------------------------- Configuração -------------------------------
DATASET, SPLIT = ROOT / "data" / "dataset_test", "test"
RESULTS = Path(__file__).resolve().parent / "results"
DEVICE = 0                     # device do YOLO: "cpu" ou 0 (não muda os resultados, só o tempo)
ROT_OK_DEG = 5.0                   # orientação certa: erro <= isto
POS_OK_PCT = 5.0                   # posição certa: erro <= isto (% da distância)
BLUR_NIVEIS = [0, 0.5, 1, 2, 3]    # comprimento do motion blur, em larguras do traço do H
OCC_NIVEIS = [0, 1, 2, 3, 4]       # nº de vértices tapados
OCC_RAIO = 0.45                    # raio de cada disco, em fração da distância ao vértice mais próximo
VARRIMENTO_N, VARRIMENTO_DIST = 300, 2.5    # imagens limpas usadas no blur/oclusão, até esta distância (m)
CLASSES = ["correta", "so_posicao", "posicao_errada", "sem_pose"]
# -----------------------------------------------------------------------------


def ler_gt(nome):
    """Ground truth de uma imagem, ou None se não tiver H."""
    pose = DATASET / "poses" / SPLIT / f"{nome}.json"
    if not pose.is_file():
        return None
    js = json.loads(pose.read_text(encoding="utf-8"))
    label = (DATASET / "labels" / SPLIT / f"{nome}.txt").read_text().split()
    kp = np.array(label[5:], float).reshape(12, 3)
    w, h = json.loads((DATASET / "meta.json").read_text(encoding="utf-8"))["image_size"]
    vis = kp[:, 2].astype(int)               # 2 = visível, 1 = tapado, 0 = fora da imagem
    return {"kp": np.where(vis[:, None] > 0, kp[:, :2] * [w, h], np.nan).astype(np.float32), "vis": vis,
            "R": np.array(js["R"]), "t": np.array(js["t_m"]), "ned": np.array(js["position_ned_m"]),
            "att": np.array([js["attitude_deg"][k] for k in ("roll", "pitch", "yaw")]),
            "alt": js["altitude_m"], "distancia": js["distance_m"],
            "blur_x": js["blur_x"] if js["blur_px"] >= 1 else 0.0,    # o gerador não aplica blur < 1 px
            "limpa": bool(js["blur_px"] < 1 and (vis == 2).all())}    # sem blur nem H tapado/cortado


def avaliar(pts, conf, gt, K, dist):
    """PnP sobre os pontos de um detetor e comparação com o ground truth (colunas da tabela)."""
    out = estimate_pose(pts, conf, K, dist)
    r = {"detetado": out["n_valid"] >= 4, "pose": out["success"], "espelhada": out["espelhada"] is True}
    if gt is None:                           # imagem sem H: só interessa o falso positivo
        return r
    r.update(classe="sem_pose", pos_ok=False, correta=False)
    if not out["success"]:
        return r
    r["e_pos_cm"] = 100 * np.linalg.norm(out["tvec"] - gt["t"])
    r["e_pos_pct"] = r["e_pos_cm"] / gt["distancia"]             # cm / m = % da distância
    r["e_ned_cm"] = 100 * np.linalg.norm(out["position_ned_m"] - gt["ned"])
    r["e_alt_cm"] = 100 * abs(out["altitude_m"] - gt["alt"])
    r["e_rot"] = rot_error_deg(gt["R"], out["R"])
    for nome, erro in zip(("e_roll", "e_pitch", "e_yaw"), out["attitude_deg"] - gt["att"]):
        r[nome] = abs((erro + 180) % 360 - 180)
    r["pos_ok"] = r["e_pos_pct"] <= POS_OK_PCT
    r["correta"] = r["pos_ok"] and r["e_rot"] <= ROT_OK_DEG
    r["classe"] = "correta" if r["correta"] else "so_posicao" if r["pos_ok"] else "posicao_errada"
    if r["classe"] == "so_posicao":          # quão grave é a orientação errada
        r["yaw_certo"] = r["e_yaw"] <= ROT_OK_DEG       # só o roll/pitch está mal
        # o H é simétrico: com a numeração trocada em 6 a pose sai rodada 180°
        r["rodado_180"] = rot_error_deg(gt["R"] @ np.diag([-1.0, -1.0, 1.0]), out["R"]) <= ROT_OK_DEG
        # a outra solução do IPPE estava certa (um filtro temporal pode recuperá-la)
        r["outra_ippe_certa"] = any(rot_error_deg(gt["R"], c["R"]) <= ROT_OK_DEG
                                    for c in get_candidates(pts, conf, K, dist))
    return r


def perturbar(img, gt, teste, k, traco_px, angulo, vertices, cinza):
    """Aplica motion blur (k larguras de traço) ou tapa k vértices com discos."""
    if teste == "blur":
        kernel = motion_kernel(k * traco_px, angulo)
        return img if kernel is None else cv.filter2D(img, -1, kernel)
    img = img.copy()
    for v in vertices[:k]:
        # raio abaixo de metade da distância ao vértice mais próximo, para tapar só este
        vizinho = np.sort(np.linalg.norm(gt["kp"] - gt["kp"][v], axis=1))[1]
        cv.circle(img, tuple(int(c) for c in gt["kp"][v]), max(2, int(OCC_RAIO * vizinho)), (cinza,) * 3, -1)
    return img


def correr():
    """Corre os detetores em todo o split e no varrimento controlado; devolve uma linha por avaliação."""
    meta = json.loads((DATASET / "meta.json").read_text(encoding="utf-8"))
    K, dist = np.array(meta["K"]), np.zeros(5)
    detetores = {"classico": make_detector("classico"), "yolo": make_detector("yolo", DEVICE)}
    linhas, limpas, excluidas = [], [], 0

    def juntar(nome_img, detetor, teste, nivel, gt, pts, conf):
        # Uma linha da tabela: dados da imagem + resultado do avaliar()
        info = {} if gt is None else {"distancia": gt["distancia"], "blur_x": gt["blur_x"], "limpa": gt["limpa"],
                                      "n_tapados": int((gt["vis"] == 1).sum()),
                                      "inclinacao": np.abs(gt["att"][:2]).max()}   # maior de |roll|, |pitch|
        linhas.append({"imagem": nome_img, "detetor": detetor, "teste": teste, "nivel": nivel,
                       "com_h": gt is not None, **info, **avaliar(pts, conf, gt, K, dist)})

    # Split natural: anotado (só PnP) + os dois detetores em cada imagem
    imagens = sorted((DATASET / "images" / SPLIT).glob("*.jpg"))
    if not imagens:
        raise FileNotFoundError(f"Sem imagens em {DATASET} (corre o make_test_split.py)")
    for n, path in enumerate(imagens, 1):
        img, gt = cv.imread(str(path)), ler_gt(path.stem)
        if gt is not None and gt["alt"] <= 0.01:     # caso raro do gerador: câmara abaixo do chão
            excluidas += 1
            continue
        if gt is not None:
            juntar(path.stem, "anotado", "natural", 0, gt, gt["kp"], (gt["vis"] > 0).astype(np.float32))
            if gt["limpa"] and gt["distancia"] <= VARRIMENTO_DIST:
                limpas.append(path)
        for detetor, detect_h in detetores.items():
            juntar(path.stem, detetor, "natural", 0, gt, *detect_h(img))
        print(f"\rsplit: {n}/{len(imagens)}", end="", flush=True)

    # Varrimento controlado: as mesmas imagens perturbadas são dadas aos dois detetores
    rng = np.random.default_rng(0)
    escolhidas = sorted(rng.permutation(limpas)[:VARRIMENTO_N])
    for n, path in enumerate(escolhidas, 1):
        img, gt = cv.imread(str(path)), ler_gt(path.stem)
        traco_px = K[0, 0] * TRACO_M / gt["t"][2]
        angulo, cinza, vertices = rng.uniform(0, 180), int(rng.integers(0, 200)), rng.permutation(12)
        for teste, niveis in (("blur", BLUR_NIVEIS), ("oclusao", OCC_NIVEIS)):
            for k in niveis:
                pert = perturbar(img, gt, teste, k, traco_px, angulo, vertices, cinza)
                for detetor, detect_h in detetores.items():
                    juntar(path.stem, detetor, teste, k, gt, *detect_h(pert))
        print(f"\rblur/oclusão: {n}/{len(escolhidas)}   ", end="", flush=True)
    print(f"\n{excluidas} imagens excluídas (câmara abaixo do chão)")
    df = pd.DataFrame(linhas)
    df[["pos_ok", "correta"]] = df[["pos_ok", "correta"]].astype(float)   # NaN nas imagens sem H
    return df


def pct(grupo, colunas=("detetado", "pos_ok", "correta")):
    """% de imagens de cada grupo em que cada coluna é verdadeira, e nº de imagens."""
    t = (100 * grupo[list(colunas)].mean().astype(float)).round(1)
    t["n"] = grupo.size()
    return t


def distancia_max(taxas, minimo, fx, d_ultima):
    """Fim do primeiro troço contínuo de intervalos (do perto para o longe) com taxa >= minimo."""
    # Primeiro intervalo acima do mínimo e avança enquanto continuar acima
    ok = (taxas >= minimo).to_numpy()
    if not ok.any():
        return {"ate_m": "-", "largura_H_px": "-"}
    i = int(ok.argmax())
    while i + 1 < len(ok) and ok[i + 1]:
        i += 1
    d = min(taxas.index[i][1].right, d_ultima)      # nunca além da imagem mais distante testada
    fim = " (fim da gama)" if i == len(ok) - 1 else ""
    return {"ate_m": f"{d:.2f}{fim}", "largura_H_px": round(fx * LARGURA_H_M / d)}


def relatorio(df):
    """Imprime e guarda as tabelas e a figura."""
    texto = []

    def mostrar(titulo, tabela):
        bloco = f"\n=== {titulo} ===\n{tabela.to_string()}"
        texto.append(bloco)
        print(bloco)

    natural = df[df.teste == "natural"]
    h = natural[natural.com_h].copy()

    # 1. Precisão da pose
    classes = pd.crosstab(h.detetor, h.classe, normalize="index").reindex(columns=CLASSES, fill_value=0)
    resumo = (100 * classes).round(1)
    resumo.insert(0, "detetado", (100 * h.groupby("detetor").detetado.mean().astype(float)).round(1))
    resumo["n"] = h.groupby("detetor").size()
    mostrar("1. Classes (% das imagens com H)", resumo)
    so_pos = h[h.classe == "so_posicao"]
    if len(so_pos):
        # astype(bool) antes de somar: somar np.bool_ numa coluna object dá um OU lógico, não conta
        g = so_pos[["yaw_certo", "rodado_180", "outra_ippe_certa"]].astype(bool).groupby(so_pos.detetor)
        causas = g.sum()
        causas.insert(0, "so_posicao", g.size())
        mostrar("'Posição certa, orientação errada': nº de imagens (as colunas não se excluem)", causas)
    if h.espelhada.any():
        mostrar("Numeração espelhada (nº de imagens)", h.groupby("detetor").espelhada.sum())
    # Erros em todas as imagens com pose e só nas comuns aos três (comparação justa)
    erros = ["e_pos_cm", "e_pos_pct", "e_ned_cm", "e_alt_cm", "e_rot", "e_roll", "e_pitch", "e_yaw"]
    com_pose = h[h.pose.astype(bool)]
    comuns = com_pose.groupby("imagem").detetor.nunique()
    comuns = comuns[comuns == 3].index
    for titulo, sub in (("todas as imagens com pose", com_pose),
                        (f"{len(comuns)} imagens com pose nos três", com_pose[com_pose.imagem.isin(comuns)])):
        g = sub.groupby("detetor")[erros]
        mostrar(f"Erros, mediana ({titulo})", g.median().T.round(2))
        mostrar(f"Erros, percentil 95 ({titulo})", g.quantile(0.95).T.round(2))
    # o YOLO foi treinado com roll e pitch até ±35°
    treino = pd.cut(h.inclinacao, [-1, 35, 90], labels=["até 35°", "acima de 35°"])
    mostrar("Dentro e fora da inclinação de treino do YOLO", pct(h.groupby([h.detetor, treino], observed=True)))
    neg = natural[~natural.com_h]
    mostrar("Imagens sem H: % de falsos positivos", pct(neg.groupby("detetor"), ("detetado", "pose")))

    # 2. Distância máxima: em todas as imagens e só nas limpas, para não a confundir com blur e oclusão
    # 8 intervalos de distância em escala log
    fx = json.loads((DATASET / "meta.json").read_text(encoding="utf-8"))["K"][0][0]
    limites = np.geomspace(h.distancia.min(), h.distancia.max(), 9)
    h["bin"] = pd.cut(h.distancia, limites, include_lowest=True)
    limpas = h[h.limpa.astype(bool)]
    for titulo, sub in (("todas as imagens", h), ("imagens limpas", limpas)):
        por_dist = pct(sub.groupby(["detetor", "bin"], observed=True))
        mostrar(f"2. Por distância (m), {titulo}: % por intervalo", por_dist)
        distancias = pd.DataFrame(
            [{"detetor": detetor, "medida": coluna, "minimo_%": minimo, **distancia_max(t[coluna], minimo, fx, sub.distancia.max())}
             for coluna in ("detetado", "pos_ok", "correta") for detetor, t in por_dist.groupby("detetor")
             for minimo in (90, 50) if detetor != "anotado"])
        mostrar(f"2. Distância máxima, {titulo}: até onde a taxa se mantém acima do mínimo",
                distancias.set_index(["medida", "minimo_%", "detetor"]))

    # 3. Blur e oclusão
    h["blur"] = pd.cut(h.blur_x, [-1, 0.001, 0.5, 1, 2.5], labels=["0", "0-0.5", "0.5-1", "1-2.5"])
    mostrar("3a. Split natural, por motion blur (larguras de traço)",
            pct(h.groupby(["detetor", "blur"], observed=True)))
    mostrar("3a. Split natural, por nº de vértices tapados (3 = 3 ou mais)",
            pct(h.groupby(["detetor", h.n_tapados.clip(upper=3).astype(int)])))
    for teste in ("blur", "oclusao"):
        sub = df[df.teste == teste]
        mostrar(f"3b. Varrimento controlado: {teste}", pct(sub.groupby(["detetor", "nivel"])))

    (RESULTS / "dataset.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    figura(df, limpas, limites)


def figura(df, h, limites):
    """Grelha 3 x 3: medida (linhas) por fator (colunas). Uma cor por detetor.
    h são as imagens limpas (coluna da distância); blur e oclusão vêm do varrimento em df."""
    estilos = {"classico": ("#257de0", "-", "Clássico"), "yolo": ("#f47230", "-", "YOLO"),
               "anotado": ("#8a8a8a", "--", "Anotado (só PnP)")}
    medidas = [("detetado", "Detetado (%)"), ("pos_ok", "Posição certa (%)"), ("correta", "Pose correta (%)")]
    # Centro geométrico de cada intervalo de distância (eixo log)
    centros = pd.Series(np.sqrt(limites[:-1] * limites[1:]), index=h["bin"].cat.categories)
    fig, eixos = plt.subplots(3, 3, figsize=(12, 9), sharey=True)
    # Coluna 0: taxa por distância; colunas 1-2: taxa por nível de blur e de oclusão
    for linha, (coluna, titulo) in zip(eixos, medidas):
        for detetor, (cor, traco, rotulo) in estilos.items():
            estilo = dict(color=cor, linestyle=traco, linewidth=2, marker="o", markersize=5, label=rotulo)
            d = h[h.detetor == detetor].groupby("bin", observed=True)[coluna].mean().astype(float)
            linha[0].plot(centros[d.index], 100 * d.values, **estilo)
            for eixo, teste in zip(linha[1:], ("blur", "oclusao")):
                v = df[(df.teste == teste) & (df.detetor == detetor)].groupby("nivel")[coluna].mean()
                if len(v):
                    eixo.plot(v.index, 100 * v.astype(float).values, **estilo)
        linha[0].set_ylabel(titulo)
        linha[0].set_xscale("log")
        linha[0].minorticks_off()
        linha[0].set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    # Rótulos, escala e estilo comuns
    for eixo, nome in zip(eixos[-1], ("Distância (m), imagens limpas", "Motion blur (larguras de traço)",
                                      "Vértices tapados")):
        eixo.set_xlabel(nome)
    for eixo in eixos.flat:
        eixo.set_ylim(-3, 103)
        eixo.grid(alpha=0.25)
        eixo.spines[["top", "right"]].set_visible(False)
    fig.legend(*eixos[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(RESULTS / "dataset.png", dpi=130)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    tabela = correr()
    tabela.to_csv(RESULTS / "dataset.csv", index=False, float_format="%.4f")
    relatorio(tabela)
    print(f"\nResultados em {RESULTS}")
