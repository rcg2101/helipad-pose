"""Métricas 4-6 num vídeo: FPS, latência, RAM, CPU e VRAM, para cada detetor + PnP + Viterbi.

    python src/compare/bench_video.py                    # usa data/videos/bench.mp4
    python src/compare/bench_video.py caminho/video.mp4

Cada configuração corre num processo novo, para o torch não contaminar as medidas do clássico.
A GPU só é medida se o torch tiver CUDA. Correr todas as configurações no mesmo PC.

latência = deteção + PnP de um frame (sem ler o vídeo)
fps      = frames processados / tempo total (com a leitura do vídeo)
cpu      = nº médio de núcleos ocupados
ram      = pico do processo registado pelo sistema (inclui carregar o modelo); vram = pico reservado pelo torch
Saídas em src/compare/results/: video_resumo.csv e video_<configuração>.csv (um frame por linha).
"""

# python -c "from ultralytics import YOLO; import cv2; m=YOLO('src/yolo/runs/train/y26n-2-db-3/weights/best.pt'); f=cv2.VideoCapture('data/videos/bench.mp4').read()[1]; [m.predict(f,device=0,verbose=False) for _ in range(50)]; print(m.predict(f,device=0,verbose=False)[0].speed)"

import json
import platform
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import psutil

from detectors import ROOT, make_detector

ROOT = Path(__file__).resolve().parents[2]  # raiz do repositório
sys.path.insert(0, str(ROOT / "src" / "pnp"))
from pose_h_lib import get_candidates, track_viterbi

# ------------------------------- Configuração -------------------------------
VIDEO = ROOT / "data" / "videos" / "bench.mp4"
CAMERA = ROOT / "src" / "pnp" / "pc_rodrigo.npz"     # calibração da câmara que gravou o vídeo
RESULTS = Path(__file__).resolve().parent / "results"
AQUECIMENTO = 20                                 # deteções feitas antes de começar a medir
CONFIGS = {
    "classico-cpu": ("classico", "cpu"),
    "classico-1-mascara-larga": ("classico-1-mascara", "cpu"),
    "yolo-cpu": ("yolo", "cpu"),
    "yolo-gpu": ("yolo", 0),
}
# -----------------------------------------------------------------------------


def pico_ram_mb(proc):
    """Pico de RAM do processo desde o início, incluindo o carregamento do modelo."""
    pico = getattr(proc.memory_info(), "peak_wset", None)       # Windows, em bytes
    if pico is not None:
        return pico / 2**20
    return int(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]) / 1024   # Linux, em kB


def medir(config, video):
    """Corre uma configuração sobre o vídeo (no processo filho) e guarda as medidas."""
    nome, device = CONFIGS[config]
    proc = psutil.Process()
    detect_h = make_detector(nome, device)
    cam = np.load(CAMERA)
    K, dist = cam["K"], cam["dist"]

    cap = cv.VideoCapture(str(video))
    ok, frame = cap.read()
    if not ok:
        raise OSError(f"Não consegui ler o vídeo: {video}")
    if (frame.shape[1], frame.shape[0]) != tuple(cam["size"]):
        raise ValueError(f"Vídeo {frame.shape[1]}x{frame.shape[0]}, mas o {CAMERA.name} é "
                         f"{tuple(int(v) for v in cam['size'])}: o K não corresponde")
    for _ in range(AQUECIMENTO):
        detect_h(frame)
    cap.release()
    cap = cv.VideoCapture(str(video))            # volta ao início
    if device != "cpu":
        import torch
        torch.cuda.reset_peak_memory_stats()

    window = deque(maxlen=10)                    # igual ao pose_webcam.py
    linhas = []
    # CPU durante o ciclo dos frames, em núcleos médios ocupados (1.0 = um núcleo lógico completo).
    cpu0, inicio = sum(proc.cpu_times()[:2]), time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        pts, conf = detect_h(frame)
        t1 = time.perf_counter()
        # Detetado: pelo menos 4 dos 12 pontos-chave com confiança >= 0.5.
        detetado = int((conf >= 0.5).sum()) >= 4
        if np.isfinite(pts).any():
            window.append(get_candidates(pts, conf, K, dist))
        else:
            window.clear()
        escolha = track_viterbi(list(window), lam=1.0)
        t2 = time.perf_counter()
        # Pose válida: o Viterbi selecionou uma solução PnP fisicamente possível neste frame.
        # Não significa que foi confirmada contra ground truth nem que passou um limite de reprojeção.
        linhas.append({"det_ms": 1000 * (t1 - t0), "pnp_ms": 1000 * (t2 - t1), "latencia_ms": 1000 * (t2 - t0),
                       "detetado": detetado, "pose": bool(escolha) and escolha[-1] is not None})
    total = time.perf_counter() - inicio
    cpu = (sum(proc.cpu_times()[:2]) - cpu0) / total
    cap.release()

    df = pd.DataFrame(linhas)
    df.to_csv(RESULTS / f"video_{config}.csv", index=False, float_format="%.3f")
    # As percentagens usam todos os frames como denominador. RAM é o pico do processo desde o início.
    # VRAM é o pico reservado pelo PyTorch; a percentagem de utilização da GPU não é medida.
    resumo = {"config": config, "frames": len(df), "fps": len(df) / total,
              "latencia_media_ms": df.latencia_ms.mean(), "latencia_p50_ms": df.latencia_ms.median(),
              "latencia_p95_ms": df.latencia_ms.quantile(0.95), "latencia_p99_ms": df.latencia_ms.quantile(0.99),
              "det_media_ms": df.det_ms.mean(), "pnp_media_ms": df.pnp_ms.mean(),
              "cpu_nucleos": cpu, "ram_mb": pico_ram_mb(proc), "vram_mb": 0.0,
              "detetado_pct": 100 * df.detetado.mean(), "pose_pct": 100 * df.pose.mean(),
              "video": video.name, "so": platform.platform(),
              "processador": platform.processor(), "nucleos": psutil.cpu_count(), "gpu": ""}
    if device != "cpu":
        # Pico de VRAM reservado pelo PyTorch durante o ciclo; não mede utilização (%) da GPU.
        resumo["vram_mb"] = torch.cuda.max_memory_reserved() / 2**20
        resumo["gpu"] = torch.cuda.get_device_name(0)
    (RESULTS / f"video_{config}.json").write_text(json.dumps(resumo), encoding="utf-8")


def main(video):
    """Lança um processo por configuração e junta os resultados numa tabela."""
    if not video.is_file():
        raise FileNotFoundError(f"Não encontrei o vídeo: {video}")
    RESULTS.mkdir(exist_ok=True)
    for antigo in RESULTS.glob("video_*"):       # não misturar com corridas anteriores
        antigo.unlink()
    import torch
    resumos = []
    for config, (_, device) in CONFIGS.items():
        if device != "cpu" and not torch.cuda.is_available():
            print(f"{config}: ignorado (o torch deste PC não tem CUDA)")
            continue
        print(f"{config}: a medir...")
        subprocess.run([sys.executable, __file__, str(video), config], check=True)
        parcial = RESULTS / f"video_{config}.json"
        resumos.append(json.loads(parcial.read_text(encoding="utf-8")))
        parcial.unlink()
        # gravado a cada configuração: se a seguinte falhar, as anteriores não se perdem
        tabela = pd.DataFrame(resumos).set_index("config")
        tabela.to_csv(RESULTS / "video_resumo.csv", float_format="%.2f")
    colunas_legiveis = {
        "fps": "FPS",
        "latencia_media_ms": "Latência média (ms)",
        "latencia_p95_ms": "Latência P95 (ms)",
        "cpu_nucleos": "CPU (núcleos)",
        "ram_mb": "RAM pico (MB)",
        "vram_mb": "VRAM pico (MB)",
        "detetado_pct": "Detetado (%)",
        "pose_pct": "Pose válida (%)",
    }
    resumo_legivel = tabela[list(colunas_legiveis)].rename(columns=colunas_legiveis).reset_index()
    print("\nResumo do benchmark:")
    print(resumo_legivel.to_string(index=False, float_format=lambda valor: f"{valor:.2f}"))
    print(f"\nTabela completa: {RESULTS / 'video_resumo.csv'}")


if __name__ == "__main__":
    if len(sys.argv) == 3:                       # processo filho: <vídeo> <configuração>
        medir(sys.argv[2], Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else VIDEO)
