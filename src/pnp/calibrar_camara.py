import numpy as np
import cv2 as cv
from pathlib import Path

# --- Configuração: uma pasta de fotos e um .npz por câmara ---
# Pasta com as fotos do tabuleiro, relativa a helipad-pose/data
# (ex.: "calib/pc_rodrigo" -> helipad-pose/data/calib/pc_rodrigo)
CALIB_FOLDER = "calib/pixel10a"
# Nome do ficheiro onde é guardada a calibração (fica em src/pnp)
CAMERA_NAME = "pixel10a.npz"

# Critério de paragem do refinamento sub-pixel
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# ADAPTAR: cantos INTERNOS (colunas, linhas) e lado do quadrado em metros
PATTERN = (6, 8)
SQUARE = 0.025

# Pontos 3D do tabuleiro: (0,0,0), (1,0,0), ... (6,5,0)
objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
objp *= SQUARE   # em metros, para o tvec da calibração vir em metros

objpoints = []   # pontos 3D no mundo real
imgpoints = []   # pontos 2D na imagem

BASE = Path(__file__).resolve().parent        # ...\src\pnp
CALIB_DIR = BASE.parents[1] / "data" / CALIB_FOLDER   # ...\helipad-pose\data\<CALIB_FOLDER>

images = sorted(
    image
    for pattern in ("*.jpg", "*.JPG", "*.jpeg", "*.png")
    for image in CALIB_DIR.glob(pattern)
)

print("pasta de calibração:", CALIB_DIR)
print("imagens encontradas:", len(images))

if not images:
    raise FileNotFoundError(f"Nenhuma imagem encontrada em {CALIB_DIR}")

size = None   # resolução (largura, altura), tirada da primeira foto
for image_path in images:
    img = cv.imread(str(image_path))
    if img is None:
        print("não consegui ler:", image_path)
        continue
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Todas as fotos têm de ter a mesma resolução (a da câmara a calibrar)
    if size is None:
        size = gray.shape[::-1]
    elif gray.shape[::-1] != size:
        print(f"resolução diferente {gray.shape[::-1]} != {size}, ignorada:", image_path)
        continue

    ret, corners = cv.findChessboardCorners(gray, PATTERN, None)

    if ret:
        objpoints.append(objp)
        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)

        # Desenha os cantos para confirmares visualmente
        cv.drawChessboardCorners(img, PATTERN, corners2, ret)
        cv.imshow('img', img)
        cv.waitKey(500)
    else:
        print("sem tabuleiro:", image_path)
cv.destroyAllWindows()

if not objpoints:
    raise RuntimeError(f"Não foi detetado o tabuleiro em nenhuma foto de {CALIB_DIR}")

# Método de Zhang: estima K e distorção (k3 fixo a 0) a partir de todas as fotos
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
    objpoints, imgpoints, size, None, None,
    flags=cv.CALIB_FIX_K3)

print("fotos usadas:", len(objpoints), "/", len(images))
print("resolução (largura, altura):", size)
print("RMS (px):", ret)
print("K =\n", mtx)
print("dist =", dist.ravel())

# Erro de reprojeção por foto (uma foto muito acima das outras deve ser retirada)
mean_error = 0
for i in range(len(objpoints)):
    proj, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
    proj = proj.reshape(-1, 2)
    det = imgpoints[i].reshape(-1, 2)
    error = cv.norm(det, proj, cv.NORM_L2) / np.sqrt(len(proj))   # RMS real, em px
    print(f"imagem {i}: {error:.3f} px")
    mean_error += error
print("erro médio:", mean_error / len(objpoints))

# Guardar para os outros scripts usarem
np.savez(BASE / CAMERA_NAME, K=mtx, dist=dist, size=size)
print("guardado em:", BASE / CAMERA_NAME)

