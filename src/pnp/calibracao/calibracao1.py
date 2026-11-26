import glob
from pathlib import Path
 
import numpy as np
import cv2 as cv
 
# Parametros do tabuleiro
# Cantos internos em colunas e linhas.
PATTERN = (6, 8)
# Lado do quadrado em metros.
SQUARE = 0.025
 
# Mostrar as fotos com os cantos detetados.
SHOW = True
 
# Criterio de precisao dos cantos.
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
 
# Pontos 3D do tabuleiro.
objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
objp *= SQUARE
 
objpoints = []   # Pontos 3D.
imgpoints = []   # Pontos 2D detetados.
 
# Localizar imagens de calibracao.
BASE = Path(__file__).resolve().parent                  
CALIB_DIR = BASE.parent.parent / "data" / "calib"       
 
images = []
for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.png"):
    images += glob.glob(str(CALIB_DIR / ext))
 
print("pasta de calibração:", CALIB_DIR)
print("imagens encontradas:", len(images))
 
# Falha caso nao existam imagens.
if not images:
    raise FileNotFoundError(f"Nenhuma imagem encontrada em {CALIB_DIR}")
 
# Detetar os cantos em cada imagem.
for fname in images:
    img = cv.imread(fname)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
 
    # Procura todos os cantos internos.
    ret, corners = cv.findChessboardCorners(gray, PATTERN, None)
 
    if ret:
        objpoints.append(objp)
        # Refina a posicao dos cantos.
        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
 
        if SHOW:
            # Mostra os cantos detetados.
            cv.drawChessboardCorners(img, PATTERN, corners2, ret)
            cv.imshow("img", img)
            cv.waitKey(500)
    else:
        print("sem tabuleiro:", fname)
cv.destroyAllWindows()
 
# Calibra a camara.
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None,
    flags=cv.CALIB_FIX_K3)
 
print("resolução (largura, altura):", gray.shape[::-1])
print("RMS (px):", ret)
print("K =\n", mtx)
print("dist =", dist.ravel())
 
# Calcula o erro de reprojecao por imagem.
mean_error = 0
per_image = []
for i in range(len(objpoints)):
    proj, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
    proj = proj.reshape(-1, 2)
    det = imgpoints[i].reshape(-1, 2)
    error = cv.norm(det, proj, cv.NORM_L2) / np.sqrt(len(proj))
    per_image.append(error)
    print(f"imagem {i}: {error:.3f} px")
    mean_error += error
print("erro médio:", mean_error / len(objpoints))
 
# Guarda os parametros da camara.
np.savez(BASE / "camera.npz", K=mtx, dist=dist, size=gray.shape[::-1])
print("guardado em:", BASE / "camera.npz")