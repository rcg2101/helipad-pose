#!/usr/bin/env python3
"""Deteção do H com limiarização adaptativa larga na webcam."""

import math
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Parâmetros gerais
# ---------------------------------------------------------------------------
WEBCAM_INDEX = 0   # índice da câmara (0 = câmara por defeito)
MIN_RING_PX = 24   # tamanho mínimo (em px) do eixo menor do círculo exterior
MIN_H_AREA = 60    # área mínima (em px²) do contorno do H
MIN_IOU = 0.80     # IoU mínimo entre o H previsto e o real para aceitar a deteção


# ---------------------------------------------------------------------------
# Modelo geométrico do H
# ---------------------------------------------------------------------------
# The 12 outline vertices, in the same order used by the YOLO-pose dataset.
# São os 12 vértices do contorno de um H "perfeito" num plano 2D (unidades
# arbitrárias). Serve de molde: o código procura a transformação (homografia)
# que leva este molde até ao H visto na imagem.
H_POINTS = np.array(
    [
        [-2, -2.5], [-1, -2.5], [-1, -0.5], [1, -0.5],
        [1, -2.5], [2, -2.5], [2, 2.5], [1, 2.5],
        [1, 0.5], [-1, 0.5], [-1, 2.5], [-2, 2.5],
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# 1) Binarização
# ---------------------------------------------------------------------------
def adaptive_wide_mask(gray):
    """Converte a imagem em cinzento numa máscara binária (preto/branco).

    Usa limiar adaptativo: o limiar de cada pixel depende da média da sua
    vizinhança, por isso funciona bem com iluminação desigual. O bloco é
    "largo" (~1/6 da imagem) para realçar formas grandes e ignorar textura fina.
    """
    # O tamanho do bloco tem de ser ímpar e não pode exceder a imagem
    max_block = min(gray.shape)
    if max_block % 2 == 0:
        max_block -= 1
    if max_block < 3:
        raise ValueError("A imagem tem de ter pelo menos 3 px em cada dimensão.")

    # Bloco ≈ 1/6 da dimensão menor, com mínimo de 31, sempre ímpar
    block_size = min(max_block, max(31, int(round(max_block / 6))))
    if block_size % 2 == 0:
        block_size += 1
    block_size = min(block_size, max_block)

    # THRESH_BINARY_INV: as zonas escuras (H e anel pintados) ficam a branco
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        7,  # constante subtraída à média (torna o limiar mais exigente)
    )


# ---------------------------------------------------------------------------
# 2) Deteção do anel (círculo à volta do H)
# ---------------------------------------------------------------------------
def _ellipse_residual(contour, ellipse):
    """Mede o quão bem um contorno encaixa numa elipse.

    Roda os pontos para o referencial da elipse, normaliza pelos semieixos e
    calcula o desvio médio do raio em relação a 1. Valor baixo = boa elipse.
    """
    (cx, cy), (width, height), angle = ellipse
    a, b = max(width, 1e-6) / 2, max(height, 1e-6) / 2
    angle = math.radians(angle)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    points = contour.reshape(-1, 2).astype(np.float64) - (cx, cy)
    x = points[:, 0] * cos_a + points[:, 1] * sin_a
    y = -points[:, 0] * sin_a + points[:, 1] * cos_a
    radius = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    return float(np.mean(np.abs(radius - 1)))


def _find_rings(contours, hierarchy, min_ring_px):
    """Procura anéis: contornos exteriores com um buraco elíptico concêntrico.

    Em perspetiva um círculo aparece como elipse, por isso ajustam-se elipses
    ao contorno exterior e ao interior e validam-se várias condições.
    """
    if hierarchy is None:
        return []

    rings = []
    for outer_index, links in enumerate(hierarchy):
        # links = [próximo, anterior, primeiro filho, pai]
        first_child = int(links[2])
        outer = contours[outer_index]
        # Tem de ser contorno de topo (sem pai), ter filhos (buracos) e pontos suficientes
        if links[3] != -1 or first_child == -1 or len(outer) < 20:
            continue

        # Reunir todos os buracos (filhos) deste contorno
        holes = []
        child_index = first_child
        while child_index != -1:
            holes.append(child_index)
            child_index = int(hierarchy[child_index][0])
        if not holes:
            continue

        # O buraco principal é o de maior área
        inner_index = max(holes, key=lambda i: cv2.contourArea(contours[i]))
        inner = contours[inner_index]
        if len(inner) < 20:
            continue

        # Ajustar elipses ao contorno exterior e interior
        outer_ellipse = cv2.fitEllipse(outer)
        inner_ellipse = cv2.fitEllipse(inner)
        outer_axes = np.asarray(outer_ellipse[1], dtype=float)
        inner_axes = np.asarray(inner_ellipse[1], dtype=float)
        outer_area = math.pi * np.prod(outer_axes / 2)
        inner_area = math.pi * np.prod(inner_axes / 2)

        # Filtro 1: tamanho mínimo
        if min(outer_axes) < min_ring_px or outer_area <= 0:
            continue
        # Filtro 2: não pode ser demasiado achatada
        if min(outer_axes) / max(outer_axes) < 0.25:
            continue

        # Filtro 3: razão de áreas interior/exterior (espessura do anel)
        ratio = inner_area / outer_area
        if not 0.50 <= ratio <= 0.78:
            continue

        # Filtro 4: ambos os contornos têm de parecer mesmo elipses
        residual_limit = 0.04 + 0.7 / max(min(inner_axes) / 2, 1)
        if max(
            _ellipse_residual(outer, outer_ellipse),
            _ellipse_residual(inner, inner_ellipse),
        ) > residual_limit:
            continue

        # Filtro 5: as duas elipses têm de ser concêntricas
        outer_center = np.asarray(outer_ellipse[0])
        inner_center = np.asarray(inner_ellipse[0])
        if np.linalg.norm(outer_center - inner_center) / max(max(outer_axes) / 2, 1) > 0.12:
            continue

        rings.append(
            {
                "outer": outer_index,
                "inner": inner_index,
                "ellipse": inner_ellipse,  # a elipse interior define a zona do H
                "area": inner_area,
            }
        )
    return rings


# ---------------------------------------------------------------------------
# 3) Deteção do H
# ---------------------------------------------------------------------------
def _inside_ellipse(point, ellipse):
    """Devolve o valor da equação normalizada da elipse para um ponto.

    <= 1 significa dentro da elipse; > 1 significa fora.
    """
    (cx, cy), (width, height), angle = ellipse
    angle = math.radians(angle)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    dx, dy = point[0] - cx, point[1] - cy
    x = (dx * cos_a + dy * sin_a) / max(width / 2, 1e-6)
    y = (-dx * sin_a + dy * cos_a) / max(height / 2, 1e-6)
    return x * x + y * y


def _find_h_contour(contours, hierarchy, ring, min_h_area):
    """Dentro de um anel já detetado, procura o contorno que pode ser o H."""
    (cx, cy), (width, height), _ = ring["ellipse"]
    inner_area = math.pi * width * height / 4
    candidates = []

    for index, links in enumerate(hierarchy):
        contour = contours[index]
        area = cv2.contourArea(contour)
        # Só contornos de topo e com pontos suficientes
        if links[3] != -1 or len(contour) < 12:
            continue
        # A área do H tem de ser uma fração razoável do interior do anel
        if not max(min_h_area, 0.08 * inner_area) <= area <= 0.45 * inner_area:
            continue

        # O centróide do H tem de estar perto do centro do anel
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )
        if _inside_ellipse(center, ring["ellipse"]) > 0.25:
            continue

        # Solidez (área / área do casco convexo): o H é côncavo, logo tem
        # solidez intermédia (um quadrado ou círculo teria perto de 1)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0 or not 0.45 <= area / hull_area <= 0.78:
            continue
        candidates.append((area, index))

    # Fica com o candidato de maior área
    return max(candidates)[1] if candidates else None


def _find_h_without_ring(contours, hierarchy, mask, min_h_area):
    """Alternativa (fallback): procura o H sozinho, sem depender do anel.

    Usa a solidez e o ajuste da homografia; devolve o candidato com maior IoU.
    """
    candidates = []
    for index, links in enumerate(hierarchy):
        contour = contours[index]
        area = cv2.contourArea(contour)
        if links[3] != -1 or area < min_h_area or len(contour) < 12:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0 or not 0.45 <= area / hull_area <= 0.78:
            continue

        # Máscara preenchida só com este contorno
        h_mask = np.zeros_like(mask)
        cv2.drawContours(h_mask, [contour], -1, 255, cv2.FILLED)
        fit = _fit_homography(contour, h_mask)
        if fit is not None:
            candidates.append((fit["iou"], index, h_mask, fit))
    return max(candidates, key=lambda item: item[0]) if candidates else None


# ---------------------------------------------------------------------------
# 4) Ajuste da homografia (modelo do H -> H da imagem)
# ---------------------------------------------------------------------------
def _apply_homography(homography, points):
    """Aplica uma homografia 3x3 a uma lista de pontos 2D."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points))))  # (x, y, 1)
    projected = homogeneous @ homography.T
    return projected[:, :2] / projected[:, 2:3]  # divisão por w


def _polygon_area(points):
    """Área com sinal de um polígono (fórmula de Shoelace).

    O sinal indica a orientação (horária ou anti-horária).
    """
    x, y = points[:, 0], points[:, 1]
    return float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) / 2)


def _fit_homography(contour, mask):
    """Tenta alinhar o modelo H_POINTS com o contorno encontrado.

    Passos:
      1. Simplificar o contorno até ter exatamente 12 vértices.
      2. Testar as 12 rotações cíclicas (não sabemos qual vértice é o 0).
      3. Calcular a homografia e o erro de reprojeção.
      4. Resolver a ambiguidade de 180° (H de cabeça para baixo).
      5. Medir o IoU entre o H previsto e a máscara real.
      6. Guardar a melhor combinação.
    """
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    model_area = _polygon_area(H_POINTS)
    height, width = mask.shape
    best = None

    # Passo 1: várias tolerâncias de simplificação até sair um polígono de 12 vértices
    for epsilon in np.linspace(0.008, 0.05, 12) * perimeter:
        polygon = cv2.approxPolyDP(contour, float(epsilon), True).reshape(-1, 2)
        if len(polygon) != len(H_POINTS):
            continue
        polygon = polygon.astype(np.float64)

        # Garantir que a orientação do polígono é igual à do modelo
        if model_area * _polygon_area(polygon) < 0:
            polygon = polygon[::-1]

        # Passo 2: testar todas as rotações cíclicas dos vértices
        for shift in range(len(polygon)):
            image_points = np.roll(polygon, shift, axis=0)

            # Passo 3: homografia modelo -> imagem e erro RMS de reprojeção
            homography, _ = cv2.findHomography(H_POINTS, image_points, 0)
            if homography is None or not np.isfinite(homography).all():
                continue
            projected = _apply_homography(homography, H_POINTS)
            error = float(
                np.sqrt(np.mean(np.sum((projected - image_points) ** 2, axis=1)))
            )
            # Ignora se for claramente pior do que o melhor atual
            if best is not None and error > best["error"] + 0.25:
                continue

            # Passo 4: o "topo" do H (vértices 0,1,4,5) deve ficar acima da
            # "base" (6,7,10,11). Se não, roda a homografia 180°.
            top = projected[[0, 1, 4, 5]].mean(axis=0)
            bottom = projected[[6, 7, 10, 11]].mean(axis=0)
            direction = top - bottom
            up_angle = abs(math.degrees(math.atan2(direction[0], -direction[1])))
            if up_angle > 90:
                homography = homography @ np.diag([-1.0, -1.0, 1.0])
                projected = _apply_homography(homography, H_POINTS)

            # Passo 5: desenhar o H previsto e comparar com a máscara real (IoU)
            predicted_mask = np.zeros_like(mask)
            cv2.fillPoly(
                predicted_mask,
                [np.round(projected).astype(np.int32)],
                255,
            )
            intersection = cv2.countNonZero(
                cv2.bitwise_and(predicted_mask, mask)
            )
            union = cv2.countNonZero(cv2.bitwise_or(predicted_mask, mask))
            iou = intersection / max(union, 1)

            # Recalcular o ângulo após a possível correção de 180°
            top = projected[[0, 1, 4, 5]].mean(axis=0)
            bottom = projected[[6, 7, 10, 11]].mean(axis=0)
            direction = top - bottom
            up_angle = abs(math.degrees(math.atan2(direction[0], -direction[1])))

            # Passo 6: menor erro (depois menor desvio da vertical) ganha
            score = (error, up_angle)
            if best is None or score < best["score"]:
                best = {
                    "homography": homography,
                    "points": projected,
                    "error": error,
                    "iou": iou,
                    "score": score,
                }

    if best is None:
        return None

    # Validações finais: valores coerentes e pontos não demasiado fora da imagem
    best["iou"] = float(best["iou"])
    best["error"] = float(best["error"])
    if not (0 <= best["iou"] <= 1) or not np.isfinite(best["points"]).all():
        return None
    if np.any(best["points"][:, 0] < -width) or np.any(best["points"][:, 0] > 2 * width):
        return None
    if np.any(best["points"][:, 1] < -height) or np.any(best["points"][:, 1] > 2 * height):
        return None
    return best


# ---------------------------------------------------------------------------
# 5) Pipeline de análise da máscara
# ---------------------------------------------------------------------------
def _analyse_mask(mask, min_ring_px, min_h_area):
    """Junta tudo: contornos -> anéis -> H -> homografia -> melhor candidato."""
    # RETR_CCOMP: hierarquia de 2 níveis (contornos exteriores e respetivos buracos)
    contours, raw_hierarchy = cv2.findContours(
        mask.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    hierarchy = raw_hierarchy[0] if raw_hierarchy is not None else None
    result = {
        "contours": contours,
        "hierarchy": hierarchy,
        "rings": [],
        "h_contour": None,
        "h_mask": np.zeros_like(mask),
        "fit": None,
    }
    if hierarchy is None:
        return result

    # Procurar anéis e, para cada um, o H no seu interior
    result["rings"] = _find_rings(contours, hierarchy, min_ring_px)
    candidates = []
    for ring in result["rings"]:
        h_index = _find_h_contour(contours, hierarchy, ring, min_h_area)
        if h_index is None:
            continue
        h_contour = contours[h_index]
        h_mask = np.zeros_like(mask)
        cv2.drawContours(h_mask, [h_contour], -1, 255, cv2.FILLED)
        fit = _fit_homography(h_contour, h_mask)
        if fit is not None:
            candidates.append((fit["iou"], h_index, h_mask, fit))

    # Se não houve nenhum H com anel, tentar detetar o H sozinho
    if not candidates:
        fallback = _find_h_without_ring(
            contours, hierarchy, mask, min_h_area
        )
        if fallback is not None:
            candidates.append(fallback)

    # Escolher o candidato com melhor IoU
    if candidates:
        _, h_index, h_mask, fit = max(candidates, key=lambda item: item[0])
        result.update(h_contour=contours[h_index], h_mask=h_mask, fit=fit)
    return result


# ---------------------------------------------------------------------------
# 6) Desenho
# ---------------------------------------------------------------------------
def _draw_keypoints(image, points):
    """Desenha os 12 pontos (verde) com o respetivo índice (magenta)."""
    for index, (x, y) in enumerate(points):
        center = (int(round(x)), int(round(y)))
        cv2.circle(image, center, 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(
            image,
            str(index),
            (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# 7) Deteção por frame
# ---------------------------------------------------------------------------
def detect(frame):
    """Processa um frame e devolve uma cópia com a deteção desenhada."""
    # Pré-processamento: cinzento + desfoque para reduzir ruído
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)

    # Binarizar e analisar
    details = _analyse_mask(
        adaptive_wide_mask(blurred), MIN_RING_PX, MIN_H_AREA
    )
    fit = details["fit"]

    # Só aceita se o encaixe do modelo for suficientemente bom
    found = fit is not None and fit["iou"] >= MIN_IOU
    result = frame.copy()
    if found:
        # Contorno do H (ciano) + keypoints numerados
        cv2.polylines(
            result,
            [np.round(fit["points"]).astype(np.int32).reshape(-1, 1, 2)],
            True,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        _draw_keypoints(result, fit["points"])
        message = f"H detetado | IoU {fit['iou']:.2f}"
        color = (0, 255, 0)
    else:
        score = fit["iou"] if fit is not None else 0
        message = f"H nao detetado | IoU {score:.2f}"
        color = (0, 165, 255)
    cv2.putText(result, message, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return result


# ---------------------------------------------------------------------------
# 8) Ciclo principal
# ---------------------------------------------------------------------------
def main():
    # Abrir a webcam
    capture = cv2.VideoCapture(WEBCAM_INDEX)
    if not capture.isOpened():
        raise RuntimeError(f"Não foi possível abrir a webcam {WEBCAM_INDEX}.")

    last_frame_time = None
    fps = None
    try:
        while True:
            # Ler um frame e aplicar a deteção
            ok, frame = capture.read()
            if not ok:
                break
            display = detect(frame)

            # Mostrar o FPS no canto inferior esquerdo
            fps_text = "FPS: --" if fps is None else f"FPS: {fps:.1f}"
            cv2.putText(
                display,
                fps_text,
                (10, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Detecao classica - video", display)
            key = cv2.waitKey(1) & 0xFF

            # FPS suavizado com média móvel exponencial (85% anterior + 15% atual)
            now = time.perf_counter()
            if last_frame_time is not None:
                elapsed = now - last_frame_time
                if elapsed > 0:
                    measured_fps = 1 / elapsed
                    fps = measured_fps if fps is None else 0.85 * fps + 0.15 * measured_fps
            last_frame_time = now

            # Sair com a tecla 'q'
            if key == ord("q"):
                break
    finally:
        # Libertar a câmara e fechar as janelas, mesmo em caso de erro
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()