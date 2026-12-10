import json
import os
import cv2
import numpy as np

TAMANHO_QUADRADO_M = 0.03

PADROES = [(9, 6), (6, 9), (8, 6), (7, 6), (8, 5), (7, 5), (6, 5), (9, 7), (7, 4)]


def _achar_cantos(gray, padrao):
    if hasattr(cv2, "findChessboardCornersSB"):
        ret, corners = cv2.findChessboardCornersSB(gray, padrao)
        if ret:
            return corners
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, padrao, flags)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    return None


def medir_px_por_metro(frame, tamanho_quadrado_m=TAMANHO_QUADRADO_M):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for padrao in PADROES:
        corners = _achar_cantos(gray, padrao)
        if corners is None:
            continue
        grade = corners.reshape(padrao[1], padrao[0], 2)
        dist_h = np.linalg.norm(np.diff(grade, axis=1), axis=2)
        dist_v = np.linalg.norm(np.diff(grade, axis=0), axis=2)
        px_por_quadrado = np.mean(np.concatenate([dist_h.ravel(), dist_v.ravel()]))
        px_por_m = px_por_quadrado / tamanho_quadrado_m
        print(f"Calibracao pelo tabuleiro (padrao {padrao}): {px_por_m / 100:.2f} px/cm")
        return float(px_por_m)
    return None


ARQUIVO_CALIBRACAO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibracao.json")

def _carregar_calibracao(shape):
    try:
        with open(ARQUIVO_CALIBRACAO) as f:
            d = json.load(f)
        if d.get("shape") == list(shape[:2]):
            return float(d["px_por_m"])
        print(f"Aviso: calibracao salva e de {d['shape'][1]}x{d['shape'][0]}.")
    except (OSError, ValueError, KeyError):
        pass
    return None


def carregar_calibracao(frame, escala_mesa=None):
    """Le calibracao.json (feito por 'python calibracao.py'); nao mede nada aqui."""
    px_por_m = _carregar_calibracao(frame.shape)
    if px_por_m is None:
        print(f"ERRO: sem calibracao para {frame.shape[1]}x{frame.shape[0]}. "
              "Rode 'python calibracao.py' antes.")
        return None
    print(f"Calibracao: {px_por_m / 100:.2f} px/cm")
    if escala_mesa and abs(escala_mesa / px_por_m - 1) > 0.05:
        print(f"Aviso: escala pela mesa ({escala_mesa / 100:.2f} px/cm) difere mais de 5% "
              "da calibracao; a camera mudou de lugar?")
    return px_por_m


def pixel_para_real(pontos_pixels, px_por_m, origem):
    """
    Converte pixels -> metros no referencial do mundo.
    O robo sempre comeca olhando para +x da imagem (direita da tela):
      origem = posicao inicial do robo, X = direita da tela, Y = cima da tela
      (v da imagem cresce para baixo, por isso o sinal negativo em Y).
    """
    u0, v0 = origem
    return [((u - u0) / px_por_m, -(v - v0) / px_por_m) for u, v in pontos_pixels]


def real_para_pixel(pontos_metros, px_por_m, origem):
    """Inversa de pixel_para_real (usada para desenhar a trajetoria do EKF sobre a imagem)."""
    u0, v0 = origem
    return [(u0 + x * px_por_m, v0 - y * px_por_m) for x, y in pontos_metros]



def _salvar(px_por_m, shape):
    with open(ARQUIVO_CALIBRACAO, "w") as f:
        json.dump({"px_por_m": px_por_m, "shape": list(shape[:2])}, f)
    print(f"Salvo em {os.path.basename(ARQUIVO_CALIBRACAO)}: {px_por_m / 100:.2f} px/cm, "
          f"imagem {shape[1]}x{shape[0]}")


def _congelar(cap, janela):
    """Camera ao vivo; ESPACO congela o quadro, Q sai."""
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            if cv2.waitKey(30) & 0xFF == ord("q"):
                return None
            continue
        cv2.imshow(janela, frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            return None
        if tecla == ord(" "):
            return frame


def calibrar_por_pontos(cap):
    janela = "Calibracao por pontos"
    cv2.namedWindow(janela)
    print("ESPACO congela a imagem, Q sai.")
    frame = _congelar(cap, janela)
    if frame is None:
        return
    cliques = []
    cv2.setMouseCallback(janela, lambda ev, x, y, *_: cliques.append((x, y))
                         if ev == cv2.EVENT_LBUTTONDOWN else None)
    escalas = []
    while True:
        print(f"\nPar {len(escalas) + 1}: clique nos dois pontos medidos (Q termina).")
        cliques.clear()
        while len(cliques) < 2:
            tela = frame.copy()
            for c in cliques:
                cv2.drawMarker(tela, c, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.imshow(janela, tela)
            if cv2.waitKey(20) & 0xFF == ord("q"):
                cliques.clear()
                break
        if len(cliques) < 2:
            break
        a, b = cliques
        d_px = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        tela = frame.copy()
        cv2.line(tela, a, b, (0, 0, 255), 2)
        cv2.imshow(janela, tela)
        cv2.waitKey(1)
        r = input(f"  {d_px:.1f} px. Distancia medida em cm (ENTER descarta): ").strip().replace(",", ".")
        if not r:
            continue
        escala = d_px / (float(r) / 100)
        escalas.append(escala)
        print(f"  -> {escala / 100:.2f} px/cm")
        if input("  Outro par? [s/N] ").strip().lower() != "s":
            break
    cv2.destroyWindow(janela)
    if not escalas:
        print("Nada salvo.")
        return
    media = float(np.mean(escalas))
    if len(escalas) > 1:
        print(f"Pares: {[round(e / 100, 2) for e in escalas]} px/cm  "
              f"(diferenca max {100 * (max(escalas) - min(escalas)) / media:.1f}%)")
    _salvar(media, frame.shape)


def calibrar_por_tampinhas(cap, n_quadros=30):
    """Duas tampinhas azuis na mesa; mede a distancia em px (media de n_quadros)."""
    from identificar_formas import detectar_azuis
    janela = "Calibracao por tampinhas"
    dists = []
    print("Duas tampinhas azuis visiveis. ESPACO confirma, Q sai.")
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            if cv2.waitKey(30) & 0xFF == ord("q"):
                return
            continue
        azuis = detectar_azuis(frame)
        tela = frame.copy()
        for c in azuis:
            cv2.circle(tela, c, 12, (0, 255, 255), 2)
        if len(azuis) == 2:
            a, b = azuis
            dists.append(float(np.hypot(b[0] - a[0], b[1] - a[1])))
            dists = dists[-n_quadros:]
            cv2.line(tela, a, b, (0, 0, 255), 2)
            txt = f"{np.mean(dists):.1f} px (+-{np.std(dists):.1f})  [{len(dists)}/{n_quadros}]"
        else:
            dists = []
            txt = f"{len(azuis)} manchas azuis (precisa de exatamente 2)"
        cv2.putText(tela, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(janela, tela)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            return
        if tecla == ord(" ") and len(dists) >= n_quadros:
            break
    d_px = float(np.mean(dists))
    r = input(f"{d_px:.1f} px. Distancia entre os centros das tampinhas, em cm: ").strip()
    if not r:
        print("Nada salvo.")
        return
    _salvar(d_px / (float(r.replace(",", ".")) / 100), frame.shape)


def calibrar_por_tabuleiro(cap):
    janela = "Calibracao por tabuleiro"
    print(f"Quadrado do tabuleiro = {TAMANHO_QUADRADO_M * 100:.2f} cm (meca o impresso!). "
          "ESPACO calibra, Q sai.")
    while True:
        frame = _congelar(cap, janela)
        if frame is None:
            break
        px_por_m = medir_px_por_metro(frame)
        if px_por_m is None:
            print("Tabuleiro nao encontrado; ajuste e tente de novo.")
            continue
        _salvar(px_por_m, frame.shape)
        break
    cv2.destroyAllWindows()


def main():
    import sys
    from identificar_formas import abrir_camera, CAM_INDEX
    cap = abrir_camera()
    if not cap.isOpened():
        print(f"Camera {CAM_INDEX} nao abriu.")
        return
    if "--tabuleiro" in sys.argv:
        calibrar_por_tabuleiro(cap)
    elif "--clique" in sys.argv:
        calibrar_por_pontos(cap)
    else:
        calibrar_por_tampinhas(cap)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
