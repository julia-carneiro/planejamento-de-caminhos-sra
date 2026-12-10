"""
Roteiro 3 - Localizacao por EKF seguindo Thrun, Burgard & Fox, "Probabilistic Robotics",
secoes 7.4 e 7.5:

  Tabela 7.2  EKF_localization_known_correspondences  (predicao + correcao por marco)
  Tabela 7.3  EKF_localization                        (correspondencia por maxima verossimilhanca)

Este arquivo implementa a Tabela 7.3 (que contem a 7.2) com a notacao do livro:
  mu, Sigma           crenca gaussiana da pose (x, y, theta) do CENTRO DO EIXO das rodas
  u_t = (v, w)        modelo de movimento por VELOCIDADE (secao 5.3), v e w vindos dos encoders
  z_t^i = (r, phi, s) cada marco visto: distancia, rumo e assinatura
  m = [(m_x, m_y, m_s)]  mapa de marcos (pontos) com posicao e assinatura conhecidas

Ajustes em relacao ao livro (todos documentados no codigo):
  * ruido de movimento normalizado pelo periodo (independe da taxa da odometria);
  * Q inflado por N/2 (N = features do quadro): todas vem da MESMA deteccao do robo
    na imagem, entao nao sao independentes (a eq. 7.16 supoe independencia);
  * marcador da camera deslocado do centro do eixo (OFFSET_MARCADOR_M), o que tambem
    torna theta observavel pelas distancias quando o offset nao e zero.

Pecas:
  EKF             -> predicao() = linhas 2-7;  correcao() = linhas 8-23.
  VisaoEKF        -> thread da camera: gera as features z_t^i a cada quadro.
  LocalizadorEKF  -> ponte com o controlador (RF_posicao_rv.py): recebe a odometria do
                     robo, roda o EKF e fornece a pose corrigida. Grava CSV + JSON no
                     formato lido pelo analisar_log.py.

Referencial do mundo: o mesmo dos waypoints (calibracao.pixel_para_real):
origem = posicao inicial do marcador, X = direita da tela (o robo sempre comeca olhando
para +x), Y = cima da tela, theta anti-horario, theta inicial = 0.
"""
import csv
import json
import math
import os
import threading
import time
from collections import deque

import numpy as np
import cv2

from identificar_formas import (abrir_camera, detectar_candidatos_robo, detectar_frente_robo,
                                detectar_obstaculos)
from calibracao import pixel_para_real, real_para_pixel

# ---------------------------------------------------------------------------
# Parametros (ajuste experimental)
# ---------------------------------------------------------------------------
# Linha 5: M_t = diag(a1 v^2 + a2 w^2,  a3 v^2 + a4 w^2)   (variancias de v e w)
# O livro soma M a cada passo, o que faz a incerteza depender da taxa de predicao.
# Aqui M e multiplicado por DT_REF/dt: os alfas valem "por passo de DT_REF" e o
# resultado e o mesmo com odometria a 20, 50 ou 100 Hz. Com DT_REF = 0,01 s:
#   ~5 cm de desvio por metro andado, ~5 graus por metro andado, ~10% do angulo girado.
DT_REF = 0.01
ALFA1 = 1.2     # ruido em v devido a v
ALFA2 = 0.1     # ruido em v devido a w
ALFA3 = 4.0     # ruido em w devido a v  (derrapagem ao andar)
ALFA4 = 2.5     # ruido em w devido a w  (derrapagem ao girar)

# Linha 8: Q_t = diag(sigma_r^2, sigma_phi^2, sigma_s^2), para UM quadro da camera.
SIGMA_R = 0.02                 # m
SIGMA_PHI = math.radians(5.0)  # rad
SIGMA_S = 1.0                  # assinatura = numero de vertices do poligono
# Todas as features de um quadro sao calculadas a partir da mesma posicao do robo na
# imagem; o erro dessa deteccao e comum a todas (a eq. 7.16 supoe erros independentes).
# Para nao contar a mesma informacao varias vezes, a variancia de r e phi de cada feature
# e multiplicada por N/2 (N = features do quadro; cada distancia so mede 1 das 2
# coordenadas, entao N distancias juntas equivalem a ~1 medicao (x, y) da posicao).
INFLAR_Q_POR_N = True

# Distancia (m) do centro do eixo das rodas ate o marcador vermelho, para a FRENTE.
# 0 = marcador sobre o eixo. Meca no robo: se estiver errado, girar no lugar parece
# translacao para a camera.
OFFSET_MARCADOR_M = 0.0

# Pose inicial
SIGMA_XY_0 = 0.02
SIGMA_TH_0 = math.radians(10.0)

# Teste de limiar na verossimilhanca para rejeitar outliers (livro, p. 209).
# Equivale a limitar a distancia de Mahalanobis da inovacao (qui-quadrado 99%).
CHI2_99 = {2: 9.21, 3: 11.34}

# Cantos da mesa: assinaturas bem distintas (-10, -20, -30, -40) para que a associacao
# por maxima verossimilhanca nunca troque um canto por outro (sao simetricos).
ASSINATURA_CANTO = -10

# Escolha do marcador do robo na imagem: entre todas as manchas vermelhas, usa a mais
# proxima da posicao PREVISTA pelo EKF, se estiver a menos de GATE_ROBO_PX (ou 3 sigma).
# Manchas longe (maos, roupas, outros objetos vermelhos) sao ignoradas.
GATE_ROBO_PX = 60

# Robo sequestrado (EXTRA, fora do algoritmo do livro: o EKF sozinho nao se recupera
# de sequestro, ver secao 7.6). DESLIGADO por padrao: ligue so no Experimento 5.1.
# Ligado, uma mancha vermelha longe da previsao que fique parada por N_CONFIRMA quadros
# e aceita como o robo, e se a diferenca persistir a crenca e reinicializada nela.
# Cuidado: uma mao ou objeto vermelho parado na mesa tambem dispara isso.
DETECTAR_SEQUESTRO = False
TOL_CONFIRMA_PX = 15
N_CONFIRMA = 8
DIST_SEQUESTRO_M = 0.15
QUADROS_SEQUESTRO = 10

FPS_VIDEO = 10
DT_MAX = 0.5                   # s; lacunas maiores na odometria nao sao integradas


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def centroide(poly):
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    M = cv2.moments(p)
    if abs(M["m00"]) < 1e-9:
        c = p.reshape(-1, 2).mean(axis=0)
        return float(c[0]), float(c[1])
    return M["m10"] / M["m00"], M["m01"] / M["m00"]


def marcador_de(mu):
    """Posicao do marcador da camera dada a pose do centro do eixo."""
    return (mu[0] + OFFSET_MARCADOR_M * math.cos(mu[2]),
            mu[1] + OFFSET_MARCADOR_M * math.sin(mu[2]))


def centro_de(xm, ym, th):
    """Inversa de marcador_de: centro do eixo a partir do marcador e de theta."""
    return xm - OFFSET_MARCADOR_M * math.cos(th), ym - OFFSET_MARCADOR_M * math.sin(th)


def g_movimento(mu, v, w, dt):
    """Linha 6: modelo de movimento por velocidade (eq. 7.6), sem ruido."""
    x, y, th = mu
    if abs(w) > 1e-6:
        r = v / w
        return np.array([x - r * math.sin(th) + r * math.sin(th + w * dt),
                         y + r * math.cos(th) - r * math.cos(th + w * dt),
                         wrap(th + w * dt)])
    # w = 0 (linha reta): caso limite, deixado como exercicio no livro
    return np.array([x + v * dt * math.cos(th), y + v * dt * math.sin(th), th])


# ---------------------------------------------------------------------------
# EKF  (Tabela 7.3)
# ---------------------------------------------------------------------------
class EKF:
    def __init__(self, x0=0.0, y0=0.0, th0=0.0, sigma_xy=SIGMA_XY_0, sigma_th=SIGMA_TH_0):
        self.mu = np.array([x0, y0, th0], dtype=float)
        self.Sigma = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_th ** 2])

    # ---- Linhas 2-7: predicao --------------------------------------------
    def predicao(self, v, w, dt):
        th = self.mu[2]                                            # linha 2
        th2 = th + w * dt
        s1, c1, s2, c2 = math.sin(th), math.cos(th), math.sin(th2), math.cos(th2)
        if abs(w) > 1e-6:
            r = v / w
            G = np.array([[1, 0, -r * c1 + r * c2],                          # linha 3
                          [0, 1, -r * s1 + r * s2],
                          [0, 0, 1]])
            V = np.array([[(-s1 + s2) / w, v * (s1 - s2) / w ** 2 + v * c2 * dt / w],  # linha 4
                          [(c1 - c2) / w, -v * (c1 - c2) / w ** 2 + v * s2 * dt / w],
                          [0, dt]])
        else:                                                      # limites para w -> 0
            G = np.array([[1, 0, -v * dt * s1],
                          [0, 1,  v * dt * c1],
                          [0, 0, 1]])
            V = np.array([[dt * c1, -0.5 * v * dt ** 2 * s1],
                          [dt * s1,  0.5 * v * dt ** 2 * c1],
                          [0, dt]])
        M = np.diag([ALFA1 * v ** 2 + ALFA2 * w ** 2,                       # linha 5
                     ALFA3 * v ** 2 + ALFA4 * w ** 2]) * (DT_REF / dt)
        self.mu = g_movimento(self.mu, v, w, dt)                            # linha 6
        self.Sigma = G @ self.Sigma @ G.T + V @ M @ V.T                     # linha 7

    # ---- Modelo de medicao h(mu, m_k) e Jacobiana H (linhas 11-13) --------
    @staticmethod
    def _h(mu, mk, com_rumo):
        """
        Eq. 7.12/7.14, medindo a partir do MARCADOR (centro + offset para a frente).
        Com OFFSET_MARCADOR_M = 0 e exatamente a linha 13 do livro.
        """
        d = OFFSET_MARCADOR_M
        c, s = math.cos(mu[2]), math.sin(mu[2])
        dx, dy = mk[0] - (mu[0] + d * c), mk[1] - (mu[1] + d * s)
        q = dx * dx + dy * dy                                               # linha 11
        sq = math.sqrt(q)
        dr_dth = d * (dx * s - dy * c) / sq          # 0 quando o marcador esta no eixo
        if com_rumo:
            z_hat = np.array([sq, wrap(math.atan2(dy, dx) - mu[2]), mk[2]])  # linha 12
            H = np.array([[-dx / sq, -dy / sq, dr_dth],                      # linha 13
                          [ dy / q,  -dx / q,  -d * (dx * c + dy * s) / q - 1],
                          [ 0,        0,        0]])
        else:   # sem orientacao medida pela camera: so as linhas de r e s
            z_hat = np.array([sq, mk[2]])
            H = np.array([[-dx / sq, -dy / sq, dr_dth],
                          [ 0,        0,       0]])
        return z_hat, H

    # ---- Linhas 8-23: correcao com correspondencia por maxima verossimilhanca
    def correcao(self, z_t, mapa):
        """
        z_t  = lista de features (r, phi, s) de UM quadro; phi = None sem marcador azul.
        mapa = lista de marcos (m_x, m_y, m_s).
        Retorna o numero de features aceitas.
        """
        n = max(1.0, len(z_t) / 2) if INFLAR_Q_POR_N else 1.0
        aceitas = 0
        for z in z_t:                                                       # linha 9
            com_rumo = z[1] is not None
            zi = np.array(z) if com_rumo else np.array([z[0], z[2]])
            Q = np.diag([n * SIGMA_R ** 2, n * SIGMA_PHI ** 2, SIGMA_S ** 2] if com_rumo
                        else [n * SIGMA_R ** 2, SIGMA_S ** 2])              # linha 8

            mx, my = marcador_de(self.mu)
            melhor = None
            for mk in mapa:                                                 # linha 10
                # marcos com assinatura incompativel nunca vencem o argmax: pula
                if abs(mk[2] - z[2]) > 4 * SIGMA_S:
                    continue
                if (mk[0] - mx) ** 2 + (mk[1] - my) ** 2 < 1e-6:
                    continue
                z_hat, H = self._h(self.mu, mk, com_rumo)
                S = H @ self.Sigma @ H.T + Q                                # linha 14
                nu = zi - z_hat
                if com_rumo:
                    nu[1] = wrap(nu[1])
                S_inv = np.linalg.inv(S)
                d2 = float(nu @ S_inv @ nu)
                # log de det(2 pi S)^(-1/2) exp(-1/2 nu^T S^-1 nu)
                log_p = -0.5 * math.log(np.linalg.det(2 * math.pi * S)) - 0.5 * d2
                if melhor is None or log_p > melhor[0]:                     # linha 16
                    melhor = (log_p, d2, nu, H, S_inv)
            if melhor is None:
                continue

            _, d2, nu, H, S_inv = melhor
            if d2 > CHI2_99[len(zi)]:       # teste de limiar (outlier), p. 209
                continue
            K = self.Sigma @ H.T @ S_inv                                    # linha 17
            self.mu = self.mu + K @ nu                                      # linha 18
            self.mu[2] = wrap(self.mu[2])
            self.Sigma = (np.eye(3) - K @ H) @ self.Sigma                   # linha 19
            self.Sigma = 0.5 * (self.Sigma + self.Sigma.T)   # mantem simetrica (numerico)
            aceitas += 1
        return aceitas                                     # linhas 21-23: mu_t, Sigma_t

    def reinicializar(self, xm, ym, th=None, sigma_xy=0.05, sigma_th=math.radians(45)):
        """Nova crenca a partir do marcador visto pela camera (sequestro)."""
        if th is None:
            th = self.mu[2]
        else:
            sigma_th = math.radians(10)
        self.mu = np.array([*centro_de(xm, ym, th), wrap(th)])
        self.Sigma = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_th ** 2])


# ---------------------------------------------------------------------------
# Visao: features z_t^i = (r, phi, s) a cada quadro
# ---------------------------------------------------------------------------
class VisaoEKF:
    """
    Thread da camera. A cada quadro:
      1. detecta o robo (marcador vermelho) e, se usar_rumo, o marcador azul da frente;
      2. detecta os poligonos: cada um vira uma feature (r, phi, s), com
         s = numero de vertices (a "forma" do Roteiro 2);
      3. os cantos da mesa tambem viram features; a camera e fixa, entao nao precisam
         ser redetectados.
    A identidade do marco NAO e decidida aqui: e o EKF que associa (Tabela 7.3).
    """

    def __init__(self, px_por_m, origem_px, marcos_px, cantos_px=(),
                 raio_exclusao_px=60, usar_rumo=False, contorno_mesa=None):
        """marcos_px = [(u, v, s)] poligonos do mapa; cantos_px = [(u, v)]."""
        self.px_por_m = px_por_m
        self.origem = origem_px
        self.cantos_px = [tuple(map(float, c)) for c in cantos_px]
        # mapa m no referencial do mundo: (m_x, m_y, m_s)
        self.mapa = ([(*self.px_para_m(m[:2]), float(m[2])) for m in marcos_px] +
                     [(*self.px_para_m(c), float(ASSINATURA_CANTO * (j + 1)))
                      for j, c in enumerate(self.cantos_px)])
        self.n_poligonos = len(marcos_px)
        self.raio_exclusao = raio_exclusao_px
        self.usar_rumo = usar_rumo
        self.contorno_mesa = contorno_mesa
        self.previsto_px = tuple(origem_px)  # marcador previsto pelo EKF (LocalizadorEKF)
        self.gate_px = GATE_ROBO_PX
        self._candidatos = []                # (sequestro) posicoes longe aguardando confirmacao
        self._lock = threading.Lock()
        self._ultima = None
        self._rodando = False
        self._cap = None
        self._thread = None
        self._video = None
        self._arq_video = None
        self.plano_px = []
        self.trilha_cam = []
        self.trilha_ekf = []
        self.trilha_odo = []
        self.ultimo_quadro = None
        self.t_inicio = None

    def m_para_px(self, p):
        return real_para_pixel([p], self.px_por_m, origem=self.origem)[0]

    def px_para_m(self, p):
        return pixel_para_real([p], self.px_por_m, origem=self.origem)[0]

    def iniciar(self):
        self._cap = abrir_camera()
        if not self._cap.isOpened():
            print("[EKF] Camera nao abriu: EKF vai rodar so com odometria (predicao).")
            return False
        self._rodando = True
        self._thread = threading.Thread(target=self._loop, name="visao-ekf", daemon=True)
        self._thread.start()
        print(f"[EKF] Visao iniciada; mapa com {len(self.mapa)} marcos "
              f"({self.n_poligonos} poligonos + {len(self.cantos_px)} cantos da mesa).")
        return True

    def gravar(self, arquivo_video, plano_m):
        self._arq_video = arquivo_video
        self.plano_px = [tuple(map(float, self.m_para_px(p[:2]))) for p in plano_m]

    def parar(self):
        self._rodando = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
        if self._video is not None:
            self._video.release()
            self._video = None
            print(f"[EKF] video salvo em {self._arq_video}")
        if self._arq_video and self.ultimo_quadro is not None:
            final = os.path.splitext(self._arq_video)[0] + "_final.png"
            cv2.imwrite(final, self.ultimo_quadro)
            print(f"[EKF] imagem final em {final}")

    def _desenhar(self, frame, med):
        img = frame.copy()
        pts = lambda l: np.array(l, dtype=np.int32).reshape(-1, 1, 2)
        if len(self.plano_px) > 1:
            cv2.polylines(img, [pts(self.plano_px)], False, (0, 215, 255), 2, cv2.LINE_AA)
        for p in self.plano_px:
            cv2.circle(img, tuple(map(int, p)), 6, (0, 215, 255), -1, cv2.LINE_AA)
        for trilha, cor in ((self.trilha_odo, (48, 114, 244)), (self.trilha_ekf, (224, 125, 37))):
            if len(trilha) > 1:
                cv2.polylines(img, [pts(trilha)], False, cor, 2, cv2.LINE_AA)
        for p in self.trilha_cam[::2]:
            cv2.circle(img, tuple(map(int, p)), 3, (0, 220, 0), -1, cv2.LINE_AA)
        if med is not None:
            cv2.circle(img, tuple(map(int, self.m_para_px(med["robo"]))), 9, (0, 220, 0), 2, cv2.LINE_AA)
        if self.trilha_ekf:
            cv2.circle(img, tuple(map(int, self.trilha_ekf[-1])), 6, (224, 125, 37), -1, cv2.LINE_AA)
        legenda = [("waypoints", (0, 215, 255)), ("camera", (0, 220, 0)),
                   ("EKF", (224, 125, 37)), ("odometria", (48, 114, 244))]
        cv2.rectangle(img, (5, 5), (190, 30 + 22 * len(legenda)), (0, 0, 0), -1)
        t = time.time() - (self.t_inicio or time.time())
        cv2.putText(img, f"t = {t:5.1f} s", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        for i, (nome, cor) in enumerate(legenda):
            y = 46 + 22 * i
            cv2.line(img, (12, y - 5), (34, y - 5), cor, 3)
            cv2.putText(img, nome, (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def _gravar_quadro(self, frame, med):
        if not self._arq_video:
            return
        if med is not None:
            self.trilha_cam.append(tuple(map(float, self.m_para_px(med["robo"]))))
        img = self._desenhar(frame, med)
        self.ultimo_quadro = img
        if self._video is None:
            h, w = img.shape[:2]
            self._video = cv2.VideoWriter(self._arq_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                          FPS_VIDEO, (w, h))
            self._quadros_video = 0
            self._t_video = time.time()
            if not self._video.isOpened():
                print("[EKF] nao consegui abrir o video; so a imagem final sera salva.")
        if self._video.isOpened():
            # repete quadros para o video ficar em tempo real
            alvo = int((time.time() - self._t_video) * FPS_VIDEO) + 1
            while self._quadros_video < alvo:
                self._video.write(img)
                self._quadros_video += 1

    def _loop(self):
        while self._rodando:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            med = self.medir(frame)
            if med is not None:
                with self._lock:
                    self._ultima = med
            try:
                self._gravar_quadro(frame, med)
            except Exception as e:
                print(f"[EKF] erro gravando video: {e}")
                self._arq_video = None

    def pegar(self):
        """Ultima medicao ainda nao usada (ou None)."""
        with self._lock:
            med, self._ultima = self._ultima, None
        return med

    def _escolher_robo(self, cands):
        """Escolhe, entre as manchas vermelhas, a que e o robo (ou None)."""
        if self.contorno_mesa is not None:
            cands = [c for c in cands if cv2.pointPolygonTest(
                self.contorno_mesa, (float(c[0]), float(c[1])), False) >= 0]
        if not cands:
            return None
        ref = self.previsto_px
        c = min(cands, key=lambda q: math.dist(q, ref))
        if math.dist(c, ref) <= self.gate_px:
            self._candidatos = []
            return c
        if not DETECTAR_SEQUESTRO:
            return None
        # sequestro: aceita uma mancha longe so se ela se repetir por N_CONFIRMA quadros
        if self._candidatos and math.dist(c, self._candidatos[-1]) > TOL_CONFIRMA_PX:
            self._candidatos = []
        self._candidatos.append(c)
        if len(self._candidatos) >= N_CONFIRMA:
            self._candidatos = []
            return c
        return None

    def medir(self, frame):
        robo_px = self._escolher_robo(detectar_candidatos_robo(frame))
        if robo_px is None:
            return None
        rx, ry = self.px_para_m(robo_px)

        theta = None
        if self.usar_rumo:
            f_px = detectar_frente_robo(frame)
            if f_px is not None:
                fx, fy = self.px_para_m(f_px)
                if math.hypot(fx - rx, fy - ry) > 0.01:
                    theta = math.atan2(fy - ry, fx - rx)

        vistos = [(centroide(p), len(p)) for p in
                  detectar_obstaculos(frame, inicio=robo_px, raio_exclusao_robo=self.raio_exclusao)]
        vistos += [(c, ASSINATURA_CANTO * (j + 1)) for j, c in enumerate(self.cantos_px)]

        z_t = []
        for c_px, s in vistos:
            cx, cy = self.px_para_m(c_px)
            dx, dy = cx - rx, cy - ry
            r = math.hypot(dx, dy)
            phi = wrap(math.atan2(dy, dx) - theta) if theta is not None else None
            z_t.append((r, phi, float(s)))
        # "robo" = posicao do MARCADOR vista pela camera
        return {"t": time.time(), "robo": (rx, ry), "theta": theta, "z": z_t}


# ---------------------------------------------------------------------------
# Integracao com o controlador do professor (RF_posicao_rv.py)
# ---------------------------------------------------------------------------
COLUNAS_LOG = ["t", "controle", "x_ekf", "y_ekf", "th_ekf_deg", "sx", "sy", "sth_deg", "pxy",
               "x_odo", "y_odo", "th_odo_deg", "v", "w", "x_cam", "y_cam",
               "marcos_usados", "sequestro"]


class LocalizadorEKF:
    """
    Ponte entre o EKF e o controlador (RF_posicao_rv.py, usado sem alteracoes):
      - receber_odom(): chamada pela thread serial a cada <O,...>; so enfileira a amostra;
      - obter_pose(): chamada a cada ciclo do controlador (20 Hz). Ela:
            1) processa as amostras de odometria da fila  -> predicao (linhas 2-7)
            2) pega a ultima medicao da camera            -> correcao (linhas 8-23)
            3) devolve a pose do EKF {"x","y","th"(graus)}.
    Todo o EKF roda na thread do controlador.

    O log (CSV + JSON com os waypoints) segue o formato do analisar_log.py.
    controle = "ekf" (o controlador usa a pose do EKF) ou "odometria" (o controlador usa a
    odometria e o EKF roda so para registro/comparacao).
    """

    def __init__(self, ekf, visao=None, escala_odom=1.0, arquivo_log=None,
                 controle="ekf", waypoints=None, meta_extra=None):
        self.ekf = ekf
        self.visao = visao
        self.escala_odom = escala_odom
        self.controle = controle
        self.fila = deque()
        self.t_ant = None
        self.odom = None                  # ultima odometria crua (x, y, th_deg, v, w)
        self.n_aceitas = 0
        self.cont_sequestro = 0
        self._sequestro = 0
        self.hist = []                    # (x_ekf, y_ekf) para o plot ao vivo
        self.t0 = time.time()
        self._log_f = None
        if arquivo_log:
            os.makedirs(os.path.dirname(arquivo_log) or ".", exist_ok=True)
            self._log_f = open(arquivo_log, "w", newline="", encoding="utf-8")
            self._log = csv.writer(self._log_f)
            self._log.writerow(COLUNAS_LOG)
            meta = {"controle": controle, "waypoints": [list(w) for w in (waypoints or [])],
                    "escala_odometria": escala_odom, "offset_marcador_m": OFFSET_MARCADOR_M,
                    "alfas": [ALFA1, ALFA2, ALFA3, ALFA4], "sigma_r": SIGMA_R,
                    "inflar_q_por_n": INFLAR_Q_POR_N, **(meta_extra or {})}
            with open(os.path.splitext(arquivo_log)[0] + ".json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=1)
            print(f"[EKF] log em {arquivo_log}")

    def receber_odom(self, x, y, th, v, w, t):
        self.fila.append((x, y, th, v, w, t))     # deque: seguro entre threads

    def _predicao(self):
        while self.fila:
            x, y, th, v, w, t = self.fila.popleft()
            k = self.escala_odom
            self.odom = (x * k, y * k, th, v * k, w)
            if self.t_ant is not None:
                dt = t - self.t_ant
                if 0 < dt <= DT_MAX:
                    # u_t = (v, w) medidos pelos encoders; v corrigido pela escala
                    self.ekf.predicao(v * self.escala_odom, w, dt)
            self.t_ant = t

    def _correcao(self, med):
        self.n_aceitas = self.ekf.correcao(med["z"], self.visao.mapa)

        # EXTRA (fora do livro): recuperacao de robo sequestrado (so se ligada)
        if not DETECTAR_SEQUESTRO:
            return
        mx, my = marcador_de(self.ekf.mu)
        erro = math.hypot(med["robo"][0] - mx, med["robo"][1] - my)
        self.cont_sequestro = self.cont_sequestro + 1 if erro > DIST_SEQUESTRO_M else 0
        if self.cont_sequestro >= QUADROS_SEQUESTRO:
            print(f"[EKF] robo sequestrado (erro {erro:.2f} m): reinicializando pela camera.")
            self.ekf.reinicializar(med["robo"][0], med["robo"][1], med["theta"])
            self.cont_sequestro = 0
            self._sequestro = 1

    def obter_pose(self):
        self._predicao()                               # 1) predicao
        med = self.visao.pegar() if self.visao else None
        if med is not None:
            self._correcao(med)                        # 2) correcao
        x, y, th = self.ekf.mu
        if self.visao is not None:
            # a visao procura o marcador perto de onde o EKF preve que ele esta;
            # a janela cresce com a incerteza (3 sigma), com minimo de GATE_ROBO_PX
            sxy = math.sqrt(max(self.ekf.Sigma[0, 0], self.ekf.Sigma[1, 1]))
            self.visao.gate_px = max(GATE_ROBO_PX, 3 * sxy * self.visao.px_por_m)
            self.visao.previsto_px = self.visao.m_para_px(marcador_de(self.ekf.mu))
            if self.visao.t_inicio is None:
                self.visao.t_inicio = time.time()
            self.visao.trilha_ekf.append(tuple(map(float, self.visao.previsto_px)))
            if self.odom is not None:
                self.visao.trilha_odo.append(tuple(map(float, self.visao.m_para_px(self.odom[:2]))))
        self.hist.append((x, y))
        self._registrar(med)
        return {"x": x, "y": y, "th": math.degrees(th)}  # 3) para o controlador

    def _registrar(self, med):
        if self._log_f is None:
            return
        x, y, th = self.ekf.mu
        P = self.ekf.Sigma
        sx, sy, sth = np.sqrt(np.maximum(np.diag(P), 0.0))
        odo = [f"{v:.4f}" for v in self.odom] if self.odom else [""] * 5
        if med is not None:   # camera ve o marcador; registra o CENTRO, comparavel ao EKF
            cam = [f"{v:.4f}" for v in centro_de(*med["robo"], th)]
            usados = self.n_aceitas
        else:
            cam, usados = ["", ""], ""
        self._log.writerow([f"{time.time() - self.t0:.3f}", self.controle,
                            f"{x:.4f}", f"{y:.4f}", f"{math.degrees(th):.2f}",
                            f"{sx:.4f}", f"{sy:.4f}", f"{math.degrees(sth):.2f}",
                            f"{P[0, 1]:.3e}", *odo, *cam, usados, self._sequestro])
        self._sequestro = 0

    def fechar(self):
        if self._log_f is not None:
            self._log_f.close()
            self._log_f = None

    def resumo(self):
        x, y, th = self.ekf.mu
        sx, sy, sth = np.sqrt(np.maximum(np.diag(self.ekf.Sigma), 0.0))
        return (f"EKF x={x:+.3f} y={y:+.3f} th={math.degrees(th):+6.1f}°  "
                f"σ=({sx * 100:.1f}cm, {sy * 100:.1f}cm, {math.degrees(sth):.1f}°)  "
                f"features={self.n_aceitas}")
