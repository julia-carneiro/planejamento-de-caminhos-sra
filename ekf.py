"""
Roteiro 3 - Localizacao por EKF seguindo Thrun, Burgard & Fox, "Probabilistic Robotics",
secoes 7.4 e 7.5:

  Tabela 7.2  EKF_localization_known_correspondences  (predicao + correcao por marco)
  Tabela 7.3  EKF_localization                        (correspondencia por maxima verossimilhanca)

Este arquivo implementa a Tabela 7.3 (que contem a 7.2) com a notacao do livro:
  mu, Sigma          crenca gaussiana da pose (x, y, theta)
  u_t = (v, w)       modelo de movimento por VELOCIDADE (secao 5.3), v e w vindos dos encoders
  z_t^i = (r, phi, s) cada marco visto: distancia, rumo e assinatura
  m = [(m_x, m_y, m_s)]  mapa de marcos (pontos) com posicao e assinatura conhecidas

Pecas:
  EKF             -> predicao() = linhas 2-7;  correcao() = linhas 8-23.
  VisaoEKF        -> thread da camera: gera as features z_t^i a cada quadro.
  LocalizadorEKF  -> ponte com o controlador do professor (RF_posicao_rv.py): recebe a
                     odometria do robo e fornece a pose corrigida ao controlador_posicao.
                     Grava CSV para os experimentos.

Referencial do mundo: o mesmo dos waypoints (calibracao.pixel_para_real):
origem = posicao inicial do robo, X = direita da tela (o robo sempre comeca olhando para +x),
Y = cima da tela, theta anti-horario, theta inicial = 0.
"""
import csv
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
# Obs.: como no livro, o ruido entra a cada passo de predicao; estes valores foram
# escolhidos para predicao a ~100 Hz (Dt ~ 0,01 s). Dao, aproximadamente:
#   ~5 cm de desvio por metro andado, ~5 graus por metro andado, ~10% do angulo girado.
ALFA1 = 1.2     # ruido em v devido a v
ALFA2 = 0.1     # ruido em v devido a w
ALFA3 = 4.0     # ruido em w devido a v  (derrapagem ao andar)
ALFA4 = 2.5     # ruido em w devido a w  (derrapagem ao girar)

# Linha 8: Q_t = diag(sigma_r^2, sigma_phi^2, sigma_s^2)
SIGMA_R = 0.02                 # m
SIGMA_PHI = math.radians(5.0)  # rad
SIGMA_S = 1.0                  # assinatura = numero de vertices do poligono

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
        if abs(w) > 1e-6:
            r = v / w
            G = np.array([[1, 0, -r * math.cos(th) + r * math.cos(th2)],    # linha 3
                          [0, 1, -r * math.sin(th) + r * math.sin(th2)],
                          [0, 0, 1]])
            V = np.array([[(-math.sin(th) + math.sin(th2)) / w,               # linha 4
                           v * (math.sin(th) - math.sin(th2)) / w ** 2 + v * math.cos(th2) * dt / w],
                          [(math.cos(th) - math.cos(th2)) / w,
                           -v * (math.cos(th) - math.cos(th2)) / w ** 2 + v * math.sin(th2) * dt / w],
                          [0, dt]])
        else:                                                      # limites para w -> 0
            G = np.array([[1, 0, -v * dt * math.sin(th)],
                          [0, 1,  v * dt * math.cos(th)],
                          [0, 0, 1]])
            V = np.array([[dt * math.cos(th), -0.5 * v * dt ** 2 * math.sin(th)],
                          [dt * math.sin(th),  0.5 * v * dt ** 2 * math.cos(th)],
                          [0, dt]])
        M = np.diag([ALFA1 * v ** 2 + ALFA2 * w ** 2,                       # linha 5
                     ALFA3 * v ** 2 + ALFA4 * w ** 2])
        self.mu = g_movimento(self.mu, v, w, dt)                            # linha 6
        self.Sigma = G @ self.Sigma @ G.T + V @ M @ V.T                     # linha 7

    # ---- Modelo de medicao h(mu, m_k) e Jacobiana H (linhas 11-13) --------
    @staticmethod
    def _h(mu, mk, com_rumo):
        dx, dy = mk[0] - mu[0], mk[1] - mu[1]
        q = dx * dx + dy * dy                                               # linha 11
        sq = math.sqrt(q)
        if com_rumo:
            z_hat = np.array([sq, wrap(math.atan2(dy, dx) - mu[2]), mk[2]])  # linha 12
            H = np.array([[-dx / sq, -dy / sq,  0],                          # linha 13
                          [ dy / q,  -dx / q,  -1],
                          [ 0,        0,        0]])
        else:   # sem orientacao medida pela camera: so as linhas de r e s
            z_hat = np.array([sq, mk[2]])
            H = np.array([[-dx / sq, -dy / sq, 0],
                          [ 0,        0,       0]])
        return z_hat, H

    # ---- Linhas 8-23: correcao com correspondencia por maxima verossimilhanca
    def correcao(self, z_t, mapa):
        """
        z_t  = lista de features (r, phi, s); phi = None se a camera nao mede o rumo.
        mapa = lista de marcos (m_x, m_y, m_s).
        Retorna o numero de features aceitas.
        """
        aceitas = 0
        for z in z_t:                                                       # linha 9
            com_rumo = z[1] is not None
            zi = np.array(z) if com_rumo else np.array([z[0], z[2]])
            Q = np.diag([SIGMA_R ** 2, SIGMA_PHI ** 2, SIGMA_S ** 2] if com_rumo
                        else [SIGMA_R ** 2, SIGMA_S ** 2])                  # linha 8

            melhor = None
            for mk in mapa:                                                 # linha 10
                if (mk[0] - self.mu[0]) ** 2 + (mk[1] - self.mu[1]) ** 2 < 1e-6:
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
            aceitas += 1
        return aceitas                                     # linhas 21-23: mu_t, Sigma_t

    def reinicializar(self, x, y, th=None, sigma_xy=0.05, sigma_th=math.radians(45)):
        if th is None:
            th = self.mu[2]
        else:
            sigma_th = math.radians(10)
        self.mu = np.array([x, y, wrap(th)])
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
      3. os cantos da mesa tambem viram features (s = 0); a camera e fixa, entao
         nao precisam ser redetectados.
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
        self.previsto_px = tuple(origem_px)  # posicao prevista pelo EKF (atualizada pelo LocalizadorEKF)
        self.gate_px = GATE_ROBO_PX
        self._candidatos = []                # (sequestro) posicoes longe aguardando confirmacao
        self._lock = threading.Lock()
        self._ultima = None
        self._rodando = False
        self._cap = None
        self._thread = None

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

    def parar(self):
        self._rodando = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()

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
        return {"t": time.time(), "robo": (rx, ry), "theta": theta, "z": z_t}


# ---------------------------------------------------------------------------
# Integracao com o controlador do professor (RF_posicao_rv.py)
# ---------------------------------------------------------------------------
class LocalizadorEKF:
    """
    Ponte entre o EKF e o controlador (RF_posicao_rv.py, usado sem alteracoes):
      - receber_odom(): chamada pela thread serial a cada <O,...>; so enfileira a amostra;
      - obter_pose(): chamada a cada ciclo do controlador (20 Hz). Ela:
            1) processa as amostras de odometria da fila  -> predicao (linhas 2-7)
            2) pega a ultima medicao da camera            -> correcao (linhas 8-23)
            3) devolve a pose do EKF {"x","y","th"(graus)} ao controlador_posicao.
    Todo o EKF roda na thread do controlador.
    """

    def __init__(self, ekf, visao=None, escala_odom=1.0, arquivo_log=None):
        self.ekf = ekf
        self.visao = visao
        self.escala_odom = escala_odom
        self.fila = deque()
        self.t_ant = None
        self.odom = None                  # ultima odometria crua (x, y, th_deg)
        self.n_aceitas = 0
        self.cont_sequestro = 0
        self.hist = []                    # (x_ekf, y_ekf) para o plot ao vivo
        self.t0 = time.time()
        self._log_f = None
        if arquivo_log:
            os.makedirs(os.path.dirname(arquivo_log) or ".", exist_ok=True)
            self._log_f = open(arquivo_log, "w", newline="")
            self._log = csv.writer(self._log_f)
            self._log.writerow(["t", "x_ekf", "y_ekf", "th_ekf_deg", "sx", "sy", "sth_deg",
                                "x_odo", "y_odo", "th_odo_deg", "x_cam", "y_cam",
                                "features_aceitas"])
            print(f"[EKF] log em {arquivo_log}")

    def receber_odom(self, x, y, th, v, w, t):
        self.fila.append((x, y, th, v, w, t))     # deque: seguro entre threads

    def _predicao(self):
        while self.fila:
            x, y, th, v, w, t = self.fila.popleft()
            self.odom = (x, y, th)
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
        erro = math.hypot(med["robo"][0] - self.ekf.mu[0], med["robo"][1] - self.ekf.mu[1])
        self.cont_sequestro = self.cont_sequestro + 1 if erro > DIST_SEQUESTRO_M else 0
        if self.cont_sequestro >= QUADROS_SEQUESTRO:
            print(f"[EKF] robo sequestrado (erro {erro:.2f} m): reinicializando pela camera.")
            self.ekf.reinicializar(med["robo"][0], med["robo"][1], med["theta"])
            self.cont_sequestro = 0

    def obter_pose(self):
        self._predicao()                               # 1) predicao
        med = self.visao.pegar() if self.visao else None
        if med is not None:
            self._correcao(med)                        # 2) correcao
        x, y, th = self.ekf.mu
        if self.visao is not None:
            # a visao procura o robo perto de onde o EKF preve que ele esta;
            # a janela cresce com a incerteza (3 sigma), com minimo de GATE_ROBO_PX
            sxy = math.sqrt(max(self.ekf.Sigma[0, 0], self.ekf.Sigma[1, 1]))
            self.visao.gate_px = max(GATE_ROBO_PX, 3 * sxy * self.visao.px_por_m)
            self.visao.previsto_px = self.visao.m_para_px((x, y))
        self.hist.append((x, y))
        self._registrar(med)
        return {"x": x, "y": y, "th": math.degrees(th)}  # 3) para o controlador

    def _registrar(self, med):
        if self._log_f is None:
            return
        x, y, th = self.ekf.mu
        sx, sy, sth = np.sqrt(np.maximum(np.diag(self.ekf.Sigma), 0.0))
        odo = [f"{v:.4f}" for v in self.odom] if self.odom else ["", "", ""]
        cam = med["robo"] if med is not None else ("", "")
        # x_odo/y_odo/th_odo = pose da odometria do firmware (sem EKF), mesmo referencial
        self._log.writerow([f"{time.time() - self.t0:.3f}", f"{x:.4f}", f"{y:.4f}",
                            f"{math.degrees(th):.2f}", f"{sx:.4f}", f"{sy:.4f}",
                            f"{math.degrees(sth):.2f}", *odo, *cam,
                            self.n_aceitas if med is not None else ""])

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
