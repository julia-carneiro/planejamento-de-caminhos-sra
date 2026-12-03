"""
Roteiro 3 - Localizacao por Filtro de Kalman Estendido (EKF) + controle de pose.

Este arquivo tem tudo o que o roteiro pede, em tres pecas:

  EKF             -> estado (x, y, theta) + covariancia P.
                     predizer(): modelo cinematico diferencial com a odometria (encoders).
                     corrigir_marco(): correcao por marco (distancia e, opcionalmente, rumo).
  VisaoEKF        -> thread da camera: detecta o robo e os poligonos (marcos) a cada
                     quadro e gera as observacoes relativas robo->marco.
  RobotRunnerEKF  -> o RobotRunner do RF (loop de 100 Hz, PositionController, troca de
                     waypoints, envio de <V,v,w>), mas usando a pose CORRIGIDA pelo EKF
                     no lugar da odometria crua. Tambem grava um CSV para os experimentos.

Referencial do mundo: o mesmo dos waypoints (calibracao.pixel_para_real):
origem = posicao inicial do robo, X = frente inicial do robo, Y = esquerda, theta anti-horario.
"""
import csv
import math
import os
import threading
import time

import numpy as np
import cv2

import RF_High_Level_Position_Control_TEC220 as rf
from identificar_formas import (abrir_camera, detectar_robo, detectar_frente_robo,
                                detectar_obstaculos)
from calibracao import pixel_para_real

# ---------------------------------------------------------------------------
# Parametros de ruido (ajuste experimental)
# ---------------------------------------------------------------------------
# Odometria: desvio padrao proporcional ao movimento (modelo de Thrun, cap. 5)
ALFA_D = 0.05            # m de erro por m percorrido
ALFA_TH = 0.05           # rad de erro por rad girado
ALFA_TH_D = 0.10         # rad de erro por m percorrido (derrapagem gira o robo)
SIGMA_D_MIN = 1e-4       # piso para nao zerar o ruido com o robo parado
SIGMA_TH_MIN = math.radians(0.05)

# Visao: ruido das observacoes de marco
SIGMA_R = 0.02                 # m  (distancia robo->marco)
SIGMA_PHI = math.radians(5.0)  # rad (rumo robo->marco, so com marcador de frente)

# Pose inicial
SIGMA_XY_0 = 0.02
SIGMA_TH_0 = math.radians(10.0)

# Validacao de observacao (gate de Mahalanobis, 99%): 1 e 2 graus de liberdade
CHI2_1 = 6.63
CHI2_2 = 9.21

# Robo sequestrado: se a camera ve o robo longe da estimativa por N quadros seguidos,
# reinicializa a pose pelo que a camera ve
DIST_SEQUESTRO_M = 0.15
QUADROS_SEQUESTRO = 10

ASSOC_MAX_PX = 30        # distancia maxima (px) para associar poligono detectado -> marco do mapa


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def centroide(poly):
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    M = cv2.moments(p)
    if abs(M["m00"]) < 1e-9:
        c = p.reshape(-1, 2).mean(axis=0)
        return float(c[0]), float(c[1])
    return M["m10"] / M["m00"], M["m01"] / M["m00"]


# ---------------------------------------------------------------------------
# EKF
# ---------------------------------------------------------------------------
class EKF:
    def __init__(self, x0=0.0, y0=0.0, th0=0.0, sigma_xy=SIGMA_XY_0, sigma_th=SIGMA_TH_0):
        self.mu = np.array([x0, y0, th0], dtype=float)
        self.P = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_th ** 2])

    # ---- Predicao ---------------------------------------------------------
    def predizer(self, dd, dth):
        """dd = deslocamento linear (m), dth = rotacao (rad) medidos pelos encoders."""
        x, y, th = self.mu
        thm = th + dth / 2.0
        c, s = math.cos(thm), math.sin(thm)

        # g(mu, u): cinematica diferencial
        self.mu = np.array([x + dd * c, y + dd * s, wrap(th + dth)])

        # Jacobiana em relacao ao estado
        G = np.array([[1.0, 0.0, -dd * s],
                      [0.0, 1.0,  dd * c],
                      [0.0, 0.0,  1.0]])
        # Jacobiana em relacao a entrada (dd, dth)
        V = np.array([[c, -0.5 * dd * s],
                      [s,  0.5 * dd * c],
                      [0.0, 1.0]])
        # Ruido da entrada: cresce com o quanto o robo andou/girou
        sd = ALFA_D * abs(dd) + SIGMA_D_MIN
        sth = ALFA_TH * abs(dth) + ALFA_TH_D * abs(dd) + SIGMA_TH_MIN
        M = np.diag([sd ** 2, sth ** 2])

        self.P = G @ self.P @ G.T + V @ M @ V.T

    # ---- Correcao (um marco) ---------------------------------------------
    def corrigir_marco(self, marco, r, phi=None, inflar=1.0):
        """
        marco = (mx, my) posicao conhecida do marco no mundo.
        r = distancia medida robo->marco; phi = rumo medido (rad, no referencial do robo)
        ou None quando a camera nao fornece a orientacao do robo.
        inflar multiplica Q: as N medidas de um quadro vem da mesma deteccao do robo
        (correlacionadas), entao cada uma entra com N vezes a variancia.
        Retorna True se a observacao foi aceita.
        """
        x, y, th = self.mu
        dx, dy = marco[0] - x, marco[1] - y
        q = dx * dx + dy * dy
        sq = math.sqrt(q)
        if sq < 1e-3:
            return False

        if phi is None:
            z = np.array([r])
            z_hat = np.array([sq])
            H = np.array([[-dx / sq, -dy / sq, 0.0]])
            Q = np.array([[SIGMA_R ** 2]])
            limite = CHI2_1
        else:
            z = np.array([r, phi])
            z_hat = np.array([sq, wrap(math.atan2(dy, dx) - th)])
            H = np.array([[-dx / sq, -dy / sq,  0.0],
                          [ dy / q,  -dx / q,  -1.0]])
            Q = np.diag([SIGMA_R ** 2, SIGMA_PHI ** 2])
            limite = CHI2_2
        Q = Q * inflar

        nu = z - z_hat                      # inovacao
        if phi is not None:
            nu[1] = wrap(nu[1])
        S = H @ self.P @ H.T + Q            # covariancia da inovacao
        S_inv = np.linalg.inv(S)
        if float(nu @ S_inv @ nu) > limite:  # observacao incoerente -> descarta
            return False

        K = self.P @ H.T @ S_inv            # ganho de Kalman
        self.mu = self.mu + K @ nu
        self.mu[2] = wrap(self.mu[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ Q @ K.T   # forma de Joseph (P simetrica e >= 0)
        return True

    def reinicializar(self, x, y, th=None, sigma_xy=0.05, sigma_th=math.radians(45)):
        if th is None:
            th = self.mu[2]
        else:
            sigma_th = math.radians(10)
        self.mu = np.array([x, y, wrap(th)])
        self.P = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_th ** 2])


# ---------------------------------------------------------------------------
# Visao: observacoes dos marcos em tempo real
# ---------------------------------------------------------------------------
class VisaoEKF:
    """
    Thread da camera. A cada quadro:
      1. detecta o robo (marcador vermelho) e, se usar_rumo, o marcador da frente;
      2. detecta os poligonos e associa cada um ao marco mais proximo do mapa;
      3. calcula a observacao relativa robo->marco: distancia r (e rumo phi).
    Os marcos fixos (cantos da mesa) nao precisam ser redetectados: a camera e fixa.
    """

    def __init__(self, px_por_m, origem_px, frente, marcos_px, marcos_fixos_px=(),
                 raio_exclusao_px=60, usar_rumo=False):
        self.px_por_m = px_por_m
        self.origem = origem_px
        self.frente = frente
        self.marcos_px = [tuple(map(float, m)) for m in marcos_px]
        self.marcos_fixos_px = [tuple(map(float, m)) for m in marcos_fixos_px]
        self.marcos_m = [self.px_para_m(p) for p in self.marcos_px + self.marcos_fixos_px]
        self.raio_exclusao = raio_exclusao_px
        self.usar_rumo = usar_rumo
        self._lock = threading.Lock()
        self._ultima = None
        self._rodando = False
        self._cap = None
        self._thread = None

    def px_para_m(self, p):
        return pixel_para_real([p], self.px_por_m, origem=self.origem, frente=self.frente)[0]

    def iniciar(self):
        self._cap = abrir_camera()
        if not self._cap.isOpened():
            print("[EKF] Camera nao abriu: EKF vai rodar so com odometria (predicao).")
            return False
        self._rodando = True
        self._thread = threading.Thread(target=self._loop, name="visao-ekf", daemon=True)
        self._thread.start()
        print(f"[EKF] Visao iniciada com {len(self.marcos_m)} marcos "
              f"({len(self.marcos_px)} poligonos + {len(self.marcos_fixos_px)} cantos da mesa).")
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
        """Ultima observacao ainda nao usada (ou None)."""
        with self._lock:
            med, self._ultima = self._ultima, None
        return med

    def medir(self, frame):
        robo_px = detectar_robo(frame)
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

        # poligonos vistos agora -> associacao com o mapa pelo vizinho mais proximo
        polys = detectar_obstaculos(frame, inicio=robo_px, raio_exclusao_robo=self.raio_exclusao)
        cents = np.array([centroide(p) for p in polys]) if polys else np.empty((0, 2))
        vistos = []
        for i, m in enumerate(self.marcos_px):
            if len(cents):
                d = np.hypot(cents[:, 0] - m[0], cents[:, 1] - m[1])
                k = int(np.argmin(d))
                if d[k] <= ASSOC_MAX_PX:
                    vistos.append((i, tuple(cents[k])))
        n = len(self.marcos_px)
        vistos += [(n + j, m) for j, m in enumerate(self.marcos_fixos_px)]

        medidas = []
        for i, c_px in vistos:
            cx, cy = self.px_para_m(c_px)
            dx, dy = cx - rx, cy - ry
            r = math.hypot(dx, dy)
            phi = wrap(math.atan2(dy, dx) - theta) if theta is not None else None
            medidas.append((i, r, phi))
        return {"t": time.time(), "robo": (rx, ry), "theta": theta, "medidas": medidas}


# ---------------------------------------------------------------------------
# Loop de navegacao com EKF (reaproveita o RobotRunner do RF)
# ---------------------------------------------------------------------------
def config_ekf():
    """Tolerancias um pouco maiores que as da odometria pura: a pose do EKF tem ruido de cm."""
    return rf.HLCConfig(eps_pos=0.03, eps_th_deg=3.0, d_sai_deg=3.0)


class RobotRunnerEKF(rf.RobotRunner):
    """
    O RobotRunner original chama read_odom_nowait() a cada ciclo (100 Hz) e passa a pose
    ao PositionController. Aqui esse metodo vira o passo do EKF:
        odometria nova -> predicao;  observacao da camera nova -> correcao por marco;
    e devolve a pose CORRIGIDA no lugar da odometria. Todo o resto (troca de waypoint
    por tolerancia, controlador de pose, <V,v,w>, watchdog) e o codigo do Roteiro 1.
    """

    def __init__(self, ser, rx_q, ekf, visao=None, cfg=None, escala_odom=1.0, arquivo_log=None,
                 controle="ekf"):
        super().__init__(ser, rx_q, cfg or config_ekf())
        self.ekf = ekf
        self.visao = visao
        self.escala_odom = escala_odom
        self.controle = controle          # "ekf" ou "odometria" (baseline: EKF so registrado)
        self.odom_ant = None
        self.pose_odo = ekf.mu.copy()     # odometria pura no mesmo referencial (comparacao)
        self.ultima_cam = None
        self.n_usados = 0
        self.cont_sequestro = 0
        self.hist = []                    # (x_ekf, y_ekf) para o plot ao vivo
        self.hist_odo = []
        self.hist_cam = []
        self.sequestros = 0
        self.t0 = time.time()
        self._log_f = None
        if arquivo_log:
            os.makedirs(os.path.dirname(arquivo_log) or ".", exist_ok=True)
            self._log_f = open(arquivo_log, "w", newline="")
            self._log = csv.writer(self._log_f)
            self._log.writerow(["t", "x_ekf", "y_ekf", "th_ekf_deg", "sx", "sy", "sth_deg",
                                "x_odo", "y_odo", "th_odo_deg", "x_cam", "y_cam",
                                "marcos_usados", "wp_x", "wp_y", "wp_th", "v", "w",
                                "controle", "sequestro", "pxy"])
            print(f"[EKF] log em {arquivo_log}")

    # ---- passo do EKF ----------------------------------------------------
    def _predizer(self, odom):
        if self.odom_ant is None:
            self.odom_ant = odom
            return
        a = self.odom_ant
        th1 = math.radians(a.th_deg)
        dth = wrap(math.radians(odom.th_deg) - th1)
        thm = th1 + dth / 2.0
        # deslocamento no sentido da frente do robo (negativo se andou de re)
        dd = ((odom.x - a.x) * math.cos(thm) + (odom.y - a.y) * math.sin(thm)) * self.escala_odom
        self.odom_ant = odom

        self.ekf.predizer(dd, dth)

        x, y, th = self.pose_odo
        tm = th + dth / 2.0
        self.pose_odo = np.array([x + dd * math.cos(tm), y + dd * math.sin(tm), wrap(th + dth)])

    def _corrigir(self, med):
        usados = 0
        n = max(len(med["medidas"]), 1)
        for i, r, phi in med["medidas"]:
            if self.ekf.corrigir_marco(self.visao.marcos_m[i], r, phi, inflar=n):
                usados += 1
        self.n_usados = usados
        self.ultima_cam = med["robo"]
        self.hist_cam.append(med["robo"])

        # robo sequestrado: camera ve o robo longe da estimativa por varios quadros
        erro = math.hypot(med["robo"][0] - self.ekf.mu[0], med["robo"][1] - self.ekf.mu[1])
        self.cont_sequestro = self.cont_sequestro + 1 if erro > DIST_SEQUESTRO_M else 0
        if self.cont_sequestro >= QUADROS_SEQUESTRO:
            print(f"[EKF] robo sequestrado (erro {erro:.2f} m): reinicializando pela camera.")
            self.ekf.reinicializar(med["robo"][0], med["robo"][1], med["theta"])
            self.cont_sequestro = 0
            self.sequestros += 1
            return True
        return False

    def read_odom_nowait(self):
        odom = super().read_odom_nowait()
        if odom is not None:
            self._predizer(odom)                       # 1) predicao
        med = self.visao.pegar() if self.visao else None
        sequestro = self._corrigir(med) if med is not None else False   # 2) correcao por marco
        if odom is None:
            return None
        x, y, th = self.ekf.mu
        self.hist.append((x, y))
        self.hist_odo.append((self.pose_odo[0], self.pose_odo[1]))
        self._registrar(med, odom, sequestro)
        if self.controle == "odometria":
            x, y, th = self.pose_odo
        return rf.Odom(x, y, math.degrees(th), odom.v, odom.w, odom.t_ms)   # 3) pose do controlador

    def _registrar(self, med, odom, sequestro):
        if self._log_f is None:
            return
        x, y, th = self.ekf.mu
        sx, sy, sth = np.sqrt(np.maximum(np.diag(self.ekf.P), 0.0))
        xo, yo, tho = self.pose_odo
        cam = med["robo"] if med is not None else ("", "")
        wp = self.current or ("", "", "")
        self._log.writerow([f"{time.time() - self.t0:.3f}", f"{x:.4f}", f"{y:.4f}",
                            f"{math.degrees(th):.2f}", f"{sx:.4f}", f"{sy:.4f}",
                            f"{math.degrees(sth):.2f}", f"{xo:.4f}", f"{yo:.4f}",
                            f"{math.degrees(tho):.2f}", *cam,
                            self.n_usados if med is not None else "", *wp,
                            f"{odom.v:.4f}", f"{odom.w:.4f}", self.controle, int(sequestro),
                            f"{self.ekf.P[0, 1]:.3e}"])

    def run_loop(self, timeout_s=120.0, verbose=True):
        try:
            return super().run_loop(timeout_s=timeout_s, verbose=verbose)
        finally:
            if self._log_f is not None:
                self._log_f.close()
                self._log_f = None

    def resumo(self):
        x, y, th = self.ekf.mu
        sx, sy, sth = np.sqrt(np.maximum(np.diag(self.ekf.P), 0.0))
        return (f"EKF x={x:+.3f} y={y:+.3f} th={math.degrees(th):+6.1f}°  "
                f"sd=({sx * 100:.1f}cm, {sy * 100:.1f}cm, {math.degrees(sth):.1f}°)  "
                f"marcos={self.n_usados}")
