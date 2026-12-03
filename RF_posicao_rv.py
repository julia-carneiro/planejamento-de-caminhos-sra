"""
posicao_rv.py — Controlador Cinemático de POSIÇÃO por Referência Variável
               (Roteiro Secção 4) com HISTERESE GIRAR->ANDAR.

Uso no IDLE:
    >>> iniciar()
    >>> ir_para(0.5, 0.5)
    >>> ir_para(1.0, 0.0, th_d_deg=90.0)
    >>> executar_trajetoria([(1,0), (1,1), (0,1), (0,0)])
    >>> parar()
    >>> fechar()

Protocolo com o firmware (main.c):
    TX: <V,v,w>   <P>   <Z,x,y,th>
    RX: <O,x,y,th,v,w>   <OK>   <ERR>   BOOT
"""

import time
import threading
import math
import serial


# =============================================================================
#  PARÂMETROS DO ROBÔ
# =============================================================================
# Roteiro (Sec. 1.4/7.2): R=0.04, L=0.26
# Teu firmware (main.c):  R=0.0425, L=0.175
ROBOT_R = 0.0425        # raio da roda [m]
ROBOT_L = 0.175         # distância entre rodas [m]

# ---- Ganhos (roteiro Sec. 4.5) ----
K_l   = 0.6             # ganho de deslocamento              (eq. 38)
K_th  = 0.4             # ganho de orientação                (eq. 39)

# ---- Histerese (resolve oscilação GIRAR<->ANDAR) ----
DELTA_GIRAR  = 0.15     # rad ≈ 8.6° — entra em ANDAR quando |Δθ| < isto
DELTA_REGIAR = 0.45     # rad ≈ 25.8° — volta a GIRAR se |Δθ| > isto

# ---- Saturação (roteiro Sec. 4.6) ----
V_MAX = 0.3             # m/s                                (eq. 41)
W_MAX = 1.0             # rad/s                              (eq. 42)

# ---- Tolerâncias (roteiro Sec. 3) ----
EPS_P  = 0.03           # tol_pos [m]                        (eq. 16)
EPS_TH = math.pi / 90.0 # tol_ang [rad] ≈ 2°                 (eq. 18)

# ---- Limites do link serial (firmware clampa nisto) ----
LINK_V_MAX = 0.5
LINK_W_MAX = 3.0

# ---- Frequência de controle ----
CTRL_HZ = 20.0
CTRL_DT = 1.0 / CTRL_HZ


# =============================================================================
#  CLIENTE SERIAL (embutido — sem ficheiros externos)
# =============================================================================
class _RobotClient:
    def __init__(self, port="COM14", baud=115200):
        self.ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        self._lock = threading.Lock()
        self._running = False
        self._reader_thread = None
        self._keepalive_thread = None
        self._keepalive_stop = threading.Event()

        self.pose = {"x": 0.0, "y": 0.0, "th": 0.0}
        self.telemetry = {"v": 0.0, "w": 0.0}
        self.ref = {"v": 0.0, "w": 0.0}
        self.ref_active = False
        self.odom_count = 0

    def start(self):
        self._running = True
        self._reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True)
        self._reader_thread.start()
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, daemon=True)
        self._keepalive_thread.start()

    def stop(self):
        try:
            self.stop_motion()
            time.sleep(0.05)
        except Exception:
            pass
        self._keepalive_stop.set()
        self._running = False
        if self._reader_thread:
            self._reader_thread.join(timeout=1.0)
        if self._keepalive_thread:
            self._keepalive_thread.join(timeout=1.0)
        if self.ser.is_open:
            self.ser.close()

    def _send(self, s):
        data = (s + "\n").encode("ascii")
        with self._lock:
            try:
                self.ser.write(data)
                self.ser.flush()
            except serial.SerialException as e:
                print(f"[erro escrita] {e}")

    def _keepalive_loop(self):
        while not self._keepalive_stop.is_set():
            if self.ref_active:
                self._send(f"<V,{self.ref['v']:.4f},{self.ref['w']:.4f}>")
            self._keepalive_stop.wait(0.10)

    def _reader_loop(self):
        while self._running:
            try:
                raw = self.ser.readline()
            except serial.SerialException:
                time.sleep(0.01)
                continue
            if not raw:
                continue
            line = raw.decode("ascii", errors="ignore").strip()
            if line:
                self._handle_line(line)

    def _handle_line(self, line):
        if line.startswith("<O,") and line.endswith(">"):
            try:
                parts = line[3:-1].split(",")
                if len(parts) != 5:
                    return
                x, y, th, v, w = (float(p) for p in parts)
            except (ValueError, IndexError):
                return
            with self._lock:
                self.pose.update(x=x, y=y, th=th)
                self.telemetry.update(v=v, w=w)
                self.odom_count += 1

    def set_velocity(self, v, w):
        v = max(-LINK_V_MAX, min(LINK_V_MAX, float(v)))
        w = max(-LINK_W_MAX, min(LINK_W_MAX, float(w)))
        self.ref["v"], self.ref["w"] = v, w
        self.ref_active = True
        self._send(f"<V,{v:.4f},{w:.4f}>")

    def stop_motion(self):
        self.ref["v"] = self.ref["w"] = 0.0
        self.ref_active = False
        self._send("<P>")

    def set_pose(self, x, y, th_deg):
        self._send(f"<Z,{float(x):.4f},{float(y):.4f},{float(th_deg):.2f}>")

    def get_state(self):
        with self._lock:
            return dict(self.pose), dict(self.telemetry)


# =============================================================================
#  MATEMÁTICA (roteiro Secção 2 e 8)
# =============================================================================
def normalize(angle_rad):
    """normalize(θ) = atan2(sin θ, cos θ)     (eq. 85)"""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def sat(x, a, b):
    """Saturação     (eq. 35)"""
    return max(a, min(b, x))


# =============================================================================
#  CONTROLADOR 1 — POSIÇÃO COM HISTERESE
# =============================================================================
_fase_atual = "INICIAL"     # "INICIAL" | "GIRAR" | "ANDAR"


def controlador_posicao(x, y, th_rad, xd, yd):
    """
    Entrada:  pose actual (x, y, th_rad) e alvo (xd, yd)
    Saída:    (v, omega, fase_str)

    Máquina de fases:
        INICIAL → decide GIRAR ou ANDAR consoante |Δθ|
        GIRAR   → v=0, w=Kθ·Δθ      (só roda no lugar)
        ANDAR   → v=Kl·Δl·cos(Δθ), w=Kθ·Δθ   (só avança)

    Histerese:
        GIRAR → ANDAR  quando |Δθ| < DELTA_GIRAR  (8.6°)
        ANDAR → GIRAR  quando |Δθ| > DELTA_REGIAR (25.8°)

    Isto evita a oscilação GIRAR<->ANDAR que ocorre com δ=0.1 do roteiro.
    """
    global _fase_atual

    # --- eq. 24: distância Euclidiana ---
    dx = xd - x
    dy = yd - y
    delta_l = math.sqrt(dx * dx + dy * dy)

    # --- eq. 25–27: erro de orientação normalizado ---
    theta_d  = math.atan2(dy, dx)
    delta_th = normalize(theta_d - th_rad)

    # --- eq. 28: zona morta ---
    if delta_l < EPS_P:
        _fase_atual = "INICIAL"
        return 0.0, 0.0, "CONVERGIU"

    # --- transições de fase com histerese ---
    if _fase_atual == "INICIAL":
        _fase_atual = "GIRAR" if abs(delta_th) > DELTA_GIRAR else "ANDAR"
    elif _fase_atual == "GIRAR":
        if abs(delta_th) < DELTA_GIRAR:
            _fase_atual = "ANDAR"
    elif _fase_atual == "ANDAR":
        if abs(delta_th) > DELTA_REGIAR:
            _fase_atual = "GIRAR"

    # --- lei de controle da fase ---
    if _fase_atual == "GIRAR":
        v = 0.0                                    # eq. 30
        w = K_th * delta_th
        fase = "GIRAR"
    else:  # ANDAR
        v = K_l * delta_l * math.cos(delta_th)     # eq. 32
        w = K_th * delta_th
        fase = "ANDAR"

    # --- saturação ---
    v = sat(v, -V_MAX, V_MAX)                      # eq. 33
    w = sat(w, -W_MAX, W_MAX)                      # eq. 34

    return v, w, fase


# =============================================================================
#  API DE ALTO NÍVEL
# =============================================================================
_robot = None


def iniciar(port="COM14"):
    global _robot, _fase_atual
    if _robot is not None:
        print("Já está ligado. Usa fechar() primeiro.")
        return
    _robot = _RobotClient(port)
    _robot.start()
    _fase_atual = "INICIAL"
    print(f"Ligado em {port} a 115200 baud. Pronto.")


def fechar():
    global _robot
    if _robot is None:
        print("Não está ligado.")
        return
    _robot.stop()
    _robot = None
    print("Desligado.")


def _check():
    if _robot is None:
        raise RuntimeError("Chama iniciar() primeiro!")


def estado():
    _check()
    p, tel = _robot.get_state()
    print(f"pose:  x={p['x']:+.3f}  y={p['y']:+.3f}  th={p['th']:+.1f}°")
    print(f"tel:   v={tel['v']:+.3f}  w={tel['w']:+.2f}  "
          f"frames={_robot.odom_count}")


def zerar():
    global _fase_atual
    _check()
    _robot.set_pose(0.0, 0.0, 0.0)
    _fase_atual = "INICIAL"
    time.sleep(0.2)
    print("Pose reposta.")


def parar():
    _check()
    _robot.stop_motion()
    print("Parado.")


# =============================================================================
#  LOOP DE CONTROLE
# =============================================================================
def ir_para(xd, yd, th_d_deg=None, timeout=30.0, verbose=True):
    """
    Controlador de Posição (Referência Variável).

    Parâmetros:
        xd, yd     : alvo em metros
        th_d_deg   : (opcional) orientação final em graus.
                     Se None, converge só em posição (εp).
        timeout    : tempo máximo [s]
        verbose    : imprime cada iteração a ~2 Hz

    Retorna True se convergiu, False se atingiu timeout.
    """
    global _fase_atual
    _check()
    _fase_atual = "INICIAL"     # cada alvo começa do zero

    print(f"\n>>> IR PARA ({xd:.3f}, {yd:.3f})"
          + (f"  th_final={th_d_deg:.1f}°" if th_d_deg is not None else ""))

    t0 = time.time()
    it = 0
    ultimo_print = 0.0

    while True:
        # 1) pose actual
        p, tel = _robot.get_state()
        x  = p["x"]
        y  = p["y"]
        th = math.radians(p["th"])

        # 2) controle
        v, w, fase = controlador_posicao(x, y, th, xd, yd)

        # 3) aplica
        _robot.set_velocity(v, w)

        # 4) convergência
        dx = xd - x
        dy = yd - y
        delta_l = math.sqrt(dx * dx + dy * dy)
        convergiu = (delta_l < EPS_P)

        # Se pediu orientação final, exige também |Δθ| < εθ
        if convergiu and th_d_deg is not None:
            delta_th = normalize(math.radians(th_d_deg) - th)
            if abs(delta_th) >= EPS_TH:
                convergiu = False
                w_align = sat(K_th * delta_th, -W_MAX, W_MAX)
                _robot.set_velocity(0.0, w_align)
                fase = "ALINHAR"

        # 5) log
        now = time.time()
        if verbose and (now - ultimo_print) >= 0.2:
            ultimo_print = now
            print(f"  [{now - t0:5.2f}s] x={x:+.3f} y={y:+.3f} "
                  f"th={p['th']:+7.2f}°  Δl={delta_l:.3f}  "
                  f"v={v:+.2f} w={w:+.2f}  {fase}")

        # 6) sai?
        if convergiu:
            _robot.stop_motion()
            print(f"  ✓ Convergiu em {time.time() - t0:.2f}s ({it} iterações)")
            estado()
            return True

        if (now - t0) > timeout:
            _robot.stop_motion()
            print(f"  ✗ TIMEOUT após {timeout:.1f}s  Δl={delta_l:.3f}")
            estado()
            return False

        it += 1
        time.sleep(CTRL_DT)


# =============================================================================
#  TRAJETÓRIA POR VÁRIOS WAYPOINTS
# =============================================================================
def executar_trajetoria(pontos, timeout_por_ponto=20.0):
    """
    pontos = [(x1,y1), (x2,y2), ...]  — em metros
    Ou      [(x,y,th_deg), ...]       — com orientação final
    """
    _check()
    print(f"\n=== Trajetória com {len(pontos)} waypoints ===")
    for i, pt in enumerate(pontos, 1):
        print(f"\n--- Waypoint {i}/{len(pontos)} ---")
        if len(pt) == 2:
            ok = ir_para(pt[0], pt[1], timeout=timeout_por_ponto)
        else:
            ok = ir_para(pt[0], pt[1], th_d_deg=pt[2],
                         timeout=timeout_por_ponto)
        if not ok:
            print(f"Waypoint {i} falhou. Abortando.")
            return False
        time.sleep(0.5)
    print("\n=== Trajetória completa ===")
    return True


# =============================================================================
#  ARRANQUE NO IDLE
# =============================================================================
print("posicao_rv carregado.")
print("Comandos: iniciar, ir_para, executar_trajetoria, estado, zerar, parar, fechar")
print("Exemplo:  >>> iniciar()")
print("          >>> ir_para(0.5, 0.5)")
print(f"Parâmetros: Kl={K_l} Kθ={K_th}  "
      f"δ_girar={DELTA_GIRAR:.2f} rad ({math.degrees(DELTA_GIRAR):.1f}°)  "
      f"δ_regiar={DELTA_REGIAR:.2f} rad ({math.degrees(DELTA_REGIAR):.1f}°)")
print(f"            εp={EPS_P} m  εθ={math.degrees(EPS_TH):.1f}°")
