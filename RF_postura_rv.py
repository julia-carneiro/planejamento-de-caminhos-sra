"""
postura_rv.py — Controlador Cinemático de POSTURA por Referência Variável
               (Roteiro Secção 5, equações 43-58) com HISTERESE.

Diferença face ao controlador de POSIÇÃO:
    - O de posição só chega a (xd, yd) com qualquer orientação.
    - O de POSTURA chega a (xd, yd) E alinha com θd.

Uso no IDLE:
    >>> iniciar()
    >>> ir_para_postura(0.5, 0.5, 90.0)      # vai para (0.5,0.5) virado a 90°
    >>> ir_para_postura(1.0, 1.0, 0.0)       # vai para (1,1) virado a 0°
    >>> executar_trajetoria([(1,0,0), (1,1,90), (0,1,180), (0,0,0)])
    >>> fechar()

Protocolo (firmware main.c):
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
ROBOT_R = 0.0425
ROBOT_L = 0.175

# ---- Ganhos do roteiro (Sec. 5.5) ----
K_l  = 0.6          # ganho de deslocamento          (eq. 56)
K_th = 0.4          # ganho de orientação            (eq. 57)

# ---- Histerese (resolve oscilação GIRAR<->ANDAR) ----
DELTA_GIRAR  = 0.1     # rad ≈ 8.6°  — entra em ANDAR
DELTA_REGIAR = 0.17     # rad ≈ 25.8° — volta a GIRAR

# ---- Saturação (roteiro Sec. 4.6 aplicada também aqui) ----
V_MAX = 0.2
W_MAX = 1.0

# ---- Tolerâncias (roteiro Sec. 3) ----
EPS_P  = 0.03              # tol_pos [m]   (eq. 16)
EPS_TH = (math.pi)*3 / 90.0    # tol_ang [rad] (eq. 18) ≈ 2°

# ---- Limites do link serial ----
LINK_V_MAX = 0.5
LINK_W_MAX = 3.0

# ---- Frequência de controle ----
CTRL_HZ = 20.0
CTRL_DT = 1.0 / CTRL_HZ


# =============================================================================
#  CLIENTE SERIAL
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
        self.odom_rejects = 0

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
                # Filtro de outliers (evita x=7.0 como no log anterior)
                px, py = self.pose["x"], self.pose["y"]
                if math.hypot(x - px, y - py) > 0.5:
                    self.odom_rejects += 1
                    return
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
#  MATEMÁTICA
# =============================================================================
def normalize(angle_rad):
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def sat(x, a, b):
    return max(a, min(b, x))


# =============================================================================
#  CONTROLADOR 2 — POSTURA COM HISTERESE
# =============================================================================
_fase_atual = "INICIAL"


def controlador_postura(x, y, th_rad, xd, yd, thd_rad):
    """
    Entrada:  pose actual (x, y, th_rad) e alvo (xd, yd, thd_rad)
    Saída:    (v, omega, fase_str)

    Implementa eqs. 43–48:
        Δl = √((xd-x)² + (yd-y)²)
        φ  = atan2(yd-y, xd-x)      (ou θd se Δl < εp)
        θr = normalize(2φ - θd)     (referência móvel)
        Δθ = normalize(θr - θ)

    Máquina de fases (com histerese):
        GIRAR → v=0, w=Kθ·Δθ
        ANDAR → xr = x + Δl·cos(θr)
                yr = y + Δl·sin(θr)
                Δlr = √((xr-x)² + (yr-y)²)   ← na prática = Δl
                v = Kl·Δlr
                w = Kθ·Δθ
    """
    global _fase_atual

    # --- eq. 43: distância ---
    dx = xd - x
    dy = yd - y
    delta_l = math.sqrt(dx * dx + dy * dy)

    # --- eq. 44: ângulo para o alvo (ou θd se muito perto) ---
    if delta_l < EPS_P:
        phi = thd_rad
    else:
        phi = math.atan2(dy, dx)

    # --- eq. 45–46: referência móvel ---
    theta_r = normalize(2.0 * phi - thd_rad)

    # --- eq. 47–48: erro de orientação ---
    delta_th = normalize(theta_r - th_rad)

    # --- eq. 49: zona morta (posição E orientação) ---
    if delta_l < EPS_P:
        # Se já está no sítio, só falta alinhar θd
        delta_thd = normalize(thd_rad - th_rad)
        if abs(delta_thd) < EPS_TH:
            _fase_atual = "INICIAL"
            return 0.0, 0.0, "CONVERGIU"
        # Alinhamento final: gira no lugar até θd
        v = 0.0
        w = sat(K_th * delta_thd, -W_MAX, W_MAX)
        _fase_atual = "ALINHAR"
        return v, w, "ALINHAR"

    # --- transições de fase com histerese ---
    if _fase_atual in ("INICIAL", "ALINHAR"):
        _fase_atual = "GIRAR" if abs(delta_th) > DELTA_GIRAR else "ANDAR"
    elif _fase_atual == "GIRAR":
        if abs(delta_th) < DELTA_GIRAR:
            _fase_atual = "ANDAR"
    elif _fase_atual == "ANDAR":
        if abs(delta_th) > DELTA_REGIAR:
            _fase_atual = "GIRAR"

    # --- lei de controle ---
    if _fase_atual == "GIRAR":
        v = 0.0
        w = K_th * delta_th
        fase = "GIRAR"
    else:  # ANDAR
        # eq. 53: referência móvel → na prática v = Kl·Δl
        # (xr,yr) está sobre a linha do alvo, então Δlr = Δl
        delta_lr = delta_l
        v = K_l * delta_lr
        w = K_th * delta_th
        fase = "ANDAR"

    # --- saturação ---
    v = sat(v, -V_MAX, V_MAX)
    w = sat(w, -W_MAX, W_MAX)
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
          f"frames={_robot.odom_count}  rejeitados={_robot.odom_rejects}")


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
#  LOOP DE CONTROLE — POSTURA
# =============================================================================
def ir_para_postura(xd, yd, thd_deg, timeout=30.0, verbose=True):
    """
    Controlador de POSTURA por Referência Variável.

    Parâmetros:
        xd, yd    : alvo em metros
        thd_deg   : orientação final desejada em GRAUS (obrigatório)
        timeout   : tempo máximo [s]
        verbose   : imprime a 5 Hz

    Converge quando Δl < εp E |θd - θ| < εθ.
    Retorna True se convergiu, False se atingiu timeout.
    """
    global _fase_atual
    _check()
    _fase_atual = "INICIAL"
    thd_rad = math.radians(thd_deg)

    print(f"\n>>> IR PARA POSTURA ({xd:.3f}, {yd:.3f}, {thd_deg:.1f}°)")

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
        v, w, fase = controlador_postura(x, y, th, xd, yd, thd_rad)

        # 3) aplica
        _robot.set_velocity(v, w)

        # 4) convergência (posição E orientação)
        dx = xd - x
        dy = yd - y
        delta_l = math.sqrt(dx * dx + dy * dy)
        delta_thd = normalize(thd_rad - th)
        convergiu = (delta_l < EPS_P) and (abs(delta_thd) < EPS_TH)

        # 5) log
        now = time.time()
        if verbose and (now - ultimo_print) >= 0.2:
            ultimo_print = now
            print(f"  [{now - t0:5.2f}s] x={x:+.3f} y={y:+.3f} "
                  f"th={p['th']:+7.2f}°  Δl={delta_l:.3f}  "
                  f"Δθd={math.degrees(delta_thd):+6.1f}°  "
                  f"v={v:+.2f} w={w:+.2f}  {fase}")

        # 6) sai?
        if convergiu:
            _robot.stop_motion()
            print(f"  ✓ Convergiu em {time.time() - t0:.2f}s ({it} iterações)")
            estado()
            return True

        if (now - t0) > timeout:
            _robot.stop_motion()
            print(f"  ✗ TIMEOUT após {timeout:.1f}s  "
                  f"Δl={delta_l:.3f}  Δθd={math.degrees(delta_thd):+.1f}°")
            estado()
            return False

        it += 1
        time.sleep(CTRL_DT)


# =============================================================================
#  TRAJETÓRIA
# =============================================================================
def executar_trajetoria(pontos, timeout_por_ponto=20.0):
    """
    pontos = [(x1, y1, th1_deg), (x2, y2, th2_deg), ...]  — em metros e graus
    """
    _check()
    print(f"\n=== Trajetória com {len(pontos)} waypoints ===")
    for i, pt in enumerate(pontos, 1):
        print(f"\n--- Waypoint {i}/{len(pontos)} ---")
        ok = ir_para_postura(pt[0], pt[1], pt[2], timeout=timeout_por_ponto)
        if not ok:
            print(f"Waypoint {i} falhou. Abortando.")
            return False
        time.sleep(0.5)
    print("\n=== Trajetória completa ===")
    return True


# =============================================================================
#  ARRANQUE NO IDLE
# =============================================================================
print("postura_rv carregado.")
print("Comandos: iniciar, ir_para_postura, executar_trajetoria,")
print("          estado, zerar, parar, fechar")
print("Exemplo:  >>> iniciar()")
print("          >>> ir_para_postura(0.5, 0.5, 90.0)")
print(f"Parâmetros: Kl={K_l}  Kθ={K_th}  "
      f"δ_girar={math.degrees(DELTA_GIRAR):.1f}°  "
      f"δ_regiar={math.degrees(DELTA_REGIAR):.1f}°")
print(f"            εp={EPS_P} m  εθ={math.degrees(EPS_TH):.1f}°")
