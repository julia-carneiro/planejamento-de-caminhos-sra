import os
import sys
import argparse
import math
import time
import threading
import cv2
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from identificar_formas import (abrir_camera, detectar_robo, detectar_obstaculos,
                                expandir_obstaculos_minkowski, detectar_mesa,
                                obstaculos_fora_da_mesa, escala_pela_mesa)
from calibracao import carregar_calibracao, pixel_para_real, real_para_pixel
from planejamento import (build_grid, plan_on_grid, subdivide, plan_on_quadtree,
                          limitar_waypoints, desviar_caminho,
                          converter_caminho_para_waypoints)
import RF_posicao_rv as rf
import RF_postura_rv as rf_postura
import ekf as ekf_mod
from config_maquina import RF_PORT, RF_BAUD, CAM_INDEX, resolver_porta, portas_usb_serial
from ekf import EKF, VisaoEKF, LocalizadorEKF, centroide

RESOLUCAO = 15
MAX_DEPTH = 7
PORTA_SERIAL = RF_PORT
BAUD_RATE = RF_BAUD
TIMEOUT_POR_PONTO_S = 60.0
W_MIN_GIRAR = 0.2                   # rad/s; abaixo disso o robo nao gira (zona morta)
CONTROLADORES = {"posicao": rf, "postura": rf_postura}


def _com_w_minimo(controlador):
    def controlador_ajustado(*args):
        v, w, fase = controlador(*args)
        if fase in ("GIRAR", "ALINHAR") and 0 < abs(w) < W_MIN_GIRAR:
            w = math.copysign(W_MIN_GIRAR, w)
        return v, w, fase
    return controlador_ajustado


rf.controlador_posicao = _com_w_minimo(rf.controlador_posicao)
rf_postura.controlador_postura = _com_w_minimo(rf_postura.controlador_postura)
TESTE_SEM_ROBO = False
MAX_WAYPOINTS = 10
RAIO_ROBO_PX = 60
RAIO_EXCLUSAO_ROBO_PX = 80 # contornos dentro desse raio do robô são ignorados como obstáculo
FOLGA_ATALHO_PX = 10        # atalhos entre waypoints passam a pelo menos isso (~2 cm) dos obstaculos expandidos
# ajuste com a escala_odom_sugerida do analisar_log.py
FATOR_ODOMETRIA = 1.0 / 1.08

# ---- Roteiro 3: EKF ----
USAR_EKF = True             # False = comportamento antigo (so odometria)
USAR_RUMO_CAMERA = False    # True se o robo tiver um marcador AZUL na frente (mede theta pela camera)
USAR_CANTOS_MESA = True     # cantos da mesa tambem viram marcos (camera fixa)
# Com EKF os waypoints ficam em metros reais (camera) e quem e corrigida e a odometria:
ESCALA_ODOMETRIA = 1.0 / FATOR_ODOMETRIA
PASTA_LOGS = "logs"

destino_pixel = None
inicio_pixel = None

def capturar_clique(event, x, y, flags, param):
    global destino_pixel, inicio_pixel
    if event == cv2.EVENT_LBUTTONDOWN:
        destino_pixel = (x, y)
    elif event == cv2.EVENT_RBUTTONDOWN:
        inicio_pixel = (x, y)

class MissaoAbortada(Exception):
    pass


class ClienteRobo(rf._RobotClient):
    def __init__(self, port, baud, localizador=None, controle="ekf"):
        super().__init__(port, baud)
        self.localizador = localizador
        self.controle = controle
        self.abortar = False
        self.odom_rejects = 0
        self._ultima_odom = None
        self._saltos = []

    def _handle_line(self, line):
        if not (line.startswith("<O,") and line.endswith(">")):
            return
        try:
            parts = line[3:-1].split(",")
            if len(parts) not in (5, 6):
                return
            x, y, th, v, w = (float(p) for p in parts[:5])
            t = float(parts[5]) / 1000.0 if len(parts) == 6 else time.monotonic()
        except ValueError:
            return
        if not self._odom_valida(x, y, v, w):
            return
        with self._lock:
            self.pose.update(x=x, y=y, th=th)
            self.telemetry.update(v=v, w=w)
            self.odom_count += 1
        if self.localizador is not None:
            self.localizador.receber_odom(x, y, th, v, w, t)

    def _odom_valida(self, x, y, v, w):
        if abs(v) > 1.0 or abs(w) > 6.0:
            self.odom_rejects += 1
            return False
        ref = self._ultima_odom
        if ref is not None and math.hypot(x - ref[0], y - ref[1]) > 0.05:
            # salto: so aceita se 3 amostras seguidas confirmarem a nova posicao (ex.: apos <Z>)
            self._saltos = [p for p in self._saltos if math.hypot(x - p[0], y - p[1]) < 0.02]
            self._saltos.append((x, y))
            if len(self._saltos) < 3:
                self.odom_rejects += 1
                return False
        self._saltos = []
        self._ultima_odom = (x, y)
        return True

    def set_pose(self, x, y, th_deg):
        self._ultima_odom = None
        super().set_pose(x, y, th_deg)

    def get_state(self):
        if self.abortar:
            raise MissaoAbortada()
        if self.localizador is None:
            return super().get_state()
        pose = self.localizador.obter_pose()
        with self._lock:
            if self.controle == "odometria":
                k = self.localizador.escala_odom
                pose = {"x": self.pose["x"] * k, "y": self.pose["y"] * k, "th": self.pose["th"]}
            return pose, dict(self.telemetry)


def executar_com_plot_vivo(alvos, robo, ctrl, ax=None, ctx_ekf=None, print_s=1.0):
    resultado = {"ok": False}
    loc = robo.localizador
    linha = None
    if ax is not None and loc is not None:
        linha, = ax.plot([], [], "m-", linewidth=2, label="trajetória EKF")
        ax.legend(loc="lower right")

    def missao():
        try:
            resultado["ok"] = ctrl.executar_trajetoria(alvos, timeout_por_ponto=TIMEOUT_POR_PONTO_S)
        except MissaoAbortada:
            print("[NAV] missão abortada.")
        finally:
            robo.stop_motion()

    th = threading.Thread(target=missao, name="nav", daemon=True)
    t0 = time.time()
    th.start()
    try:
        while th.is_alive():
            plt.pause(print_s)
            if loc is not None:
                print(f"  [{time.time() - t0:5.1f}s] {loc.resumo()}")
                if linha is not None and loc.hist:
                    px = real_para_pixel(list(loc.hist), ctx_ekf["px_por_m"],
                                         ctx_ekf["origem"])
                    linha.set_data(*zip(*px))
    except KeyboardInterrupt:
        print("\n[NAV] interrompido pelo usuário.")
    finally:
        robo.abortar = True         # ir_para sai no proximo ciclo; missao() envia <P>
        th.join(timeout=2.0)
    return resultado["ok"]


def enviar_para_robo(waypoints, porta, baud, ctx_ekf=None, ax=None, controle="ekf",
                     nome="planejado", frame=None, controlador="posicao"):
    def normalizar(wp):
        x, y, th = float(wp[0]), float(wp[1]), float(wp[2])
        return x, y, (th + 180.0) % 360.0 - 180.0

    pts = [normalizar(wp) for wp in waypoints]
    if len(pts) < 2:
        print("Caminho curto demais para enviar.")
        return

    inicio = pts[0]                          # o 1º ponto é a posição atual do robô (marcador vermelho)
    # EKF e odometria descrevem o CENTRO DO EIXO, que fica OFFSET_MARCADOR_M atras do marcador
    x0, y0 = ekf_mod.centro_de(inicio[0], inicio[1], 0.0)   # robo sempre comeca olhando para +x
    ctrl = CONTROLADORES[controlador]
    if controlador == "postura":
        alvos = [(x, y, th) for x, y, th in pts[1:]]
    else:
        alvos = [(x, y) for x, y, _ in pts[1:]]

    if TESTE_SEM_ROBO:
        print("\n[MODO TESTE] Pose inicial e waypoints do controlador de posição:")
        print(f"  <Z,{x0:.4f},{y0:.4f},0.00>")
        print(f"  controlador: {controlador.upper()}")
        for i, a in enumerate(alvos):
            print(f"  WP {i}: x={a[0]:.3f} y={a[1]:.3f}" + (f" th={a[2]:.1f}°" if len(a) == 3 else ""))
        return

    visao = loc = None
    if ctx_ekf is not None:
        visao = VisaoEKF(ctx_ekf["px_por_m"], ctx_ekf["origem"], ctx_ekf["marcos_px"], ctx_ekf["cantos_px"],
                         raio_exclusao_px=RAIO_EXCLUSAO_ROBO_PX, usar_rumo=USAR_RUMO_CAMERA,
                         contorno_mesa=ctx_ekf["contorno_mesa"])
        filtro = EKF(x0, y0, 0.0)
        log = os.path.join(PASTA_LOGS, f"{nome}_{controlador}_{controle}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        loc = LocalizadorEKF(filtro, visao, escala_odom=ESCALA_ODOMETRIA, arquivo_log=log,
                             controle=controle, waypoints=[inicio[:2]] + alvos,
                             meta_extra={"nome": nome, "controlador": controlador,
                                         "px_por_m": ctx_ekf["px_por_m"],
                                         "origem_px": [float(v) for v in ctx_ekf["origem"]],
                                         "sequestro_ligado": ekf_mod.DETECTAR_SEQUESTRO})
        visao.gravar(os.path.splitext(log)[0] + ".mp4", [inicio[:2]] + [a[:2] for a in alvos])

    try:
        porta = resolver_porta(porta)
        robo = ClienteRobo(porta, baud, localizador=None, controle=controle)  # EKF so entra apos o <Z>
    except Exception as e:
        print(f"Não consegui abrir {porta} @ {baud}: {e}")
        print(f"  portas USB-serial encontradas: {portas_usb_serial() or 'nenhuma'}")
        if loc is not None:
            loc.fechar()
        return

    ctrl._robot = robo
    ctrl._fase_atual = "INICIAL"
    robo.start()
    print(f"Ligado em {porta} a {baud} baud.")
    try:
        robo.set_pose(x0, y0, 0.0)
        t_z = time.time()
        while time.time() - t_z < 3.0:
            time.sleep(0.1)
            p, _ = robo.get_state()
            if math.hypot(p["x"] - x0, p["y"] - y0) < 0.01 and abs(p["th"]) < 1.0:
                break
        else:
            print("[AVISO] odometria nao confirmou o reset de pose (<Z>); seguindo mesmo assim.")
        time.sleep(0.2)
        if loc is not None:
            visao.iniciar()
            robo.localizador = loc

        print(f"[NAV] {len(alvos)} waypoint(s), controlador de {controlador.upper()} a {ctrl.CTRL_HZ:.0f} Hz, "
              f"pose do controlador: {controle.upper()}...")
        t_ini = time.time()
        concluido = executar_com_plot_vivo(alvos, robo, ctrl, ax=ax, ctx_ekf=ctx_ekf)
        print("Status da missao:", "missão concluída" if concluido else "timeout/interrompida")
        print(f"Tempo de percurso: {time.time() - t_ini:.1f} s")
        if robo.odom_rejects:
            print(f"Pacotes de odometria descartados (corrompidos): {robo.odom_rejects}")
        if loc is not None:
            print("Pose final:", loc.resumo())
    except Exception as e:
        print(f"Falha na missão: {e}")
    finally:
        robo.localizador = None
        if visao is not None:
            visao.parar()
        if loc is not None:
            loc.fechar()
        ctrl.fechar()                        # envia <P> e fecha a serial
    if loc is not None and not TESTE_SEM_ROBO:
        _manter_ou_apagar(log)


def _manter_ou_apagar(log):
    base = os.path.splitext(log)[0]
    arquivos = [base + ext for ext in (".csv", ".json", ".mp4", "_final.png")]
    try:
        r = input("Manter esta rodada nos logs? [S/n] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        r = ""
    if r == "n":
        for a in arquivos:
            if os.path.exists(a):
                os.remove(a)
        print("Rodada apagada.")
    else:
        print(f"Rodada salva: {base}.*\n  analise: python analisar_log.py {log}")

def _desenhar(frame, inicio, destino):
    tela = frame.copy()
    if inicio:
        cv2.circle(tela, inicio, 8, (0, 255, 0), -1)
    if destino:
        cv2.circle(tela, destino, 8, (0, 0, 255), -1)
    cv2.imshow("Camera / Imagem", tela)
    return cv2.waitKey(1) & 0xFF

def interface_captura(imagem=None, so_robo=False):
    global destino_pixel, inicio_pixel
    cv2.namedWindow("Camera / Imagem")
    cv2.setMouseCallback("Camera / Imagem", capturar_clique)
    if so_robo:
        print("Posicione o robo de frente para a DIREITA da tela e tecle ENTER/ESPACO "
              "(q cancela).")
    else:
        print("Posicione o robo de frente para a DIREITA da tela (o EKF comeca com theta = 0); "
              "botao direito = partida, esquerdo = destino.")

    def pronto(tecla):
        if not inicio_pixel:
            return False
        return tecla in (13, 10, 32) if so_robo else bool(destino_pixel)

    if imagem:
        f = cv2.imread(imagem)
        if f is None:
            return None, None
        inicio_pixel = detectar_robo(f) or inicio_pixel
        while True:
            tecla = _desenhar(f, inicio_pixel, destino_pixel)
            if pronto(tecla):
                cv2.destroyAllWindows()
                return f, inicio_pixel
            if tecla == ord('q'):
                cv2.destroyAllWindows()
                return None, None

    cap = abrir_camera()
    if not cap.isOpened():
        cv2.destroyAllWindows()
        print(f"Camera {CAM_INDEX} nao abriu. Confira cam_index em config_local.json "
              "(ou CAM_INDEX=n) e, no caso do Iriun, se o app esta transmitindo.")
        return None, None
    print(f"Camera {CAM_INDEX} aberta.")
    frame_capturado = None
    while True:
        ret, f = cap.read()
        if not ret or f is None:
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
            continue
        inicio_pixel = detectar_robo(f) or inicio_pixel
        tecla = _desenhar(f, inicio_pixel, destino_pixel)
        if pronto(tecla):
            frame_capturado = f
            break
        if tecla == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    return frame_capturado, inicio_pixel

def analisar_cena(frame, start, goal=None):
    contorno_mesa = detectar_mesa(frame)
    obstaculos_brutos = detectar_obstaculos(frame, inicio=start, destino=goal,
                                           raio_exclusao_robo=RAIO_EXCLUSAO_ROBO_PX)
    escala_mesa = None

    if contorno_mesa is not None:
        obstaculos_brutos = [p for p in obstaculos_brutos
                             if cv2.pointPolygonTest(contorno_mesa, tuple(map(float, p.mean(axis=0))), False) >= 0]

    obstaculos = expandir_obstaculos_minkowski(obstaculos_brutos, frame.shape, RAIO_ROBO_PX)

    if contorno_mesa is not None:
        obstaculos += obstaculos_fora_da_mesa(contorno_mesa, frame.shape, RAIO_ROBO_PX)
        _, ppm_larg = escala_pela_mesa(contorno_mesa)
        escala_mesa = ppm_larg
        for nome, pt in [("inicio", start), ("destino", goal)]:
            if pt is not None and cv2.pointPolygonTest(contorno_mesa, (float(pt[0]), float(pt[1])), True) < RAIO_ROBO_PX:
                print(f"Aviso: {nome} fora da mesa ou perto demais da borda.")
    else:
        print("Aviso: mesa nao detectada; planejando sem limite de bordas.")
    return contorno_mesa, obstaculos_brutos, obstaculos, escala_mesa


def montar_ctx_ekf(px_por_m, start, obstaculos_brutos, contorno_mesa):
    cantos = []
    if USAR_CANTOS_MESA and contorno_mesa is not None:
        cantos = [tuple(c) for c in cv2.boxPoints(cv2.minAreaRect(contorno_mesa))]
    ctx_ekf = {"px_por_m": px_por_m, "origem": start,
               # (u, v, assinatura = numero de vertices do poligono)
               "marcos_px": [(*centroide(p), len(p)) for p in obstaculos_brutos],
               "cantos_px": cantos, "contorno_mesa": contorno_mesa}
    print(f"[EKF] mapa: {len(ctx_ekf['marcos_px'])} poligonos + {len(cantos)} cantos de mesa")
    return ctx_ekf


def completar_theta(pts):
    """(x, y, th ou None): th que falta = direcao para o ponto seguinte (0 no ultimo)."""
    auto = converter_caminho_para_waypoints([p[:2] for p in pts])
    return [(float(p[0]), float(p[1]), float(p[2]) if p[2] is not None else a[2])
            for p, a in zip(pts, auto)]


def ler_waypoints_csv(caminho, auto_th=True):
    pts = []
    with open(caminho, encoding="utf-8") as f:
        for n, linha in enumerate(f, 1):
            linha = linha.split("#", 1)[0].strip()
            if not linha:
                continue
            campos = [c.strip() for c in linha.replace(";", ",").split(",") if c.strip()]
            if len(campos) not in (2, 3):
                raise ValueError(f"{caminho}:{n}: esperado x,y ou x,y,th")
            pts.append(tuple(float(c) for c in campos))
    if not pts:
        raise ValueError(f"{caminho}: nenhum waypoint")
    brutos = [(0.0, 0.0, None)] + [(p[0], p[1], p[2] if len(p) == 3 else None) for p in pts]
    return completar_theta(brutos) if auto_th else brutos


def preparar_tabela(pontos_csv, frame, start, obstaculos, contorno_mesa, px_por_m):
    h, w = frame.shape[:2]
    plano_csv_px = real_para_pixel([p[:2] for p in pontos_csv], px_por_m, start)
    alerta = False
    for (u, v), wp in zip(plano_csv_px[1:], pontos_csv[1:]):
        if not (0 <= u < w and 0 <= v < h):
            print(f"Aviso: waypoint ({wp[0]:.2f}, {wp[1]:.2f}) m fora da imagem.")
            alerta = True
        elif contorno_mesa is not None and cv2.pointPolygonTest(contorno_mesa, (float(u), float(v)), True) < RAIO_ROBO_PX:
            print(f"Aviso: waypoint ({wp[0]:.2f}, {wp[1]:.2f}) m fora da mesa ou perto da borda.")
            alerta = True

    # um waypoint dentro da zona so e movido ate 2 raios; mais que isso mudaria o ensaio
    caminho_px, tipos, problemas = desviar_caminho(plano_csv_px, obstaculos, (0, 0, w, h),
                                                   MAX_DEPTH, folga=FOLGA_ATALHO_PX,
                                                   mover_max=2 * RAIO_ROBO_PX)
    raio_cm = 100 * RAIO_ROBO_PX / px_por_m

    # volta para metros; pontos do CSV que nao mudaram usam o valor exato do arquivo
    csv_iter = iter(pontos_csv)
    metros = pixel_para_real(caminho_px, px_por_m, origem=start)
    pts = []
    for tipo, (x, y) in zip(tipos, metros):
        if tipo == "desvio":
            pts.append((x, y, None))
            continue
        p = next(csv_iter)
        if tipo == "movido":
            print(f"Aviso: waypoint ({p[0]:.2f}, {p[1]:.2f}) m estava a menos de {raio_cm:.0f} cm "
                  f"de um obstaculo; movido para ({x:.2f}, {y:.2f}) m.")
            alerta = True
        pts.append(p if tipo == "dado" else (x, y, p[2]))
    for k in problemas:
        a, b = pontos_csv[k], pontos_csv[k + 1]
        print(f"Aviso: o trecho ({a[0]:.2f}, {a[1]:.2f}) -> ({b[0]:.2f}, {b[1]:.2f}) m passa a menos "
              f"de {raio_cm:.0f} cm de um obstaculo e nao deu para desviar (ponto dentro da "
              "zona de exclusao ou sem caminho livre); fica reto.")
        alerta = True
    if tipos.count("desvio"):
        print(f"Desvio: {tipos.count('desvio')} ponto(s) inserido(s) para o robo passar a pelo menos "
              f"{raio_cm:.0f} cm (RAIO_ROBO_PX = {RAIO_ROBO_PX} px) da borda dos obstaculos.")
    return completar_theta(pts), caminho_px, plano_csv_px, alerta


def main_planejamento(args):
    frame, start = interface_captura(args.imagem)
    if frame is None or start is None or destino_pixel is None:
        return
    goal = destino_pixel

    contorno_mesa, obstaculos_brutos, obstaculos, escala_mesa = analisar_cena(frame, start, goal)

    h, w = frame.shape[:2]
    bounds = (0, 0, w, h)

    grid = build_grid(bounds, obstaculos, resolution=RESOLUCAO)
    caminho_grade = plan_on_grid(grid, start, goal, resolution=RESOLUCAO, bounds=bounds)

    tree = subdivide(bounds, obstaculos, MAX_DEPTH)
    caminho_qt, folhas_livres = plan_on_quadtree(tree, obstaculos, start, goal)

    waypoints, caminho, ctx_ekf = None, None, None
    if caminho_qt:
        px_por_m = carregar_calibracao(frame, escala_mesa)
        if px_por_m is not None:
            caminho = limitar_waypoints(caminho_qt, obstaculos, max_pts=MAX_WAYPOINTS + 1,
                                        folga=FOLGA_ATALHO_PX)
            caminho_metros = pixel_para_real(caminho, px_por_m, origem=start)
            if USAR_EKF:
                ctx_ekf = montar_ctx_ekf(px_por_m, start, obstaculos_brutos, contorno_mesa)
            else:
                caminho_metros = [(x * FATOR_ODOMETRIA, y * FATOR_ODOMETRIA) for x, y in caminho_metros]
            waypoints = converter_caminho_para_waypoints(caminho_metros)
        else:
            print("Waypoints nao enviados.")
    else:
        print("Nenhum caminho encontrado pela quadtree.")

    # plot aparece primeiro (sem bloquear), fica aberto durante a missão
    ax_qt = _plotar(frame, obstaculos, obstaculos_brutos, caminho_grade, caminho_qt, folhas_livres,
                    start, goal, caminho_enviado=caminho,
                    marcos=[m[:2] for m in ctx_ekf["marcos_px"] + ctx_ekf["cantos_px"]] if ctx_ekf else None)

    if waypoints:
        enviar_para_robo(waypoints, PORTA_SERIAL, BAUD_RATE, ctx_ekf=ctx_ekf, ax=ax_qt,
                         controle=args.controle, nome=args.nome or "planejado", frame=frame,
                         controlador=args.controlador)
    plt.show()  # ao fim da missão, mantém o plot até você fechar


def main_waypoints(args):
    try:
        pontos_csv = ler_waypoints_csv(args.waypoints, auto_th=False)
    except (OSError, ValueError) as e:
        print(f"Erro lendo waypoints: {e}")
        return
    frame, start = interface_captura(args.imagem, so_robo=True)
    if frame is None or start is None:
        return

    contorno_mesa, obstaculos_brutos, obstaculos, escala_mesa = analisar_cena(frame, start)
    px_por_m = carregar_calibracao(frame, escala_mesa)
    if px_por_m is None:
        return
    ctx_ekf = montar_ctx_ekf(px_por_m, start, obstaculos_brutos, contorno_mesa)

    waypoints, caminho_px, plano_csv_px, fora = preparar_tabela(
        pontos_csv, frame, start, obstaculos, contorno_mesa, px_por_m)
    print("\nWaypoints enviados (m, referencial da partida):")
    for i, (x, y, th) in enumerate(waypoints):
        print(f"  {i}: x={x:+.3f} y={y:+.3f} th={th:+6.1f}°")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    for i, poly in enumerate(obstaculos):
        ax.fill(poly[:, 0], poly[:, 1], color="red", alpha=0.25,
                label="zona de exclusão (raio do robô)" if i == 0 else None)
    for poly in obstaculos_brutos:
        ax.fill(poly[:, 0], poly[:, 1], color="darkred", alpha=0.5)
    if contorno_mesa is not None:
        cm = contorno_mesa.reshape(-1, 2)
        ax.plot(*zip(*cm, cm[0]), "y-", linewidth=1, label="mesa")
    if [tuple(map(float, p)) for p in plano_csv_px] != list(caminho_px):
        ax.plot(*zip(*plano_csv_px), ":", color="gray", linewidth=1.2, label="waypoints do CSV")
    ax.plot(*zip(*caminho_px), "c--o", linewidth=1.5, markersize=5, label="waypoints enviados")
    marcos = [m[:2] for m in ctx_ekf["marcos_px"]] + list(ctx_ekf["cantos_px"])
    if marcos:
        ax.plot(*zip(*marcos), "k*", markersize=12, label="marcos EKF")
    nome = args.nome or os.path.splitext(os.path.basename(args.waypoints))[0]
    ax.set_title(f"{nome}  |  {args.controlador}  |  pose: {args.controle}"
                 + ("  |  sequestro LIGADO" if ekf_mod.DETECTAR_SEQUESTRO else ""))
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)

    if not TESTE_SEM_ROBO:
        msg = "ATENCAO: ha waypoints fora da mesa ou trechos sem desvio (ver avisos). " if fora else ""
        if input(f"{msg}Enviar ao robo? [s/N] ").strip().lower() != "s":
            print("Cancelado.")
            return
    enviar_para_robo(waypoints, PORTA_SERIAL, BAUD_RATE, ctx_ekf=ctx_ekf, ax=ax,
                     controle=args.controle, nome=nome, frame=frame,
                     controlador=args.controlador)
    plt.show()


def main():
    global TESTE_SEM_ROBO
    ap = argparse.ArgumentParser(
        description="Planejamento + EKF + controle de pose (Roteiro 3). Dois modos: "
                    "CAMERA (padrao: clica o destino e a quadtree planeja; Exp. 4) e "
                    "TABELA (--waypoints arquivo.csv: waypoints fixos; Exp. 1, 2 e 3).")
    ap.add_argument("imagem", nargs="?", help="imagem estatica no lugar da camera")
    ap.add_argument("--waypoints", help="modo TABELA: CSV de waypoints (x,y[,th]) em metros")
    ap.add_argument("--controle", choices=["ekf", "odometria"], default="ekf",
                    help="pose usada pelo controlador; 'odometria' = baseline (EKF so registrado)")
    ap.add_argument("--controlador", choices=["posicao", "postura"], default="posicao",
                    help="posicao = so (x, y) | postura = (x, y, theta) em cada waypoint")
    ap.add_argument("--nome", help="nome do ensaio no arquivo de log (ex.: exp2_reta_r1)")
    ap.add_argument("--sequestro", action="store_true",
                    help="liga a deteccao de robo sequestrado (Exp. 1)")
    ap.add_argument("--sem-robo", action="store_true", help="nao conecta: so mostra os waypoints")
    args = ap.parse_args()
    if args.sem_robo:
        TESTE_SEM_ROBO = True
    if args.sequestro:
        ekf_mod.DETECTAR_SEQUESTRO = True
    modo = f"TABELA ({args.waypoints})" if args.waypoints else "CAMERA (planejamento quadtree)"
    print(f"Modo {modo} | controlador de {args.controlador.upper()} | pose por {args.controle.upper()}"
          f"{' | SEQUESTRO' if args.sequestro else ''}{' | SEM ROBO' if TESTE_SEM_ROBO else ''}")
    if args.waypoints:
        main_waypoints(args)
    else:
        main_planejamento(args)


def _plotar(frame, obstaculos, obstaculos_brutos, caminho_grade, caminho_qt, folhas_livres, start, goal,
            caminho_enviado=None, marcos=None):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    for ax, titulo, caminho in [(ax1, f"Grade regular ({RESOLUCAO}px)", caminho_grade),
                                (ax2, f"Quadtree ({len(folhas_livres)} folhas livres)", caminho_qt)]:
        ax.imshow(rgb)
        for poly in obstaculos:
            ax.fill(poly[:, 0], poly[:, 1], color="red", alpha=0.3)
        for poly in obstaculos_brutos:
            ax.fill(poly[:, 0], poly[:, 1], color="darkred", alpha=0.7)
        if caminho:
            ax.plot(*zip(*caminho), "g-", linewidth=2)
        ax.plot(*start, "bo", markersize=8)
        ax.plot(*goal, "yo", markersize=8)
        ax.set_title(titulo)
    for f in folhas_livres:
        ax2.add_patch(plt.Rectangle((f[0], f[1]), f[2] - f[0], f[3] - f[1],
                                    fill=False, edgecolor="gray", linewidth=0.3))
    if caminho_enviado:
        ax2.plot(*zip(*caminho_enviado), "c--o", linewidth=1.5, markersize=4, label="enviado ao robô")
        ax2.legend(loc="lower right")
    if marcos:
        ax2.plot(*zip(*marcos), "k*", markersize=12, label="marcos EKF")
        ax2.legend(loc="lower right")
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)  # desenha a janela antes de enviar ao robô
    return ax2


if __name__ == "__main__":
    main()
