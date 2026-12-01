import os
import sys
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
from calibracao import calibrar_camera, pixel_para_real, real_para_pixel
from planejamento import (build_grid, plan_on_grid, subdivide, plan_on_quadtree,
                          limitar_waypoints,
                          converter_caminho_para_waypoints)
import RF_High_Level_Position_Control_TEC220 as rf
from ekf import EKF, VisaoEKF, RobotRunnerEKF, centroide

RESOLUCAO = 15
MAX_DEPTH = 7
PORTA_SERIAL = rf.DEFAULT_PORT      # porta do adaptador RF (env RF_PORT, padrão COM14)
BAUD_RATE = rf.DEFAULT_BAUD         # env RF_BAUD, padrão 57600
TIMEOUT_MISSAO_S = 120.0
TESTE_SEM_ROBO = True
MAX_WAYPOINTS = 10
RAIO_ROBO_PX = 30
RAIO_EXCLUSAO_ROBO_PX = 60 # contornos dentro desse raio do robô são ignorados como obstáculo
THETA_INICIAL = 0.0
# Para onde a FRENTE do robô aponta na imagem ao iniciar, (u, v): (-1,0)=esquerda, (0,-1)=cima, (1,0)=direita
FRENTE_ROBO_TELA = (-1.0, 0.0)
FATOR_ODOMETRIA = 0.60 / 0.80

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

def _formatar_odom(o):
    return (f"x={o.x:+.3f}  y={o.y:+.3f}  th={o.th_deg:+7.2f}°  "
            f"v={o.v:+.3f} m/s  w={math.degrees(o.w):+6.2f} °/s")


def executar_com_plot_vivo(runner, timeout_s=TIMEOUT_MISSAO_S, print_s=0.5, ax=None, ctx_ekf=None):
    resultado = {"ok": False}
    linha = None
    if ax is not None and ctx_ekf is not None:
        linha, = ax.plot([], [], "m-", linewidth=2, label="trajetória EKF")
        ax.legend(loc="lower right")
    th = threading.Thread(target=lambda: resultado.update(ok=runner.run_loop(timeout_s=timeout_s)),
                          name="hlc", daemon=True)
    t0 = time.time()
    th.start()
    try:
        while th.is_alive():
            plt.pause(print_s)
            if isinstance(runner, RobotRunnerEKF):
                print(f"  [{time.time() - t0:5.1f}s] {runner.resumo()}")
                if linha is not None and runner.hist:
                    px = real_para_pixel(list(runner.hist), ctx_ekf["px_por_m"],
                                         ctx_ekf["origem"], FRENTE_ROBO_TELA)
                    linha.set_data(*zip(*px))
            elif runner.last_odom is not None:
                print(f"  [{time.time() - t0:5.1f}s] {_formatar_odom(runner.last_odom)}")
    except KeyboardInterrupt:
        print("\n[HLC] interrompido pelo usuário.")
        runner.running = False
    finally:
        runner.running = False      # run_loop envia <V,0,0> ao sair
        th.join(timeout=2.0)
    return resultado["ok"], runner.last_odom


def enviar_para_robo(waypoints, porta, baud, theta_inicial=0.0, ctx_ekf=None, ax=None):
    """
    Protocolo novo (firmware de baixo nível, controle de posição no PC):
      <Z,x,y,th>     redefine a pose (origem = posição atual do robô)
      <V,v,w>        referência de velocidade enviada a 100 Hz pelo RobotRunner
      <P>            parada ao final / em erro
    O robô transmite <O,x,y,th,v,w,t_ms> (~100 Hz), usado na malha fechada.
    """
    def normalizar(wp):
        x, y, th = float(wp[0]), float(wp[1]), float(wp[2])
        return x, y, (th + 180.0) % 360.0 - 180.0

    pts = [normalizar(wp) for wp in waypoints]
    if len(pts) < 2:
        print("Caminho curto demais para enviar.")
        return

    inicio, alvos = pts[0], pts[1:]   # o 1º ponto é a posição atual do robô

    if TESTE_SEM_ROBO:
        print("\n[MODO TESTE] Pose inicial e waypoints do controlador em alto nível:")
        print(f"  <Z,{inicio[0]:.4f},{inicio[1]:.4f},{theta_inicial:.2f}>")
        for i, (x, y, th) in enumerate(alvos):
            print(f"  WP {i}: x={x:.3f} y={y:.3f} th={th:.1f}°")
        print("  ... <V,v,w> a 100 Hz até o último waypoint, depois <V,0,0> e <P>")
        return

    try:
        ser, rx_q, running, t_rx = rf.connect(porta, baud)
    except Exception as e:
        print(f"Não consegui abrir {porta} @ {baud}: {e}")
        return

    try:
        if not rf.handshake(ser, rx_q):
            print("[AVISO] Handshake <E> sem resposta. Tentando mesmo assim...")

        resp = rf.set_pose(ser, rx_q, inicio[0], inicio[1], theta_inicial)
        print(f"<Z> -> {resp}")
        if resp is None or not resp.startswith("<OK"):
            print("Falha ao redefinir a pose.")
            return
        rf.drain_odom(rx_q)          # descarta odometria anterior ao reset

        visao = None
        if ctx_ekf is not None:
            visao = VisaoEKF(ctx_ekf["px_por_m"], ctx_ekf["origem"], FRENTE_ROBO_TELA,
                             ctx_ekf["marcos_px"], ctx_ekf["cantos_px"],
                             raio_exclusao_px=RAIO_EXCLUSAO_ROBO_PX, usar_rumo=USAR_RUMO_CAMERA)
            visao.iniciar()
            filtro = EKF(inicio[0], inicio[1], math.radians(theta_inicial))
            log = os.path.join(PASTA_LOGS, time.strftime("ekf_%Y%m%d_%H%M%S.csv"))
            runner = RobotRunnerEKF(ser, rx_q, filtro, visao,
                                    escala_odom=ESCALA_ODOMETRIA, arquivo_log=log)
        else:
            runner = rf.RobotRunner(ser, rx_q)
        runner.enqueue(alvos)
        print(f"[HLC] {len(alvos)} waypoint(s), controle a 100 Hz...")
        try:
            concluido, ultima = executar_com_plot_vivo(runner, ax=ax, ctx_ekf=ctx_ekf)
        finally:
            if visao is not None:
                visao.parar()

        print("Status da missao:", "missão concluída" if concluido else "timeout/interrompida")
        if ultima is not None:
            fonte = "EKF" if ctx_ekf is not None else "odometria"
            print(f"Posicao final ({fonte}): x={ultima.x:+.3f} m  y={ultima.y:+.3f} m  "
                  f"th={ultima.th_deg:+.1f} graus")
    except Exception as e:
        print(f"Falha na comunicacao serial: {e}")
    finally:
        try:
            rf.send_v(ser, 0.0, 0.0)
            print(f"<P> -> {rf.stop(ser, rx_q)}")
        finally:
            rf.close(ser, running, t_rx)

def _desenhar(frame, inicio, destino):
    tela = frame.copy()
    if inicio:
        cv2.circle(tela, inicio, 8, (0, 255, 0), -1)
    if destino:
        cv2.circle(tela, destino, 8, (0, 0, 255), -1)
    cv2.imshow("Camera / Imagem", tela)
    return cv2.waitKey(1) & 0xFF

def interface_captura():
    global destino_pixel, inicio_pixel
    cv2.namedWindow("Camera / Imagem")
    cv2.setMouseCallback("Camera / Imagem", capturar_clique)

    args_img = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args_img:
        f = cv2.imread(args_img[0])
        if f is None:
            return None, None
        inicio_pixel = detectar_robo(f) or inicio_pixel
        while True:
            tecla = _desenhar(f, inicio_pixel, destino_pixel)
            if inicio_pixel and destino_pixel:
                cv2.destroyAllWindows()
                return f, inicio_pixel
            if tecla == ord('q'):
                cv2.destroyAllWindows()
                return None, None

    cap = abrir_camera()
    if not cap.isOpened():
        return None, None
    frame_capturado = None
    while True:
        ret, f = cap.read()
        if not ret or f is None:
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
            continue
        inicio_pixel = detectar_robo(f) or inicio_pixel
        tecla = _desenhar(f, inicio_pixel, destino_pixel)
        if inicio_pixel and destino_pixel:
            frame_capturado = f
            break
        if tecla == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    return frame_capturado, inicio_pixel

def main():
    frame, start = interface_captura()
    if frame is None or start is None or destino_pixel is None:
        return
    goal = destino_pixel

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
        ppm_comp, ppm_larg = escala_pela_mesa(contorno_mesa)
        escala_mesa = ppm_larg
        print(f"Escala pela mesa: {ppm_comp / 100:.2f} px/cm (comprimento), "
              f"{ppm_larg / 100:.2f} px/cm (largura)")
        for nome, pt in [("inicio", start), ("destino", goal)]:
            if cv2.pointPolygonTest(contorno_mesa, (float(pt[0]), float(pt[1])), True) < RAIO_ROBO_PX:
                print(f"Aviso: {nome} fora da mesa ou perto demais da borda.")
    else:
        print("Aviso: mesa nao detectada; planejando sem limite de bordas.")

    h, w = frame.shape[:2]
    bounds = (0, 0, w, h)

    grid = build_grid(bounds, obstaculos, resolution=RESOLUCAO)
    caminho_grade = plan_on_grid(grid, start, goal, resolution=RESOLUCAO, bounds=bounds)

    tree = subdivide(bounds, obstaculos, MAX_DEPTH)
    caminho_qt, folhas_livres = plan_on_quadtree(tree, obstaculos, start, goal)

    waypoints, caminho, ctx_ekf = None, None, None
    if caminho_qt:
        px_por_m = calibrar_camera(frame, escala_mesa=escala_mesa, recalibrar="--recalibrar" in sys.argv)
        if px_por_m is not None:
            print(f"Escala usada: {px_por_m / 100:.2f} px/cm")
            caminho = limitar_waypoints(caminho_qt, max_pts=MAX_WAYPOINTS + 1)
            caminho_metros = pixel_para_real(caminho, px_por_m, origem=start, frente=FRENTE_ROBO_TELA)
            if USAR_EKF:
                # mapa de marcos: centroides dos poligonos detectados (+ cantos da mesa)
                cantos = []
                if USAR_CANTOS_MESA and contorno_mesa is not None:
                    cantos = [tuple(c) for c in cv2.boxPoints(cv2.minAreaRect(contorno_mesa))]
                ctx_ekf = {"px_por_m": px_por_m, "origem": start,
                           "marcos_px": [centroide(p) for p in obstaculos_brutos],
                           "cantos_px": cantos}
                print(f"[EKF] mapa: {len(ctx_ekf['marcos_px'])} poligonos + {len(cantos)} cantos de mesa")
            else:
                caminho_metros = [(x * FATOR_ODOMETRIA, y * FATOR_ODOMETRIA) for x, y in caminho_metros]
            waypoints = converter_caminho_para_waypoints(caminho_metros)
        else:
            print("Aviso: sem calibracao salva, sem tabuleiro e sem mesa; waypoints nao enviados.")
    else:
        print("Nenhum caminho encontrado pela quadtree.")

    # plot aparece primeiro (sem bloquear), fica aberto durante a missão
    ax_qt = _plotar(frame, obstaculos, obstaculos_brutos, caminho_grade, caminho_qt, folhas_livres,
                    start, goal, caminho_enviado=caminho,
                    marcos=(ctx_ekf["marcos_px"] + ctx_ekf["cantos_px"]) if ctx_ekf else None)

    if waypoints:
        enviar_para_robo(waypoints, PORTA_SERIAL, BAUD_RATE, theta_inicial=THETA_INICIAL,
                         ctx_ekf=ctx_ekf, ax=ax_qt)
    plt.show()  # ao fim da missão, mantém o plot até você fechar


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
