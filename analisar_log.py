"""
Analise dos logs do EKF (logs/*.csv) para o artigo.

  python analisar_log.py logs/exp2_reta_*.csv --resumo exp2.csv

Por ensaio gera <log>_analise.png (trajetoria + series no tempo) e imprime as metricas.
Com mais de um log gera tambem comparacao.png (trajetorias da camera, cor = modo de controle).
Referencia: a posicao do robo vista pela camera (de cima, nao acumula erro). Opcional:
--real x,y (metros, em ordem, um por log) se quiser comparar com uma medida de trena.
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

COR = {"ekf": "#257de0", "odo": "#f47230", "cam": "#00b894"}
COR_PLANO = "#666666"
COR_TEXTO2 = "#666666"
ROTULO_CONTROLE = {"ekf": "controle por EKF", "odometria": "controle por odometria"}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def carregar(caminho):
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if not linhas:
        raise ValueError(f"{caminho} vazio")
    d = {k: np.array([_f(r.get(k)) for r in linhas]) for k in linhas[0] if k != "controle"}
    d["controle"] = linhas[0].get("controle") or "ekf"
    meta_arq = os.path.splitext(caminho)[0] + ".json"
    d["meta"] = json.load(open(meta_arq, encoding="utf-8")) if os.path.exists(meta_arq) else None
    d["controlador"] = (d["meta"] or {}).get("controlador", "posicao")
    return d


def caminho_planejado(d):
    if d["meta"]:
        return np.array([w[:2] for w in d["meta"]["waypoints"]])
    pts = [(0.0, 0.0)]
    for x, y in zip(d["wp_x"], d["wp_y"]):
        if not np.isnan(x) and (x, y) != pts[-1]:
            pts.append((x, y))
    return np.array(pts)


def dist_polilinha(p, poli):
    """Distancia de cada ponto p (N,2) a polilinha (M,2)."""
    if len(poli) < 2:
        return np.hypot(*(p - poli[0]).T)
    a, b = poli[:-1], poli[1:]
    ab = b - a
    l2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((p[:, None, :] - a) * ab).sum(2) / l2, 0, 1)
    proj = a + t[..., None] * ab
    return np.hypot(*(p[:, None, :] - proj).transpose(2, 0, 1)).min(1)


def metricas(d, real=None):
    plano = caminho_planejado(d)
    ekf = np.column_stack([d["x_ekf"], d["y_ekf"]])
    odo = np.column_stack([d["x_odo"], d["y_odo"]])
    tem_cam = ~np.isnan(d["x_cam"])
    cam = np.column_stack([d["x_cam"], d["y_cam"]])[tem_cam]
    m = {"controlador": d["controlador"], "controle": d["controle"],
         "tempo_s": d["t"][-1] - d["t"][0]}

    lat_ekf = dist_polilinha(ekf, plano)
    m["desvio_ekf_medio_cm"] = 100 * lat_ekf.mean()
    m["desvio_ekf_max_cm"] = 100 * lat_ekf.max()
    if len(cam):
        lat_cam = dist_polilinha(cam, plano)
        m["desvio_cam_medio_cm"] = 100 * lat_cam.mean()
        m["desvio_cam_rms_cm"] = 100 * math.sqrt((lat_cam ** 2).mean())
        m["desvio_cam_max_cm"] = 100 * lat_cam.max()
        m["erro_ekf_cam_medio_cm"] = 100 * np.hypot(*(ekf[tem_cam] - cam).T).mean()
        m["erro_odo_cam_medio_cm"] = 100 * np.hypot(*(odo[tem_cam] - cam).T).mean()
        m["erro_final_ekf_cam_cm"] = 100 * np.hypot(*(ekf[-1] - cam[-1]))
        m["erro_final_odo_cam_cm"] = 100 * np.hypot(*(odo[-1] - cam[-1]))
        m["chegada_cam_cm"] = 100 * np.hypot(*(cam[-1] - plano[-1]))
        # distancia pela camera / odometria bruta
        esc = (d["meta"] or {}).get("escala_odometria", 1.0)
        odo_c = odo[tem_cam]
        ok = ~np.isnan(odo_c).any(axis=1)
        if ok.sum() > 2:
            d_cam = np.hypot(*(cam[ok] - cam[ok][0]).T)
            d_odo = np.hypot(*(odo_c[ok] - odo_c[ok][0]).T) / esc
            sel = d_odo > 0.2
            if sel.any():
                m["escala_odom_sugerida"] = float(np.median(d_cam[sel] / d_odo[sel]))
        usados = d["marcos_usados"][tem_cam]
        m["obs_rejeitadas_pct"] = 100 * np.mean(usados == 0)
    if real is not None:
        m["erro_final_ekf_real_cm"] = 100 * np.hypot(*(ekf[-1] - real))
        m["erro_final_odo_real_cm"] = 100 * np.hypot(*(odo[-1] - real))
        m["chegada_real_cm"] = 100 * np.hypot(*(real - plano[-1]))
        if len(cam):
            m["erro_final_cam_real_cm"] = 100 * np.hypot(*(cam[-1] - real))
    wps = d["meta"]["waypoints"] if d["meta"] else []
    if wps and len(wps[-1]) >= 3:
        th_d = wps[-1][2]
        dif = lambda a: (a - th_d + 180.0) % 360.0 - 180.0
        m["erro_th_final_ekf_graus"] = abs(dif(d["th_ekf_deg"][-1]))
        m["erro_th_final_odo_graus"] = abs(dif(d["th_odo_deg"][-1]))
    m["sd_final_x_cm"] = 100 * d["sx"][-1]
    m["sd_final_y_cm"] = 100 * d["sy"][-1]
    m["sd_final_th_graus"] = d["sth_deg"][-1]
    m["w_rms_rad_s"] = math.sqrt(np.nanmean(d["w"] ** 2)) if "w" in d else np.nan
    m["sequestros"] = int(np.nansum(d["sequestro"])) if "sequestro" in d else 0
    return m


def _estilo(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.tick_params(colors=COR_TEXTO2, labelsize=8)


def _elipses(ax, d, passo_s=1.0):
    t_ult = -np.inf
    for i in range(len(d["t"])):
        if d["t"][i] - t_ult < passo_s:
            continue
        t_ult = d["t"][i]
        pxy = d["pxy"][i] if "pxy" in d else 0.0
        C = np.array([[d["sx"][i] ** 2, pxy], [pxy, d["sy"][i] ** 2]])
        val, vec = np.linalg.eigh(C)
        val = np.maximum(val, 0)
        ang = math.degrees(math.atan2(vec[1, 1], vec[0, 1]))
        ax.add_patch(Ellipse((d["x_ekf"][i], d["y_ekf"][i]), 4 * math.sqrt(val[1]),
                             4 * math.sqrt(val[0]), angle=ang, fill=False,
                             edgecolor=COR["ekf"], alpha=0.4, linewidth=0.8))


def plotar_trajetoria(ax, d, real=None, elipses=True):
    plano = caminho_planejado(d)
    ax.plot(plano[:, 0], plano[:, 1], "o--", color=COR_PLANO, linewidth=1.2, markersize=5,
            label="planejado (waypoints)")
    tem_cam = ~np.isnan(d["x_cam"])
    ax.plot(d["x_cam"][tem_cam], d["y_cam"][tem_cam], ".", color=COR["cam"], markersize=3,
            label="câmera")
    ax.plot(d["x_odo"], d["y_odo"], "--", color=COR["odo"], linewidth=2, label="odometria")
    ax.plot(d["x_ekf"], d["y_ekf"], "-", color=COR["ekf"], linewidth=2, label="EKF")
    if elipses:
        _elipses(ax, d)
    if "sequestro" in d:
        k = np.nonzero(d["sequestro"] == 1)[0]
        if len(k):
            ax.plot(d["x_ekf"][k], d["y_ekf"][k], "x", color="black", markersize=9,
                    label="reinicialização (sequestro)")
    if real is not None:
        ax.plot(*real, "P", color="black", markersize=10, label="final medido (trena)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m) — frente inicial do robô")
    ax.set_ylabel("y (m) — esquerda")
    _estilo(ax)


def figura_ensaio(d, nome, real=None, saida=None):
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1, 1])
    ax_t = fig.add_subplot(gs[:, 0])
    plotar_trajetoria(ax_t, d, real)
    ax_t.set_title("Trajetória (elipses = 2σ do EKF a cada 1 s)", fontsize=10, loc="left")
    ax_t.legend(fontsize=8, loc="best")

    t = d["t"] - d["t"][0]
    tem_cam = ~np.isnan(d["x_cam"])
    ax1 = fig.add_subplot(gs[0, 1])
    if tem_cam.any():
        e_ekf = 100 * np.hypot(d["x_ekf"] - d["x_cam"], d["y_ekf"] - d["y_cam"])[tem_cam]
        e_odo = 100 * np.hypot(d["x_odo"] - d["x_cam"], d["y_odo"] - d["y_cam"])[tem_cam]
        ax1.plot(t[tem_cam], e_odo, color=COR["odo"], linewidth=1.5, label="odometria")
        ax1.plot(t[tem_cam], e_ekf, color=COR["ekf"], linewidth=1.5, label="EKF")
        ax1.legend(fontsize=8)
    ax1.set_title("Distância à posição da câmera (cm)", fontsize=10, loc="left")

    ax2 = fig.add_subplot(gs[0, 2], sharex=ax1)
    plano = caminho_planejado(d)
    ax2.plot(t, 100 * dist_polilinha(np.column_stack([d["x_ekf"], d["y_ekf"]]), plano),
             color=COR["ekf"], linewidth=1.5, label="EKF")
    if tem_cam.any():
        cam = np.column_stack([d["x_cam"], d["y_cam"]])[tem_cam]
        ax2.plot(t[tem_cam], 100 * dist_polilinha(cam, plano), ".", color=COR["cam"],
                 markersize=3, label="câmera")
    ax2.legend(fontsize=8)
    ax2.set_title("Desvio lateral ao caminho planejado (cm)", fontsize=10, loc="left")

    ax3 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax3.plot(t, 100 * d["sx"], color=COR["ekf"], linewidth=1.5, label="σx")
    ax3.plot(t, 100 * d["sy"], "--", color=COR["ekf"], linewidth=1.5, label="σy")
    ax3.legend(fontsize=8)
    ax3.set_title("Incerteza de posição do EKF (cm)", fontsize=10, loc="left")
    ax3.set_xlabel("tempo (s)")

    ax4 = fig.add_subplot(gs[1, 2], sharex=ax1)
    ax4.plot(t, d["sth_deg"], color=COR["ekf"], linewidth=1.5)
    ax4.set_title("Incerteza de orientação σθ (graus)", fontsize=10, loc="left")
    ax4.set_xlabel("tempo (s)")
    for ax in (ax1, ax2, ax3, ax4):
        _estilo(ax)
        ax.set_ylim(bottom=0)

    fig.suptitle(f"{nome} — controlador de {d['controlador']}, "
                 f"{ROTULO_CONTROLE.get(d['controle'], d['controle'])}",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    if saida:
        fig.savefig(saida, dpi=200)
    return fig


def figura_comparacao(dados, saida):
    """Trajetorias da camera de todos os ensaios; cor = modo de controle."""
    fig, ax = plt.subplots(figsize=(9, 6))
    plano = caminho_planejado(dados[0][1])
    ax.plot(plano[:, 0], plano[:, 1], "o--", color=COR_PLANO, linewidth=1.2, markersize=5,
            label="planejado")
    cores = {"ekf": COR["ekf"], "odometria": COR["odo"]}
    vistos = set()
    for nome, d, real in dados:
        c = d["controle"]
        tem_cam = ~np.isnan(d["x_cam"])
        rot = ROTULO_CONTROLE.get(c, c) if c not in vistos else None
        vistos.add(c)
        ax.plot(d["x_cam"][tem_cam], d["y_cam"][tem_cam], "-", color=cores.get(c, "black"),
                linewidth=1.5, alpha=0.8, label=rot)
        if real is not None:
            ax.plot(*real, "P", color=cores.get(c, "black"), markersize=9,
                    markeredgecolor="white", markeredgewidth=1)
    if any(real is not None for _, _, real in dados):
        ax.plot([], [], "P", color="black", label="final medido (trena)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m) — frente inicial do robô")
    ax.set_ylabel("y (m) — esquerda")
    ax.set_title("Trajetória observada pela câmera em cada ensaio", fontsize=11, loc="left")
    ax.legend(fontsize=8)
    _estilo(ax)
    fig.tight_layout()
    fig.savefig(saida, dpi=200)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="CSVs do EKF (aceita curinga, ex.: logs/exp2_*.csv)")
    ap.add_argument("--real", nargs="*", default=[],
                    help="(opcional) posicao final 'x,y' em metros por log, em ordem")
    ap.add_argument("--resumo", help="salva as metricas de todos os logs neste CSV")
    ap.add_argument("--mostrar", action="store_true", help="abre as figuras na tela")
    args = ap.parse_args()

    arquivos = []
    for padrao in args.logs:
        arquivos += sorted(glob.glob(padrao)) or [padrao]
    if args.real and len(args.real) != len(arquivos):
        ap.error(f"--real tem {len(args.real)} valores para {len(arquivos)} logs")
    reais = [np.array([float(v) for v in r.split(",")[:2]]) for r in args.real] or [None] * len(arquivos)

    dados, linhas = [], []
    for arq, real in zip(arquivos, reais):
        d = carregar(arq)
        nome = os.path.splitext(os.path.basename(arq))[0]
        m = metricas(d, real)
        figura_ensaio(d, nome, real, saida=os.path.splitext(arq)[0] + "_analise.png")
        dados.append((nome, d, real))
        linhas.append({"ensaio": nome, **m})
        print(f"\n== {nome}")
        for k, v in m.items():
            print(f"  {k:30s} {v:.2f}" if isinstance(v, float) else f"  {k:30s} {v}")

    if len(dados) > 1:
        saida = os.path.join(os.path.dirname(arquivos[0]) or ".", "comparacao.png")
        figura_comparacao(dados, saida)
        print(f"\nComparacao: {saida}")
        chaves = list(dict.fromkeys(k for l in linhas for k in l if isinstance(l[k], float)))
        grupo_de = lambda l: f"{l['controlador']}/{l['controle']}"
        for modo in sorted({grupo_de(l) for l in linhas}):
            grupo = [l for l in linhas if grupo_de(l) == modo]
            print(f"\n== media ± desvio ({modo}, n={len(grupo)})")
            for k in chaves:
                v = np.array([l.get(k, np.nan) for l in grupo], dtype=float)
                if np.isnan(v).all():
                    continue
                print(f"  {k:30s} {np.nanmean(v):.2f} ± {np.nanstd(v):.2f}")

    if args.resumo:
        chaves = list(dict.fromkeys(k for l in linhas for k in l))
        with open(args.resumo, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=chaves)
            w.writeheader()
            for l in linhas:
                w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in l.items()})
        print(f"\nResumo: {args.resumo}")
    if args.mostrar:
        plt.show()


if __name__ == "__main__":
    main()
