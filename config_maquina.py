"""Camera e porta por maquina: env (CAM_INDEX, RF_PORT, RF_BAUD) > config_local.json > PADRAO."""
import json
import os

PADRAO = {"cam_index": 1, "rf_port": "COM5", "rf_baud": 115200}
ENV = {"cam_index": "CAM_INDEX", "rf_port": "RF_PORT", "rf_baud": "RF_BAUD"}
ARQUIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_local.json")


def _carregar():
    cfg = dict(PADRAO)
    if os.path.exists(ARQUIVO):
        with open(ARQUIVO, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for chave, var in ENV.items():
        if os.environ.get(var):
            cfg[chave] = os.environ[var]
    cfg["cam_index"] = int(cfg["cam_index"])
    cfg["rf_baud"] = int(cfg["rf_baud"])
    return cfg


def portas_usb_serial():
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return [p.device for p in list_ports.comports()
            if p.vid is not None or "USB" in p.device or "ACM" in p.device]


def resolver_porta(porta):
    if str(porta).lower() != "auto":
        return porta
    portas = portas_usb_serial()
    if not portas:
        raise RuntimeError("rf_port=auto: nenhum adaptador USB-serial encontrado (radio plugado?)")
    if len(portas) > 1:
        print(f"[config] varias portas USB-serial {portas}; usando {portas[0]}")
    return portas[0]


CONFIG = _carregar()
CAM_INDEX = CONFIG["cam_index"]
RF_PORT = CONFIG["rf_port"]
RF_BAUD = CONFIG["rf_baud"]
