# Planejamento de caminhos com Quadtree e localização por EKF

Projeto do Roteiro 3 de TEC220 (Sistemas Robóticos Autônomos, UEFS). Um robô diferencial é levado até um ponto escolhido na imagem de uma câmera fixa, desviando dos obstáculos sobre a mesa. O caminho é planejado por decomposição em células aproximadas (*quadtree*) com busca A\*, e, durante o percurso, a pose do robô é estimada por um filtro de Kalman estendido (EKF) que combina a odometria das rodas com as observações da câmera.

## Como funciona

1. **Visão computacional**: a partir de um quadro da câmera, detecta a mesa (Otsu), os obstáculos (Canny + aproximação poligonal) e o marcador vermelho do robô.
2. **Planejamento**: os obstáculos são dilatados pelo raio do robô (soma de Minkowski), a imagem é decomposta por uma *quadtree* e o A\* busca o caminho no grafo de adjacência das células livres. O caminho é simplificado, eliminando os pontos intermediários desnecessários, e convertido para metros.
3. **Localização (EKF)**: a predição usa a odometria (modelo de movimento por velocidade) e a correção usa as distâncias do marcador do robô aos marcos (centroides dos obstáculos e cantos da mesa), conforme Thrun, Burgard e Fox, *Probabilistic Robotics*, Tabela 7.3.
4. **Controle**: o controlador de posição conduz o robô a cada *waypoint* e envia as velocidades por rádio; o robô aplica cinemática inversa e PID nas rodas.

## Instalação

```bash
pip install -r requirements.txt
```

## Configuração

A câmera e a porta serial de cada máquina ficam em `config_local.json` (não versionado), na raiz do projeto:

```json
{ "cam_index": 1, "rf_port": "COM5", "rf_baud": 115200 }
```

Também é possível usar as variáveis de ambiente `CAM_INDEX`, `RF_PORT` e `RF_BAUD`. Com `"rf_port": "auto"`, a primeira porta USB-serial encontrada é usada.

A escala da imagem (pixels por metro) fica em `calibracao.json`. Para refazê-la, com a câmera na posição dos ensaios:

```bash
python calibracao.py --tabuleiro   # tabuleiro com quadrados de 3 cm
python calibracao.py --clique      # dois pontos de distância conhecida
python calibracao.py               # duas tampinhas azuis a uma distância conhecida
```

## Como rodar

O robô deve começar **virado para a direita da tela**, pois o EKF inicia com θ = 0.

```bash
# Planejamento com quadtree: clique esquerdo marca o destino, clique direito corrige a partida, q cancela
python quadtree_planner.py

# Waypoints fixos de um CSV (x, y[, θ] em metros)
python quadtree_planner.py --waypoints waypoints/reta_1m.csv

# Controlador usando apenas a odometria (o EKF roda só para registro)
python quadtree_planner.py --controle odometria

# Liga a detecção de robô sequestrado (desligada por padrão)
python quadtree_planner.py --waypoints waypoints/sequestro.csv --sequestro

# Apenas planeja e mostra os waypoints, sem conectar ao robô
python quadtree_planner.py --sem-robo

# Usa uma imagem no lugar da câmera
python quadtree_planner.py imagens_teste/1.png --sem-robo
```

Outras opções: `--controlador postura` (controle de posição e orientação em cada *waypoint*) e `--nome exp2_reta` (nome do ensaio no arquivo de log).

## Parâmetros principais

| Módulo | Parâmetro | Valor | Arquivo |
| --- | --- | --- | --- |
| Robô | Raio da roda / distância entre rodas | 4,25 cm / 17,5 cm | `RF_posicao_rv.py` |
| Robô | Fator de escala da odometria | 1,08 | `quadtree_planner.py` |
| Visão | Escala da imagem | 500 px/m | `calibracao.json` |
| Visão | Raio de dilatação dos obstáculos (`RAIO_ROBO_PX`) | 60 px | `quadtree_planner.py` |
| Visão | Raio de exclusão em torno do robô (`RAIO_EXCLUSAO_ROBO_PX`) | 80 px | `quadtree_planner.py` |
| Planejamento | Profundidade máxima da quadtree (`MAX_DEPTH`) | 7 | `quadtree_planner.py` |
| Planejamento | Folga mínima dos atalhos (`FOLGA_ATALHO_PX`) | 10 px | `quadtree_planner.py` |
| Planejamento | Máximo de *waypoints* (`MAX_WAYPOINTS`) | 10 | `quadtree_planner.py` |
| EKF | Ruído de movimento α1–α4 | 4,0; 2,0; 4,0; 20,0 | `ekf.py` |
| EKF | Desvio-padrão da distância medida (`SIGMA_R`) | 2 cm (× √(N/2)) | `ekf.py` |
| EKF | Covariância inicial | 2 cm, 2 cm, 10° | `ekf.py` |
| EKF | Limiar de rejeição χ² (2 g.l., 99%) | 9,21 | `ekf.py` |
| Sequestro | Limiar / reinicialização | 15 cm em 10 medições / (5 cm, 45°) | `ekf.py` |
| Controle | Ganhos K_l / K_θ | 0,7 / 0,4 | `RF_posicao_rv.py` |
| Controle | Histerese girar / andar | 0,30 / 0,70 rad | `RF_posicao_rv.py` |
| Controle | v_max / ω_max / ω mínimo no giro | 0,1 m/s / 1,0 rad/s / 0,2 rad/s | `RF_posicao_rv.py`, `quadtree_planner.py` |
| Controle | Tolerância de chegada / frequência | 3 cm / 20 Hz | `RF_posicao_rv.py` |

## Estrutura

| Arquivo | Conteúdo |
| --- | --- |
| `quadtree_planner.py` | Programa principal: interface, análise da cena, planejamento e envio ao robô |
| `identificar_formas.py` | Detecção da mesa, dos obstáculos e do marcador; dilatação de Minkowski |
| `planejamento.py` | Quadtree, grafo de adjacência, A\*, grade regular e simplificação do caminho |
| `ekf.py` | EKF, thread da câmera, integração com o controlador, registro e sequestro |
| `RF_posicao_rv.py` / `RF_postura_rv.py` | Controladores de posição e de postura fornecidos na disciplina |
| `calibracao.py` | Calibração e conversão pixel ↔ metro |
| `analisar_log.py` | Métricas e gráficos a partir dos logs |
| `config_maquina.py` | Câmera e porta serial de cada máquina |
| `waypoints/` | Trajetórias por tabela: reta, quadrado, curva, sequestro e teste de 50 cm |
| `logs/` | Registros dos ensaios por trajetória e modo (CSV, JSON, vídeo e imagem final) |

## Logs e análise

Cada execução grava em `logs/` a pose do EKF e sua covariância, a pose da odometria e a posição observada pela câmera a cada ciclo de controle. Para calcular desvio da trajetória, erros do EKF e da odometria e tempo de execução:

```bash
python analisar_log.py "logs/Reta/*/*/*.csv" --resumo resumo.csv
```

## Referências

- S. Thrun, W. Burgard e D. Fox, *Probabilistic Robotics*, MIT Press, 2005.
- J. Kümpel, J. Sparbert, B. Tibken e E. P. Hofer, "Quadtree decomposition of configuration space for robot motion planning", *European Control Conference (ECC)*, 1999.
- H. Choset et al., *Principles of Robot Motion: Theory, Algorithms, and Implementation*, MIT Press, 2005.
