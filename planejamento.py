import math
import heapq
import numpy as np
from matplotlib.path import Path
from matplotlib.transforms import Bbox

def _caminhos(obstacles):
    return [Path(np.vstack([poly, poly[:1]]), closed=True) for poly in obstacles]

def _bboxes(obstacles):
    if not obstacles:
        return np.empty((0, 4))
    return np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
                     for p in obstacles])

def point_in_polygon(pt, poly):
    return Path(poly).contains_point(pt)

def point_in_any_polygon(pt, obstacles):
    return any(point_in_polygon(pt, poly) for poly in obstacles)

def _arestas(obstacles):
    if not obstacles:
        return np.empty((0, 2)), np.empty((0, 2))
    return (np.vstack([np.asarray(p, float) for p in obstacles]),
            np.vstack([np.roll(np.asarray(p, float), -1, axis=0) for p in obstacles]))


def _dist_ponto_segmento(p, a, b):
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    return np.hypot(*np.moveaxis(a + t[..., None] * ab - p, -1, 0))


def _cruza(a, b, c, d):
    def orient(p, q, r):
        return ((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) -
                (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    return ((orient(a, b, c) * orient(a, b, d) <= 0) &
            (orient(c, d, a) * orient(c, d, b) <= 0))


def _segmento_livre(a, b, arestas, caminhos, folga=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, d = arestas
    if len(c) == 0:
        return True
    if _cruza(a, b, c, d).any():
        return False
    if folga > 0:
        dist = np.minimum.reduce([_dist_ponto_segmento(a, c, d), _dist_ponto_segmento(b, c, d),
                                  _dist_ponto_segmento(c, a, b), _dist_ponto_segmento(d, a, b)])
        if dist.min() < folga:
            return False
    meio = (a + b) / 2
    return not any(p.contains_point(meio) for p in caminhos)


def simplificar_caminho(caminho, obstacles, folga=0.0):
    if not caminho or len(caminho) <= 2:
        return caminho
    arestas, caminhos = _arestas(obstacles), _caminhos(obstacles)
    if len(arestas[0]):
        dist = [float(_dist_ponto_segmento(np.asarray(p, float), *arestas).min()) for p in caminho]
    else:
        dist = [math.inf] * len(caminho)
    saida, i, n = [caminho[0]], 0, len(caminho)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not _segmento_livre(caminho[i], caminho[j], arestas, caminhos,
                                                 min(folga, *dist[i:j + 1]) - 1e-9):
            j -= 1
        saida.append(caminho[j])
        i = j
    return saida


def limitar_waypoints(caminho, obstacles, max_pts=10, folga=0.0):
    simples = simplificar_caminho(caminho, obstacles, folga)
    if simples and len(simples) > max_pts:
        print(f"Aviso: o caminho precisa de {len(simples)} pontos (> {max_pts}) para desviar "
              "dos obstaculos; mantendo todos.")
    return simples


def _densificar(caminho, passo):
    saida = [tuple(caminho[0])]
    for a, b in zip(caminho[:-1], caminho[1:]):
        n = max(1, math.ceil(math.dist(a, b) / passo))
        saida += [(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(1, n + 1)]
    return saida


def _esticar(caminho, arestas, caminhos, folga, voltas=30, tol=3.0):
    pts = [np.asarray(p, float) for p in caminho]
    if len(pts) <= 2 or not len(arestas[0]):
        return caminho
    d = lambda p: float(_dist_ponto_segmento(p, *arestas).min())
    for _ in range(voltas):
        mudou = False
        for k in range(1, len(pts) - 1):
            u, v, w = pts[k - 1], pts[k], pts[k + 1]
            req = min(folga, d(u), d(w)) - 1e-9
            uw = w - u
            alvo = u + np.clip(np.dot(v - u, uw) / max(np.dot(uw, uw), 1e-12), 0, 1) * uw
            ok = lambda s: (_segmento_livre(tuple(u), tuple(v + s * (alvo - v)), arestas, caminhos, req)
                            and _segmento_livre(tuple(v + s * (alvo - v)), tuple(w), arestas, caminhos, req))
            lo, hi = 0.0, 1.0
            if ok(1.0):
                lo = 1.0
            else:
                for _ in range(12):
                    meio = (lo + hi) / 2
                    lo, hi = (meio, hi) if ok(meio) else (lo, meio)
            if np.linalg.norm(lo * (alvo - v)) > 0.5:
                pts[k] = v + lo * (alvo - v)
                mudou = True
        if not mudou:
            break
    dist = [d(p) for p in pts]
    saida, i, n = [pts[0]], 0, len(pts)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not _segmento_livre(tuple(pts[i]), tuple(pts[j]), arestas, caminhos,
                                                 max(0.0, min(folga, *dist[i:j + 1]) - tol)):
            j -= 1
        saida.append(pts[j])
        i = j
    return [tuple(map(float, p)) for p in saida]


def _ponto_livre_mais_proximo(p, livres, recuo=0.0):
    F = np.asarray(livres, float)
    m = np.minimum(recuo, (F[:, 2:] - F[:, :2]) / 2)
    q = np.clip(np.asarray(p, float), F[:, :2] + m, F[:, 2:] - m)
    return tuple(map(float, q[np.argmin(np.hypot(*(q - np.asarray(p, float)).T))]))


def desviar_caminho(pontos, obstacles, bounds, max_depth, folga=0.0, mover_max=None):
    pontos = [tuple(map(float, p)) for p in pontos]
    tipos = ["dado"] * len(pontos)
    if len(pontos) < 2 or not obstacles:
        return pontos, tipos, []
    arestas, caminhos, caixas = _arestas(obstacles), _caminhos(obstacles), _bboxes(obstacles)
    dentro = lambda p: any(c.contains_point(p) for c in caminhos)
    cache = {}

    def arvore():
        if not cache:
            cache["tree"] = subdivide(bounds, obstacles, max_depth)
            cache["livres"] = [f for f in collect_leaves(cache["tree"])
                               if not _cell_intersects(f, caminhos, caixas)]
        return cache["tree"], cache["livres"]

    for k in range(1, len(pontos)):
        if dentro(pontos[k]) and arvore()[1]:
            q = _ponto_livre_mais_proximo(pontos[k], arvore()[1], folga)
            if mover_max is None or math.dist(q, pontos[k]) <= mover_max:
                pontos[k] = q
                tipos[k] = "movido"

    saida, tipos_saida, problemas = [pontos[0]], [tipos[0]], []
    for k, (a, b) in enumerate(zip(pontos[:-1], pontos[1:])):
        if not _segmento_livre(a, b, arestas, caminhos):
            cam = (None if dentro(a) or dentro(b)
                   else plan_on_quadtree(arvore()[0], obstacles, a, b)[0])
            if cam:
                cam = simplificar_caminho(_densificar(cam, 5.0), obstacles, folga)
                for p in _esticar(_densificar(cam, 15.0), arestas, caminhos, folga)[1:-1]:
                    saida.append(tuple(map(float, p)))
                    tipos_saida.append("desvio")
            else:
                problemas.append(k)
        saida.append(b)
        tipos_saida.append(tipos[k + 1])
    return saida, tipos_saida, problemas

def converter_caminho_para_waypoints(caminho_metros, theta_final=0.0):
    waypoints = []
    for i, (cx, cy) in enumerate(caminho_metros):
        if i < len(caminho_metros) - 1:
            nx, ny = caminho_metros[i + 1]
            theta = math.degrees(math.atan2(ny - cy, nx - cx))
        else:
            theta = theta_final
        waypoints.append((float(cx), float(cy), float(theta)))
    return waypoints

def build_grid(bounds, obstacles, resolution=0.1):
    xmin, ymin, xmax, ymax = bounds
    nx = int((xmax - xmin) / resolution)
    ny = int((ymax - ymin) / resolution)
    grid = np.zeros((nx, ny), dtype=np.uint8)
    if nx == 0 or ny == 0 or not obstacles:
        return grid
    cx = xmin + (np.arange(nx) + 0.5) * resolution
    cy = ymin + (np.arange(ny) + 0.5) * resolution
    centros = np.stack(np.meshgrid(cx, cy, indexing="ij"), axis=-1).reshape(-1, 2)
    ocupado = np.zeros(len(centros), dtype=bool)
    for poly in obstacles:                      # vetorizado: 1 chamada por polígono
        ocupado |= Path(poly).contains_points(centros)
    grid[ocupado.reshape(nx, ny)] = 1
    return grid

_VIZ_8 = [(-1, -1, math.sqrt(2)), (-1, 0, 1.0), (-1, 1, math.sqrt(2)), (0, -1, 1.0),
          (0, 1, 1.0), (1, -1, math.sqrt(2)), (1, 0, 1.0), (1, 1, math.sqrt(2))]

def plan_on_grid(grid, start, goal, resolution=0.1, bounds=None):
    xmin, ymin = (bounds[0], bounds[1]) if bounds is not None else (0.0, 0.0)
    nx, ny = grid.shape

    def to_idx(p):
        i = min(max(int((p[0] - xmin) / resolution), 0), nx - 1)
        j = min(max(int((p[1] - ymin) / resolution), 0), ny - 1)
        return (i, j)

    s, g = to_idx(start), to_idx(goal)
    if grid[s] or grid[g]:
        return None

    livre = grid == 0
    custo = {s: 0.0}
    pai = {s: None}
    fila = [(0.0, s)]
    fechados = set()
    while fila:
        _, atual = heapq.heappop(fila)
        if atual in fechados:
            continue
        fechados.add(atual)
        if atual == g:
            break
        ai, aj = atual
        ca = custo[atual]
        for di, dj, passo in _VIZ_8:
            vi, vj = ai + di, aj + dj
            if not (0 <= vi < nx and 0 <= vj < ny) or not livre[vi, vj]:
                continue
            # diagonal so se as duas celulas ortogonais estiverem livres (nao corta quina)
            if di and dj and not (livre[vi, aj] and livre[ai, vj]):
                continue
            viz = (vi, vj)
            c = ca + passo
            if c < custo.get(viz, math.inf):
                custo[viz] = c
                pai[viz] = atual
                heapq.heappush(fila, (c + math.hypot(vi - g[0], vj - g[1]), viz))
    if g not in pai:
        return None
    caminho = []
    no = g
    while no is not None:
        caminho.append((xmin + (no[0] + 0.5) * resolution, ymin + (no[1] + 0.5) * resolution))
        no = pai[no]
    return caminho[::-1]


def _cell_intersects(cell, paths, caixas):
    x0, y0, x1, y1 = cell
    caixa = None
    for path, (bx0, by0, bx1, by1) in zip(paths, caixas):
        if x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1:   # descarte rápido por bbox
            continue
        if caixa is None:
            caixa = Bbox.from_extents(*cell)
        if path.intersects_bbox(caixa, filled=True):
            return True
    return False


def cell_intersects_obstacles(cell, obstacles):
    return _cell_intersects(cell, _caminhos(obstacles), _bboxes(obstacles))


def split_into_quadrants(cell):
    xmin, ymin, xmax, ymax = cell
    xm, ym = (xmin + xmax) / 2, (ymin + ymax) / 2
    return [(xmin, ymin, xm, ym), (xm, ymin, xmax, ym),
            (xm, ym, xmax, ymax), (xmin, ym, xm, ymax)]


def subdivide(cell, obstacles, max_depth, depth=0):
    paths, caixas = _caminhos(obstacles), _bboxes(obstacles)

    def rec(c, d):
        if d >= max_depth or not _cell_intersects(c, paths, caixas):
            return c
        return [rec(f, d + 1) for f in split_into_quadrants(c)]

    return rec(cell, depth)


def collect_leaves(tree):
    if isinstance(tree, tuple):
        return [tree]
    return [folha for filho in tree for folha in collect_leaves(filho)]


def plan_on_quadtree(tree, obstacles, start, goal):
    paths, caixas = _caminhos(obstacles), _bboxes(obstacles)
    livres = [f for f in collect_leaves(tree) if not _cell_intersects(f, paths, caixas)]
    if not livres:
        return None, livres

    F = np.asarray(livres, dtype=float)               # (n, 4): x0, y0, x1, y1
    centros = np.column_stack([(F[:, 0] + F[:, 2]) / 2, (F[:, 1] + F[:, 3]) / 2])

    def achar(p):
        dentro = np.nonzero((F[:, 0] <= p[0]) & (p[0] <= F[:, 2]) &
                            (F[:, 1] <= p[1]) & (p[1] <= F[:, 3]))[0]
        return int(dentro[0]) if len(dentro) else None

    s, g = achar(start), achar(goal)
    if s is None or g is None:
        return None, livres

    def vizinhos(k):
        x0, y0, x1, y1 = F[k]
        sobre_x = np.minimum(x1, F[:, 2]) - np.maximum(x0, F[:, 0])
        sobre_y = np.minimum(y1, F[:, 3]) - np.maximum(y0, F[:, 1])
        tol = 1e-9
        adj = ((sobre_x > tol) & (np.abs(sobre_y) <= tol)) | \
              ((sobre_y > tol) & (np.abs(sobre_x) <= tol))
        return np.nonzero(adj)[0]

    cg = centros[g]
    custo = {s: 0.0}
    pai = {s: None}
    fila = [(0.0, s)]
    fechados = set()
    while fila:
        _, atual = heapq.heappop(fila)
        if atual in fechados:
            continue
        fechados.add(atual)
        if atual == g:
            break
        viz = vizinhos(atual)
        if len(viz) == 0:
            continue
        passos = np.hypot(*(centros[viz] - centros[atual]).T)
        hs = np.hypot(*(centros[viz] - cg).T)
        ca = custo[atual]
        for v, passo, h in zip(viz.tolist(), passos.tolist(), hs.tolist()):
            if v in fechados:
                continue
            c = ca + passo
            if c < custo.get(v, math.inf):
                custo[v] = c
                pai[v] = atual
                heapq.heappush(fila, (c + h, v))
    if g not in pai:
        return None, livres
    if s == g:
        return [tuple(start), tuple(goal)], livres

    caminho = [tuple(goal)]
    no = g
    while no is not None:
        caminho.append(tuple(centros[no]))
        no = pai[no]
    caminho.append(tuple(start))
    return caminho[::-1], livres
