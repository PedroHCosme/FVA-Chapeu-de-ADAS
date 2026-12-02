# -*- coding: utf-8 -*-
"""Caminho no corredor de cones por fileiras (veiculo_real/SPEC_CAMINHO.md). So numpy; usado pelo main.py e pelo avaliador.
Referenciais: 'carro' = eixo dianteiro, x a frente, y a esquerda; 'mundo' = odometro. pose = (rumo, x, y) do eixo dianteiro no mundo."""
from collections import namedtuple
from math import atan2, hypot

import numpy as np

P = dict(
    PASSO=0.1, K_ESTREITA=0.3, W_MIN=0.8, FOLGA_UMA=0.275, D_SEM_ANCORA=0.525, R_MIN=1.19, D_CORTE=0.20, N_RAIO=3, MEIA_CARRO=0.125,
    W_PAR=(0.65, 2.65), DW_ANCORA=0.2, TAXA_D=0.3, LADO_MIN=0.2, X_PERTO=1.0, K_LISO=4,
    ALCANCE=3.0, ANG_MAX=np.pi / 2, K_FEIXE=5, W_ANG=1.0, W_ESP=0.2, W_ANT=1.0, W_FORA=0.5, ESP=0.7,
    RAIO_CASA=0.15, RAIO_X2=0.03, PESO_MAX=8.0, FALTAS=6, VISIVEL_X=(0.8, 3.0), VISIVEL_ANG=np.deg2rad(24.0),
    X_CAMERA=0.175, GUINADA=np.deg2rad(4.0), ATRAS=1.0, X_LONGE=6.0,
    A_LAT=0.33, V_CURVA=0.6, IDADE_MAX=0.5, VAO_MAX=3.0, VELHO_MAX=1.0, T_DESTRAVA=1.0, T_ESTERCO=0.5,
    E_MAX=1.25, E_LENTO=0.6, L_MIN_RAIO=0.6,
    # CHAVE: suaviza o afastamento a fileira antes de montar o caminho (media movel de +-LISO_D pontos de PASSO). 0 = desligada; 4 = +-0,4 m, o valor
    # testado (1/12, so simulador e replay de 26/11: caminho mais longo e menos toques; erro p95 a 1,2 m 3 cm pior). Nao testada no carro. PLANO_SIM.md
    LISO_D=0,
    # CHAVE: fileira sem rotulo de lado (so cones longe do carro) recebe o lado dos cones da mesma COR a ate COR_LADO m do carro, em vez da reta
    # extrapolada. Sem isto, na entrada de uma curva fechada a fileira de fora (cones a direita do carro e longe a esquerda) saia "a esquerda",
    # as duas fileiras ficavam do mesmo lado e o metodo parava sem caminho (1/12, corrida 060003, 24 s). 0 = desligada; 2.5 = o valor testado
    # (so replay de 1/12). Nao testada no carro.
    COR_LADO=2.5,
    # CHAVE (agnostico a cor): o lado de cada fileira sai da GEOMETRIA relativa, nao do lado de cada cor nem da reta da propria fileira (lado()).
    # Com o caminho anterior: lado = onde a fileira fica em relacao a ele. Sem ele e com as duas fileiras: a de y maior e a esquerda.
    # 0 = desligada; 1 = so quando lado() esta em duvida ou as duas fileiras caem do mesmo lado; 2 = sempre manda. So replay. Nao testada no carro.
    LADO_REL=0,
    # CHAVE: so cones vistos pelo menos CORTE_VISTAS vezes cortam o caminho por proximidade (D_CORTE). 060003 (30/10): o caminho era cortado a ~7 cm de
    # cones no MEIO do corredor com 2-16 vistas (reflexos/falsos; os reais da fileira tem 100-500) e o carro ficava sem caminho. Os da fileira continuam
    # no teste de cruzamento. 0 = todos cortam (como era).
    CORTE_VISTAS=0,
    # CHAVE: planejador por ARCOS CANDIDATOS (tentaculos), sem fileiras, sem lado de cor e sem cadeias. 0 = o metodo de fileiras. Ver tentaculos().
    TENT=0, TENT_DS=0.15, TENT_H=3.0, TENT_S1=1.0, TENT_NK=7, TENT_VISTAS=3, TENT_CENTRO=20, TENT_BARREIRA=20, TENT_LIGA=1.3, TENT_VAZIO=0.03, TENT_TAU=2.5,
    TENT_W_K=0.02, TENT_W_START=1.0, TENT_W_ANT=0.5, TENT_H0=0.6, TENT_Y0=(-0.25, 0.0, 0.25), TENT_T0=(-0.15, 0.0, 0.15))


def arco(pts):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def ponto(pts, s):
    a = arco(pts)
    return np.array([np.interp(s, a, pts[:, 0]), np.interp(s, a, pts[:, 1])])


def reamostra(pts, passo=0.1):
    if len(pts) < 2:
        return np.array(pts, float)
    a = arco(pts)
    s = np.arange(0.0, a[-1] + 1e-9, passo)
    return np.column_stack([np.interp(s, a, pts[:, 0]), np.interp(s, a, pts[:, 1])])


def projeta(pts, p=(0.0, 0.0)):
    # (s da projecao de p na polilinha, distancia com sinal: + = o caminho passa a esquerda de p)
    a, v = pts[:-1], np.diff(pts, axis=0)
    t = np.clip(((np.asarray(p) - a) * v).sum(1) / np.maximum((v * v).sum(1), 1e-12), 0.0, 1.0)
    q = a + t[:, None] * v
    i = int(np.argmin(((q - p) ** 2).sum(1)))
    n = np.array([-v[i, 1], v[i, 0]]) / max(np.hypot(*v[i]), 1e-12)
    return float(arco(pts)[i] + t[i] * np.hypot(*v[i])), float(n @ (q[i] - p))


def rumo(pts, s, meia=0.2):
    d = ponto(pts, min(s + meia, arco(pts)[-1])) - ponto(pts, max(s - meia, 0.0))
    return float(np.arctan2(d[1], d[0]))


def curvatura(pts, s, meia=0.3):
    # 1/m, + = esquerda: circulo por tres pontos em s - meia, s, s + meia. s escalar ou vetor
    L = arco(pts)[-1]
    if L < 2 * meia:
        return np.zeros(np.shape(s))[()]
    s = np.clip(s, meia, L - meia)
    a, b, c = (ponto(pts, s + k * meia) for k in (-1, 0, 1))
    u, v = b - a, c - b
    den = np.hypot(*u) * np.hypot(*v) * np.hypot(*(c - a))
    return np.where(den > 1e-12, 2.0 * (u[0] * v[1] - u[1] * v[0]) / np.maximum(den, 1e-12), 0.0)[()]


def para_mundo(pose, x, y):
    th, xf, yf = pose
    return np.column_stack([xf + np.cos(th) * x - np.sin(th) * y, yf + np.sin(th) * x + np.cos(th) * y])


def para_carro(pose, xy):
    th, xf, yf = pose
    dx, dy = xy[:, 0] - xf, xy[:, 1] - yf
    return np.column_stack([np.cos(th) * dx + np.sin(th) * dy, -np.sin(th) * dx + np.cos(th) * dy])


def dist_uma(w, s, p=P):
    # R3: distancia a fileira unica, a s metros (ao longo do caminho) da ancora de largura w
    if w is None:
        return p['D_SEM_ANCORA']
    return min(w / 2.0, max(w - p['K_ESTREITA'] * s, p['W_MIN']) - p['FOLGA_UMA'])


def teto_dentro(w, s, p=P):
    # parte 3, regra 5: so a fileira de dentro, a distancia pode crescer ate aqui (nunca abaixo de dist_uma)
    base = dist_uma(w, s, p)
    if w is None:
        return base
    return max(base, min(w - p['D_SEM_ANCORA'], max(w - p['K_ESTREITA'] * s, p['W_MIN']) - p['FOLGA_UMA']))


def ajuste_fora(d, raio, p=P):
    # so a de fora: aproxima da fileira ate o caminho ter o raio minimo, com piso
    return max(min(d, raio - p['R_MIN']), p['FOLGA_UMA'])


def v_comprimento(L):
    # 0,5 v + v^2 / 1,2 <= L
    return float((-0.6 + np.sqrt(0.36 + 4.8 * max(L, 0.0))) / 2.0)


def v_curva(pts, s0, v, p=P):
    s = np.arange(s0, arco(pts)[-1] + 1e-9, p['PASSO'])
    if not len(s):
        return np.inf
    k = np.abs(curvatura(pts, s))
    v2 = np.maximum(p['A_LAT'] / np.maximum(k, 1e-3), p['V_CURVA'] ** 2) + 1.2 * np.maximum(s - s0 - 0.5 * v, 0.0)
    return float(np.sqrt(v2.min()))


X, Y, VERDE, PESO, FALTAS, VISTAS, LADO, CONTRA = range(8)


def integra(mapa, x, y, verde, pose, p=P):
    # junta os cones do quadro (x, y no carro) ao mapa (mundo); devolve um mapa novo
    mapa = np.array(mapa, float).reshape(-1, 8).copy()
    x, y, verde = np.asarray(x, float), np.asarray(y, float), np.asarray(verde, bool)
    obs = para_mundo(pose, x, y)
    peso = 1.0 / np.maximum(x, 0.5) ** 2
    casou_o, casou_m = np.zeros(len(x), bool), np.zeros(len(mapa), bool)
    if len(x) and len(mapa):
        d = np.hypot(obs[:, None, 0] - mapa[None, :, X], obs[:, None, 1] - mapa[None, :, Y])
        d[verde[:, None] != (mapa[None, :, VERDE] > 0.5)] = np.inf
        d[d >= (p['RAIO_CASA'] + p['RAIO_X2'] * x ** 2)[:, None]] = np.inf
        while np.isfinite(d).any():
            i, j = np.unravel_index(np.argmin(d), d.shape)
            mapa[j, :2] = (mapa[j, :2] * mapa[j, PESO] + obs[i] * peso[i]) / (mapa[j, PESO] + peso[i])
            mapa[j, PESO] = min(mapa[j, PESO] + peso[i], p['PESO_MAX'])
            mapa[j, FALTAS], mapa[j, VISTAS] = 0, mapa[j, VISTAS] + 1
            casou_o[i], casou_m[j] = True, True
            d[i, :], d[:, j] = np.inf, np.inf
    if np.any(casou_m & (mapa[:, VISTAS] >= 2)):
        c = para_carro(pose, mapa[:, :2])
        ang = np.arctan2(c[:, 1], c[:, 0] - p['X_CAMERA']) - p['GUINADA']
        ve = (c[:, 0] >= p['VISIVEL_X'][0]) & (c[:, 0] <= p['VISIVEL_X'][1]) & (np.abs(ang) < p['VISIVEL_ANG'])
        mapa[~casou_m & ve, FALTAS] += 1
    novos = [[obs[i, 0], obs[i, 1], float(verde[i]), peso[i], 0, 1, 0, 0] for i in np.flatnonzero(~casou_o)]
    if novos:
        mapa = np.vstack([mapa, novos])
    c = para_carro(pose, mapa[:, :2])
    return mapa[(mapa[:, FALTAS] < p['FALTAS']) & (c[:, 0] > -p['ATRAS']) & (c[:, 0] < p['X_LONGE'])]


def destrava(mapa):
    return mapa[mapa[:, VISTAS] >= 2]


def cadeia(xy, cor, cor_alvo, ant=None, p=P):
    # melhor sequencia de indices de cor_alvo que comeca perto do carro. xy no carro; ant = caminho anterior no carro
    # contas em float puro: roda no Raspberry Pi a cada quadro (com numpy por par de cones eram dezenas de vezes mais lentas)
    q = xy.tolist()
    mesmas = [i for i in range(len(q)) if cor[i] == cor_alvo]
    perto = [i for i in mesmas if -p['ATRAS'] <= q[i][0] <= p['ALCANCE'] and abs(q[i][1]) <= 2.0]
    tem_ant = ant is not None and len(ant) > 1
    d_ant = {i: projeta(ant, xy[i])[1] if tem_ant else 0.0 for i in mesmas}

    def parcial(seq, passos, s1, s2):
        # (custo total, sequencia, custo dos passos, soma e soma dos quadrados do afastamento ao caminho anterior)
        m = len(seq)
        return passos + p['W_FORA'] * (len(mesmas) - m) + p['W_ANT'] * (s2 / m - (s1 / m) ** 2), seq, passos, s1, s2

    total = lambda f: f[0]
    feixe = [parcial([i], 0.0, d_ant[i], d_ant[i] ** 2) for i in perto]
    melhor = min(feixe, key=total, default=None)
    while feixe:
        novos = []
        for _, seq, passos, s1, s2 in feixe:
            ux, uy = q[seq[-1]]
            rx, ry = (ux - q[seq[-2]][0], uy - q[seq[-2]][1]) if len(seq) > 1 else (1.0, 0.0)
            for j in mesmas:
                vx, vy = q[j][0] - ux, q[j][1] - uy
                d = hypot(vx, vy)
                if not 0.25 < d <= p['ALCANCE'] or j in seq:
                    continue
                ang = abs(atan2(rx * vy - ry * vx, rx * vx + ry * vy))
                if ang > p['ANG_MAX']:
                    continue
                passo = p['W_ANG'] * ang ** 2 + p['W_ESP'] * max(d - p['ESP'], 0.0) ** 2
                novos.append(parcial(seq + [j], passos + passo, s1 + d_ant[j], s2 + d_ant[j] ** 2))
        feixe = sorted(novos, key=total)[:p['K_FEIXE']]
        if feixe and total(feixe[0]) < total(melhor):
            melhor = feixe[0]
    return [] if melhor is None else melhor[1]


def lado(xy, p=P):
    # +1 a fileira esta a esquerda do carro, -1 a direita, 0 em duvida. xy no carro, em ordem
    perto = xy[(xy[:, 0] >= -p['ATRAS']) & (xy[:, 0] <= p['X_PERTO'])]
    if len(perto):
        y0 = perto[np.argmin(np.abs(perto[:, 0])), 1]
    elif len(xy) >= 3:   # sem cone perto: a reta pelos dois primeiros, ate x = 0 (um circulo ajustado a reta seguida de curva dava o lado errado)
        (x1, y1), (x2, y2) = xy[:2]
        if abs(x2 - x1) < 0.05:
            return 0
        y0 = y1 - x1 * (y2 - y1) / (x2 - x1)
    else:
        return 0
    return 0 if abs(y0) < p['LADO_MIN'] else int(np.sign(y0))


def lado_rel(c, confs, ant, p=P):
    # {cor: +1 esquerda / -1 direita} so por geometria. confs = {cor: indices em c das fileiras confirmadas}; ant = caminho anterior no carro ou None
    out = {}
    if ant is not None and len(ant) > 1:
        for a, conf in confs.items():     # projeta(): + = o caminho passa a esquerda do cone, ou seja o cone esta a direita
            if conf:
                o = -float(np.mean([projeta(ant, c[j])[1] for j in conf]))
                if abs(o) > p['LADO_MIN']:
                    out[a] = 1 if o > 0 else -1
        return out
    if all(len(v) >= 1 for v in confs.values()):
        xm = float(np.mean(c[sum(confs.values(), []), 0]))
        y = {}
        for a, conf in confs.items():
            q = c[conf][np.argsort(c[conf][:, 0])]
            y[a] = float(np.interp(xm, q[:, 0], q[:, 1]))
        if abs(y[True] - y[False]) > 2 * p['LADO_MIN']:
            out[True], out[False] = (1, -1) if y[True] > y[False] else (-1, 1)
    return out


def marca_lado(mapa, idx, s):
    # grava o lado visto perto do carro; so vira apos 2 quadros contrarios
    for j in idx:
        if mapa[j, LADO] in (0, s):
            mapa[j, LADO], mapa[j, CONTRA] = s, 0
        else:
            mapa[j, CONTRA] += 1
            if mapa[j, CONTRA] >= 2:
                mapa[j, LADO], mapa[j, CONTRA] = s, 0


def _normais(pts, meia):
    # normal a esquerda em cada ponto, pela corda de +- meia; nas pontas a corda encolhe (torta, ela deformaria o fim)
    a = arco(pts)
    h = np.clip(np.minimum(a, a[-1] - a), 0.05, meia)
    t = ponto(pts, a + h) - ponto(pts, a - h)
    return np.column_stack([-t[1], t[0]]) / np.maximum(np.hypot(*t), 1e-12)[:, None]


def _sem_laco(novo, base):
    # quantos pontos iniciais da curva deslocada andam no mesmo sentido da base (deslocamento maior que o raio faz laco)
    volta = (np.diff(novo, axis=0) * np.diff(base, axis=0)).sum(1) <= 0
    return int(np.argmax(volta)) + 1 if volta.any() else len(novo)


def _alisa(q, k):
    # media movel de +-k amostras, encolhendo nas pontas (as pontas nao saem do lugar)
    i = np.arange(len(q))
    k = np.minimum(k, np.minimum(i, len(q) - 1 - i))
    c = np.vstack([[0.0, 0.0], np.cumsum(q, axis=0)])
    return (c[i + k + 1] - c[i - k]) / (2 * k + 1)[:, None]


def _fileira(cones, ant, p):
    # polilinha (a cada PASSO) de uma fileira, ou None. Com menos de 3 cones: caminho anterior deslocado ate eles
    if cones is None or not len(cones):
        return None
    if len(cones) >= 3:
        liso = np.array(cones, float)
        # arredonda os bicos da polilinha: sem isto a curvatura em +-0,3 m passa do raio minimo em curva de raio bem maior
        ref = reamostra(_alisa(reamostra(liso, p['PASSO']), p['K_LISO']), p['PASSO'])
    elif ant is not None and len(ant) > 1:
        # deslocamento pela normal (e nao translacao): o caminho refeito a cada quadro sobre si mesmo nao muda de raio
        o = np.mean([-projeta(ant, c)[1] for c in cones])
        ref = ant + o * _normais(ant, p['ESP'] / 2)
        ref = reamostra(ref[:_sem_laco(ref, ant)], p['PASSO'])
    elif len(cones) == 2:
        ref = reamostra(np.array(cones, float), p['PASSO'])
    else:
        return None
    return ref if len(ref) > 1 else None


def _referencia(esq, dir_, ant, p=P):
    # (polilinha de referencia, lado dela +1/-1, cones dela, polilinha da outra ou None), ou None
    f = [(r, k, c) for c, k in ((esq, 1), (dir_, -1)) for r in [_fileira(c, ant, p)] if r is not None]
    if not f:
        return None
    f.sort(key=lambda t: -np.hypot(*np.diff(t[0], axis=0).T)[t[0][1:, 0] > 0].sum())   # maior arco a frente
    # para o par, a outra fileira so vai ate onde ha cone: o caminho anterior estendido inventaria pares (e ancoras)
    outra = _fileira(esq if f[0][1] < 0 else dir_, None, p)
    return f[0] + (outra,)


def _pares(ref, n, outra, p):
    # para cada ponto da referencia: (largura ate a outra fileira, se o par vale)
    a, v = outra[:-1], np.diff(outra, axis=0)
    rel = ref[:, None, :] - a[None, :, :]
    t = np.clip((rel * v).sum(2) / np.maximum((v * v).sum(1), 1e-12), 0.0, 1.0)
    pe = a[None] + t[..., None] * v[None]
    j = np.argmin(((pe - ref[:, None, :]) ** 2).sum(2), axis=1)
    i = np.arange(len(ref))
    pe, t = pe[i, j], t[i, j]
    tang = v[j] / np.maximum(np.hypot(*v[j].T), 1e-12)[:, None]
    w = (n * (pe - ref)).sum(1)
    # na ponta da outra fileira so vale se a perpendicular ainda alcanca (meio passo de folga)
    ponta = ((j == 0) & (t <= 0)) | ((j == len(v) - 1) & (t >= 1))
    fora = ponta & (np.abs((tang * (ref - pe)).sum(1)) > p['PASSO'] / 2)
    mesmo = (tang * np.gradient(ref, axis=0)).sum(1) > 0
    return w, ~fora & mesmo & (w >= p['W_PAR'][0]) & (w <= p['W_PAR'][1])


def meio(esq, dir_, ancora, ant=None, p=P):
    # (pts, origem 0 par / 1 uma fileira, distancia a referencia, ancora). A ancora devolvida e o proprio objeto recebido se nao houve nova
    r = _referencia(esq, dir_, ant, p)
    if r is None:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), ancora
    ref, k_ref, cones, outra = r
    n = -k_ref * _normais(ref, p['ESP'] / 2)          # para dentro do corredor
    s = arco(ref)
    w, par = np.zeros(len(ref)), np.zeros(len(ref), bool)
    if outra is not None:
        w, par = _pares(ref, n, outra, p)
        sc = [projeta(ref, c)[0] for c in cones]
        i = np.clip(np.round(np.array(sc) / p['PASSO']), 0, len(ref) - 1).astype(int)
        for a in range(len(sc) - 1):
            ia, ib = i[a], i[a + 1]
            if par[ia] and par[ib] and abs(w[ia] - w[ib]) <= p['DW_ANCORA']:
                ancora = (float(min(w[ia], w[ib])), float(min(sc[a], sc[a + 1])))
    larg = None if ancora is None else ancora[0]
    dist = s * 0 if ancora is None else np.abs(s - ancora[1])     # da ancora ate o ponto, para a frente ou para tras
    curv = curvatura(ref, s)
    d, volta = np.zeros(len(ref)), False
    for i in range(len(ref)):
        if par[i]:
            d[i] = w[i] / 2.0
            volta = volta or (i > 0 and not par[i - 1])
            if volta:                                  # o par voltou: a distancia anda no maximo TAXA_D por metro
                passo = p['TAXA_D'] * p['PASSO']
                d[i] = np.clip(w[i] / 2.0, d[i - 1] - passo, d[i - 1] + passo)
                volta = abs(d[i] - w[i] / 2.0) > 1e-9
                d[i] = min(d[i], w[i] - p['D_CORTE'])
        else:
            volta = False
            d[i] = dist_uma(larg, dist[i], p)
            raio = 1.0 / max(abs(curv[i]), 1e-6)
            if curv[i] * k_ref > 0:                    # fileira de dentro
                if raio + d[i] < p['R_MIN']:
                    d[i] = max(d[i], min(teto_dentro(larg, dist[i], p), p['R_MIN'] - raio))
            elif raio - d[i] < p['R_MIN']:             # fileira de fora
                d[i] = ajuste_fora(d[i], raio, p)
    if p['LISO_D']:                                    # sem isto, quinas em d viram curva falsa e o corte por raio encurta o caminho
        d = _alisa(np.column_stack([d, d]), p['LISO_D'])[:, 0]
    pts = ref + n * d[:, None]
    m = _sem_laco(pts, ref)
    pts, d, origem = pts[:m], d[:m], (~par[:m]).astype(float)
    if m < 2:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), ancora
    a = arco(pts)
    pts = reamostra(pts, p['PASSO'])
    sn = np.arange(len(pts)) * p['PASSO']
    return pts, np.round(np.interp(sn, a, origem)), np.interp(sn, a, d), ancora


def _livre(pts, cones, fileiras, p):
    # quantos pontos iniciais nao chegam a D_CORTE de um cone nem cruzam uma fileira
    ruim = np.zeros(len(pts), bool)
    if len(cones):
        ruim = (np.hypot(*(pts[:, None, :] - cones[None, :, :]).T) < p['D_CORTE']).any(0)
    cruz = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    for f in fileiras:
        if len(f) < 2 or len(pts) < 2:
            continue
        a, ab = f[:-1], np.diff(f, axis=0)
        q, qq = pts[:-1, None, :], np.diff(pts, axis=0)[:, None, :]
        o1, o2 = cruz(ab, q - a), cruz(ab, pts[1:, None, :] - a)      # lados dos pontos do caminho em relacao a fileira
        o3, o4 = cruz(qq, a - q), cruz(qq, a + ab - q)                # lados dos cones em relacao ao caminho
        ruim[1:] |= ((o1 * o2 <= 0) & (o3 * o4 <= 0) & ((o1 != 0) | (o2 != 0))).any(1)
    return int(np.argmax(ruim)) if ruim.any() else len(pts)


def corta(pts, cones, fileiras, contador, p=P):
    # parte 3, regra 6. contador = quadros seguidos com raio abaixo do minimo
    pts = pts[:_livre(pts, cones, fileiras, p)]
    apertado = np.abs(curvatura(pts, arco(pts))) > 1.0 / p['R_MIN'] if len(pts) > 1 else np.zeros(0, bool)
    contador = contador + 1 if apertado.any() else 0
    if contador >= p['N_RAIO']:
        n_min = int(round(p['L_MIN_RAIO'] / p['PASSO'])) + 1 if p['L_MIN_RAIO'] else 0   # 0 = regra da especificacao: pode apagar tudo
        pts = pts[:max(int(np.argmax(apertado)), n_min)]
    return pts, contador


# n = numero do quadro; t = carimbo do quadro; pts N x 2 e cones M x 2 no MUNDO; origem N (0 par, 1 uma fileira);
# folga N x 2 = distancia ao cone mais perto da fileira esquerda e da direita (inf se nao ha); salto = geracao do odometro
Resultado = namedtuple('Resultado', 'n t pts origem folga cones largura salto')
Leitura = namedtuple('Leitura', 'e psi v_max estado L n destrava')     # estado: 0 sem caminho, 1 novo, 2 guardado


def _antes_do_carro(pts):
    # indice do ultimo ponto antes da projecao do carro: o que ficou para tras nao e cortado
    if len(pts) < 2:
        return 0
    return max(int(np.searchsorted(arco(pts), projeta(pts)[0], side='right')) - 1, 0)


def _resto(pts):
    # (s do carro no caminho, comprimento dali ate o fim)
    if len(pts) < 2:
        return 0.0, 0.0
    s = projeta(pts)[0]
    return s, float(arco(pts)[-1] - s)


def _comeca_a_frente(pts, s):
    return s <= 1e-9 and pts[0, 0] > 0.1


_TENT = {}


def _modelos(p):
    # arcos de duas curvaturas (k1 nos primeiros TENT_S1 m, k2 no resto, ate TENT_H) saindo da origem com rumo 0; (A, N, 3) = x, y, rumo. Calculados uma vez
    chave = (p['TENT_H'], p['TENT_S1'], p['TENT_NK'], p['R_MIN'], p['TENT_DS'])
    if chave not in _TENT:
        kmax = 1.0 / p['R_MIN']
        ks = np.linspace(-kmax, kmax, p['TENT_NK'])
        ds = p['TENT_DS']
        n = int(round(p['TENT_H'] / ds))
        n1 = int(round(p['TENT_S1'] / ds))
        arcos, kk = [], []
        for k1 in ks:
            for k2 in ks:
                k = np.where(np.arange(n) < n1, k1, k2)
                th = np.concatenate([[0.0], np.cumsum(k * ds)])[:n + 1]
                x = np.concatenate([[0.0], np.cumsum(np.cos(th[:-1] + k * ds / 2) * ds)])
                y = np.concatenate([[0.0], np.cumsum(np.sin(th[:-1] + k * ds / 2) * ds)])
                arcos.append(np.column_stack([x, y, th]))
                kk.append((k1, k2))
        _TENT[chave] = (np.array(arcos), np.array(kk))
    return _TENT[chave]


def tentaculos(c, cor, vistas, ant, h, p):
    """Caminho no corredor sem fileiras e sem lados. c = cones no carro (M x 2), cor, vistas (M). ant = caminho anterior no carro ou None; h = meia largura (m).
    Testa arcos de duas curvaturas saindo de varias posicoes e rumos perto do carro. Rejeita o arco que passa a menos de D_CORTE de um cone ou cruza uma barreira
    (segmento entre dois cones da MESMA cor a ate TENT_LIGA m: so agrupa fileira, nao diz o lado). Custo: centralizar (distancia ao cone mais perto de cada lado do
    proprio arco; com um lado so, ficar a h dele), curvatura, partida longe do carro, distancia ao caminho anterior. Devolve (pts N x 2 no carro, dl, dr, h novo) ou None."""
    mod, kk = _modelos(p)
    ok = (vistas >= p['TENT_VISTAS']) & (c[:, 0] > -1.0) & (c[:, 0] < p['TENT_H'] + 1.5) & (np.abs(c[:, 1]) < 3.0)
    if ok.sum() < 1:
        return None
    q, cr, vi = c[ok], cor[ok], vistas[ok]
    cent = vi >= min(p['TENT_CENTRO'], 0.3 * vi.max())     # cones que contam para centralizar (os de poucas vistas so contam como obstaculo)
    y0s, t0s = np.array(p['TENT_Y0']), np.array(p['TENT_T0'])
    # arcos (S, A, N, 2) por rotacao e deslocamento da partida
    cs, sn = np.cos(t0s), np.sin(t0s)
    X = mod[None, :, :, 0] * cs[:, None, None] - mod[None, :, :, 1] * sn[:, None, None]
    Y = mod[None, :, :, 0] * sn[:, None, None] + mod[None, :, :, 1] * cs[:, None, None]
    Th = mod[None, :, :, 2] + t0s[:, None, None]
    S = len(t0s) * len(y0s)
    P0 = np.repeat(np.arange(len(t0s)), len(y0s))
    P1 = np.tile(np.arange(len(y0s)), len(t0s))
    ax = X[P0] + 0.0
    ay = Y[P0] + y0s[P1][:, None, None]
    th = Th[P0]
    A = ax.shape[1]
    ax, ay, th = ax.reshape(S * A, -1), ay.reshape(S * A, -1), th.reshape(S * A, -1)
    # (R, N) contra cones (M)
    dx = q[None, None, :, 0] - ax[:, :, None]
    dy = q[None, None, :, 1] - ay[:, :, None]
    d = np.hypot(dx, dy)
    valido = ~(d < p['D_CORTE'] + 0.03).any((1, 2))   # +3 cm: a amostragem de TENT_DS nao pega o ponto mais perto do segmento
    if not valido.any():
        return None
    # barreiras: pares da mesma cor, ambos com vistas suficientes, a ate TENT_LIGA m. Testadas so nos melhores arcos (mais barato)
    fortes = vi >= p['TENT_BARREIRA']
    DD = np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1])
    bi, bj = np.nonzero(np.triu((cr[:, None] == cr[None, :]) & fortes[:, None] & fortes[None, :] & (DD <= p['TENT_LIGA']), 1))

    def cruza(idx):
        b0, b1 = q[bi][None, None], q[bj][None, None]
        cz = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        a0e = np.stack([ax[idx, :-1], ay[idx, :-1]], -1)[:, :, None]
        a1e = np.stack([ax[idx, 1:], ay[idx, 1:]], -1)[:, :, None]
        o1, o2 = cz(b1 - b0, a0e - b0), cz(b1 - b0, a1e - b0)
        o3, o4 = cz(a1e - a0e, b0 - a0e), cz(a1e - a0e, b1 - a0e)
        return ((o1 * o2 < 0) & (o3 * o4 < 0)).any((1, 2))

    # lados: relativos ao PROPRIO arco (tangente do ponto), so cones ao lado (|along| <= 0.6)
    tx, ty = np.cos(th)[:, :, None], np.sin(th)[:, :, None]
    along = dx * tx + dy * ty
    lat = tx * dy - ty * dx
    perto = (np.abs(along) <= 0.6) & cent[None, None, :]
    CAP = 1.5
    dl = np.where(perto & (lat > 0), lat, CAP).min(2)
    dr = np.where(perto & (lat < 0), -lat, CAP).min(2)
    ambos, so_e, so_d = (dl < CAP) & (dr < CAP), (dl < CAP) & (dr >= CAP), (dr < CAP) & (dl >= CAP)
    cst = np.where(ambos, ((dl - dr) / 2) ** 2, np.where(so_e, (dl - h) ** 2, np.where(so_d, (dr - h) ** 2, p['TENT_VAZIO'])))
    s = np.arange(ax.shape[1]) * p['TENT_DS']
    w = np.exp(-s / p['TENT_TAU'])
    custo = (cst * w).sum(1) / w.sum()
    k12 = np.tile(kk, (S, 1))
    custo = custo + p['TENT_W_K'] * (k12 ** 2).sum(1) + p['TENT_W_START'] * (y0s[P1].repeat(A) ** 2 + (0.5 * t0s[P0].repeat(A)) ** 2)
    if ant is not None and len(ant) > 1:
        a = ant[(ant[:, 0] > 0.0)]
        if len(a) > 1:
            xs = np.interp(np.arange(0.2, min(a[:, 0].max(), p['TENT_H']), 0.2), a[:, 0], a[:, 1])
            idx = np.round(np.arange(0.2, min(a[:, 0].max(), p['TENT_H']), 0.2) / p['TENT_DS']).astype(int)
            idx = idx[idx < ax.shape[1]]
            custo = custo + p['TENT_W_ANT'] * ((ay[:, idx] - xs[:len(idx)]) ** 2).mean(1)
    custo = np.where(valido, custo, np.inf)
    ordem, i = np.argsort(custo), None
    for a0 in range(0, min(len(ordem), 400), 40):
        idx = ordem[a0:a0 + 40]
        idx = idx[np.isfinite(custo[idx])]
        if not len(idx):
            break
        mau = cruza(idx) if len(bi) else np.zeros(len(idx), bool)
        if not mau.all():
            i = int(idx[np.argmin(mau)])           # o primeiro (de menor custo) sem cruzamento
            break
    if i is None:
        return None
    pts = np.column_stack([ax[i], ay[i]])
    h2 = h
    if ambos[i].sum() >= 5:
        h2 = float(np.clip(0.9 * h + 0.1 * np.median((dl[i] + dr[i])[ambos[i]]) / 2, 0.35, 1.0))
    # prefixo de 3 pontos para tras (o caminho cobre o carro)
    ang = th[i, 0]
    pre = pts[0] - p['TENT_DS'] * np.arange(2, 0, -1)[:, None] * np.array([np.cos(ang), np.sin(ang)])
    return np.vstack([pre, pts]), np.concatenate([[CAP] * 2, dl[i]]), np.concatenate([[CAP] * 2, dr[i]]), h2


class Planejador:
    """Thread da visao: um quadro() por imagem."""

    def __init__(self, p=P):
        self.p, self.n, self.salto = p, 0, None
        self.reinicia()

    def reinicia(self):
        self.mapa, self.ancora, self.ant, self.contador, self.res = np.zeros((0, 8)), None, None, 0, None
        self.andado, self.pose = 0.0, None   # odometro desde o reinicio (R3: distancia andada desde a ancora)

    def destrava(self):
        self.mapa = destrava(self.mapa)

    def _tentaculos(self, m, c, cor, ant, pose, t, salto):
        p = self.p
        r = tentaculos(c, cor, m[:, VISTAS], ant, getattr(self, 'h', p['TENT_H0']), p) if len(m) else None
        if r is None:
            pts, folga = np.zeros((0, 2)), np.zeros((0, 2))
        else:
            pts, dl, dr, self.h = r
            folga = np.column_stack([dl, dr])
            folga[folga >= 1.5] = np.inf
        mundo = para_mundo(pose, pts[:, 0], pts[:, 1]) if len(pts) else np.zeros((0, 2))
        if len(pts) > 1:
            self.ant = mundo
        self.n += 1
        self.res = Resultado(self.n, t, mundo, np.zeros(len(pts)), folga, m[:, :2].copy(), np.nan, salto)
        for a in (self.res.pts, self.res.origem, self.res.folga, self.res.cones):
            a.setflags(write=False)
        return self.res

    def quadro(self, x, y, verde, pose, t, salto=0):
        p = self.p
        if salto != self.salto:
            self.reinicia()
            self.salto = salto
        if self.res is not None and t <= self.res.t:
            return self.res
        if self.pose is not None:
            self.andado += float(np.hypot(pose[1] - self.pose[1], pose[2] - self.pose[2]))
        self.pose = pose
        self.mapa = m = integra(self.mapa, x, y, verde, pose, p)
        c, cor = para_carro(pose, m[:, :2]), m[:, VERDE] > 0.5
        ant = None
        if self.ant is not None:
            ant = para_carro(pose, self.ant)
            ant = ant[max(_antes_do_carro(ant) - 10, 0):]             # consumido ao andar (fica 1 m atras)
            if _resto(ant)[1] <= p['PASSO']:
                ant = None
        if p.get('TENT'):
            return self._tentaculos(m, c, cor, ant, pose, t, salto)
        fileiras, lados, mesmo = [], {}, False
        seqs = {alvo: cadeia(c, cor, alvo, ant, p) for alvo in (True, False)}
        confs = {alvo: [j for j in s if m[j, VISTAS] >= 2] for alvo, s in seqs.items()}   # lado e par: so os vistos 2 vezes
        rel = lado_rel(c, confs, ant, p) if p.get('LADO_REL') else {}
        for alvo in (True, False):
            seq, conf = seqs[alvo], confs[alvo]
            fileiras.append(c[seq])                                   # o corte usa todos
            if not conf:
                continue
            g = lado(c[conf], p)
            if g:
                marca_lado(m, [j for j in conf if -p['ATRAS'] <= c[j, 0] <= p['X_PERTO']], g)
            rot = m[conf, LADO]
            k = int(np.sign(rot.sum())) if rot.any() else g           # empate de rotulos = duvida
            if p['COR_LADO'] and not rot.any():
                voto = m[(cor == alvo) & (np.hypot(c[:, 0], c[:, 1]) <= p['COR_LADO']), LADO].sum()
                k = int(np.sign(voto)) if voto else k
            if alvo in rel and (p['LADO_REL'] == 2 or k == 0 or k in lados):   # geometria relativa: manda (2) ou so resolve duvida e conflito (1)
                k = rel[alvo]
            if k:
                if k in lados:          # duas fileiras no mesmo lado: so e contradicao se as duas tem 2+ cones confirmados
                    mesmo = mesmo or min(len(conf), len(lados[k][1])) >= 2
                    if len(conf) <= len(lados[k][1]):
                        continue            # fica a mais comprida (o cone sozinho continua valendo no corte)
                lados[k] = (seq, conf)
        esq, dir_ = (c[lados[k][1]] if k in lados else None for k in (1, -1))
        ref = None if mesmo else _referencia(esq, dir_, ant, p)       # duas fileiras no mesmo lado: sem caminho
        pts, origem = np.zeros((0, 2)), np.zeros(0)
        if ref is not None:
            ref, anc = ref[0], None
            if self.ancora is not None:
                q = para_carro(pose, self.ancora[1])[0]
                s0 = projeta(ref, q)[0]
                if s0 <= 0 and (q - ref[0]) @ (ref[1] - ref[0]) < 0:  # ancora atras do comeco
                    s0 = -max(float(np.hypot(*(q - ref[0]))), self.andado - self.ancora[2])
                anc = (self.ancora[0], s0)
            pts, origem, _, nova = meio(esq, dir_, anc, ant, p)
            if nova is not anc:                                       # so ancora NOVA muda a guardada (senao ela andaria)
                a = ponto(ref, nova[1])
                self.ancora = (nova[0], para_mundo(pose, *a), self.andado + max(float(a[0]), 0.0))   # odometro quando o eixo passar por ela
        i = _antes_do_carro(pts)
        c_corte = c[m[:, VISTAS] >= p['CORTE_VISTAS']] if p.get('CORTE_VISTAS') else c
        livre, self.contador = corta(pts[i:], c_corte, fileiras, self.contador, p)
        fim = i + len(livre) if len(livre) > 1 else 0
        pts, origem = pts[max(i - 3, 0):fim], origem[max(i - 3, 0):fim]
        folga = np.full((len(pts), 2), np.inf)
        for col, k in enumerate((1, -1)):
            if k in lados and len(pts):
                folga[:, col] = np.hypot(*(pts[:, None, :] - c[lados[k][0]][None, :, :]).T).min(0)
        mundo = para_mundo(pose, pts[:, 0], pts[:, 1])
        if len(pts) > 1:
            self.ant = mundo
        self.n += 1
        self.res = Resultado(self.n, t, mundo, origem.copy(), folga, (m[m[:, VISTAS] >= p['CORTE_VISTAS'], :2] if p.get('CORTE_VISTAS') else m[:, :2]).copy(),
                             np.nan if self.ancora is None else self.ancora[0], salto)
        for a in (self.res.pts, self.res.origem, self.res.folga, self.res.cones):
            a.setflags(write=False)
        return self.res


def _liga(pts, g, cones, p):
    # caminho que comeca a frente: prefixa o guardado que cobre o vao, ou um arco para tras.
    # Devolve (caminho, se o arco e inventado); (None, False) = sem caminho
    p0 = pts[0]
    if np.hypot(*p0) > p['VAO_MAX']:
        return None, False
    pre = np.zeros((0, 2))
    if g is not None and len(g) > 1:
        sg, s1 = projeta(g)[0], projeta(g, p0)[0]
        if not _comeca_a_frente(g, sg) and s1 > sg and np.hypot(*(ponto(g, s1) - p0)) <= p['D_CORTE']:
            a = arco(g)
            pre = g[(a >= sg - 0.3) & (a < s1 - p['PASSO'] / 2)]
    inventado = not len(pre)
    if inventado:
        k = float(np.clip(curvatura(pts, 0.3), -1.0 / p['R_MIN'], 1.0 / p['R_MIN']))
        n = int(np.ceil((np.hypot(*p0) + 0.3) / p['PASSO']))
        ang = rumo(pts, 0.3, 0.3) - 0.3 * k - k * p['PASSO'] * (np.arange(n) + 0.5)
        pre = (p0 - p['PASSO'] * np.cumsum(np.column_stack([np.cos(ang), np.sin(ang)]), axis=0))[::-1]
    ate = np.vstack([reamostra(np.vstack([pre, p0]), p['PASSO']), p0])    # so o trecho de ligacao
    i = _antes_do_carro(ate)
    if _livre(ate[i:], cones, [], p) < len(ate) - i:
        return None, False
    tudo = reamostra(np.vstack([pre, pts]), p['PASSO'])
    if _comeca_a_frente(tudo, projeta(tudo)[0]):
        return None, False
    return tudo, inventado


class Condutor:
    """Thread de controle: um ciclo() por passo. So le o Resultado."""

    def __init__(self, p=P):
        self.p, self.salto = p, None
        self.reinicia()

    def reinicia(self):
        self.guardado, self.n_guardado, self.cones = None, None, np.zeros((0, 2))
        self.andado, self.pose, self.parado = 0.0, None, None

    def ciclo(self, res, pose, v, t, salto=0):
        p = self.p
        if salto != self.salto:
            self.reinicia()
            self.salto = salto
        if self.pose is not None:
            self.andado += float(np.hypot(pose[1] - self.pose[1], pose[2] - self.pose[2]))
        self.pose = pose
        v = float(v) if np.isfinite(v) else 0.0
        parado, v = abs(v) < 0.05, max(v, 0.0)
        integro = res is not None and res.salto == salto and -p['IDADE_MAX'] <= t - res.t <= p['IDADE_MAX']
        if integro:
            self.cones = res.cones
        cones = para_carro(pose, self.cones)
        g = None if self.guardado is None else para_carro(pose, self.guardado)
        estado, usado, v_max, L = 0, None, 0.0, 0.0
        if integro:
            novo, inventado = para_carro(pose, res.pts), False
            s, L = _resto(novo)
            if L > 1e-6 and _comeca_a_frente(novo, s):
                novo, inventado = _liga(novo, g, cones, p)
                if novo is not None:
                    s, L = _resto(novo)
            if novo is not None:                                  # ligacao recusada = sem caminho, nem o guardado libera
                if L < 0.5 * v + v * v / 1.2 and g is not None and self.andado <= p['VELHO_MAX']:
                    sg, Lg = _resto(g)
                    i = _antes_do_carro(g)
                    if Lg > L and not _comeca_a_frente(g, sg) and _livre(g[i:], cones, [], p) == len(g) - i:
                        estado, usado, L = 2, g, Lg
                        v_max = min(v, v_comprimento(Lg), v_curva(g, sg, v, p))    # nunca acelera
                if estado == 0 and L > 1e-6:
                    estado, usado = 1, novo
                    v_max = min(v_comprimento(L), v_curva(novo, s, v, p), p['V_CURVA'] if inventado else np.inf)
                    if res.n != self.n_guardado:
                        # o arco inventado nao e guardado: no ciclo seguinte valeria como caminho real, sem o limite
                        self.guardado = res.pts if inventado else para_mundo(pose, novo[:, 0], novo[:, 1])
                        self.n_guardado, self.andado = res.n, 0.0
        if estado == 0:
            L = 0.0
            if g is not None:                       # so para o esterco enquanto freia: o trecho que nao chega a um cone
                i = _antes_do_carro(g)
                trecho = g[max(i - 3, 0):i + _livre(g[i:], cones, [], p)]
                if _resto(trecho)[1] > 1e-6:
                    usado = trecho
        e = psi = None
        if usado is not None:
            s, e = projeta(usado)
            psi = rumo(usado, s)
        if estado and abs(e) > p['E_MAX']:          # caminho longe demais ao lado: nao e o nosso corredor
            estado, v_max, L = 0, 0.0, 0.0
        elif estado and abs(e) > p['E_LENTO']:
            v_max = min(v_max, p['V_CURVA'])
        pulso = False
        if estado == 0 and parado:
            if self.parado is None:
                self.parado = t
            elif t - self.parado >= p['T_DESTRAVA'] - 1e-9:
                pulso, self.parado = True, t
        else:
            self.parado = None
        return Leitura(e, psi, float(v_max), estado, float(L), -1 if res is None else res.n, pulso)


def pose_prevista(pose, v, w, T, L):
    # anda o eixo TRASEIRO v*T com o rumo medio e devolve o eixo dianteiro (L a frente)
    th, xf, yf = pose
    x = xf - L * np.cos(th) + v * T * np.cos(th + w * T / 2)
    y = yf - L * np.sin(th) + v * T * np.sin(th + w * T / 2)
    th += w * T
    return th, x + L * np.cos(th), y + L * np.sin(th)
