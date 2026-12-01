# -*- coding: utf-8 -*-
"""Caminho novo (fva_car/caminho.py) x metodo atual contra o gabarito, nas corridas gravadas (SPEC_CAMINHO.md, A1, A1b, A2, A3).
Rodar de veiculo_real/analise:
  python avalia_novo.py --teste
  python avalia_novo.py [corridas] [--k 1] [--sem-cor verde|outra] [--espaca 1.0] [--rumo-modelo]
Erro = distancia do ponto do caminho a L m de arco a frente do eixo ate o meio do gabarito (so onde ha as DUAS fileiras).
O 'atual' e o y = e + x tan(psi) + c x^2 gravado no cache do gabarito: nao muda com --sem-cor / --espaca, por isso some nesses modos.
Corridas SEM giroscopio (w_imu todo nan) tem o rumo do cache = 0: aqui o rumo e refeito pelo esterco do log (como no sim_caminho.py) e elas saem
num grupo separado, so informativo. --rumo-modelo refaz o rumo em todas (mede o quanto essa troca muda o resultado)."""
import argparse
import importlib.util

import numpy as np

import gabarito as G

AQUI = G.AQUI
ROXO = AQUI.parent / 'tools' / 'experimentos' / 'roxo'
_s = importlib.util.spec_from_file_location('caminho', AQUI.parent / 'fva_car' / 'caminho.py')   # sem importar o pacote (hardware)
C = importlib.util.module_from_spec(_s)
_s.loader.exec_module(C)

CORRIDAS = ['20261030_' + s for s in ('044903', '044312', '051343', '050526', '051807', '045529', '045414', '050216')]
DIST = (0.6, 1.2)
FAIXAS = {'>=1,0': 0.5 - 0.125, '<1,0': 0.4 - 0.125}   # limite do p95 [m]
SALTO = 0.30


def rumo_modelo(run, Q):
    # rumo e posicao pelo esterco comandado (atraso 0,33 s, ganho 0,8, entre-eixos 0,36), imagem 0,2 s mais velha que o carimbo
    car = np.genfromtxt(ROXO / run / 'car.csv', delimiter=',', names=True)
    lat = np.genfromtxt(ROXO / run / 'lateral.csv', delimiter=',', names=True)
    t, L = lat['t'], 0.36
    dt = np.diff(t, prepend=t[0])
    v = np.maximum(np.interp(t, car['t'], car['v']), 0)
    th = np.cumsum(0.8 * v / L * np.tan(np.interp(t - 0.33, t, lat['st'])) * dt)
    pose = (th, np.cumsum(v * np.cos(th) * dt) + L * np.cos(th), np.cumsum(v * np.sin(th) * dt) + L * np.sin(th))
    Q = Q.copy()
    for j, a in enumerate(pose):
        Q[:, 1 + j] = np.interp(Q[:, 0] - 0.2, t, a)
    return Q


def carrega(run, forca_modelo=False):
    car = np.genfromtxt(ROXO / run / 'car.csv', delimiter=',', names=True)
    sem_giro = bool(np.isnan(car['w_imu']).all())
    cache = AQUI / 'rotulos' / f'det_{run}.npz'
    if not cache.exists():
        raise SystemExit(f'falta o cache {cache} (gabarito.py {run})')
    original = G.coleta
    if sem_giro or forca_modelo:
        d = original(run)
        d = dict(quadros=rumo_modelo(run, d['quadros']), det=d['det'])
        G.coleta = lambda *a, **k: d
    try:
        g = G.constroi(run)
    finally:
        G.coleta = original
    g['sem_giro'] = sem_giro
    return g


def prepara(g):
    # arco do trajeto por quadro e as janelas de virada em arco (a referencia nao atravessa a virada)
    g['s'] = G.trajeto(g['Q'])[0]
    t = g['Q'][:, 0]
    g['viradas'] = [(np.interp(a, t, g['s']), np.interp(b, t, g['s'])) for a, b in g['ignorar']]


def validos(g):
    Q = g['Q']
    usa = Q[:, 7] > 0.15
    for a, b in g['ignorar']:
        usa &= ~((Q[:, 0] >= a) & (Q[:, 0] <= b))
    return usa


def referencia(g, i):
    # meio do gabarito no carro, de s-1 a s+4 (NaN onde falta uma fileira), e o arco de cada ponto
    s, grade = g['s'][i], g['grade']
    k = (grade >= s - 1.0) & (grade <= s + 4.0)
    for sa, sb in g['viradas']:
        if s < sa:
            k &= grade < sa
        elif s > sb:
            k &= grade > sb
    x, y = G.no_carro(g['Q'][i, 1:4], g['centro'][k, 0], g['centro'][k, 1])
    return np.column_stack([x, y]), grade[k], np.flatnonzero(k)


def distancia_ao_meio(q, centro):
    # (distancia de q ao trecho finito mais perto, se o ponto mais perto e a PONTA de um trecho = referencia nao existe ali)
    a, v = centro[:-1], np.diff(centro, axis=0)
    ok = np.isfinite(a).all(1) & np.isfinite(v).all(1)
    if not ok.any():
        return np.nan, True
    with np.errstate(invalid='ignore'):
        t = ((q - a) * v).sum(1) / np.maximum((v * v).sum(1), 1e-12)
        d = np.hypot(*(q - a - np.clip(t, 0, 1)[:, None] * v).T)
    d[~ok] = np.inf
    i = int(np.argmin(d))
    antes, depois = i > 0 and ok[i - 1], i + 1 < len(ok) and ok[i + 1]
    return float(d[i]), bool((t[i] < -1e-6 and not antes) or (t[i] > 1 + 1e-6 and not depois))


def no_arco(pts, L):
    # ponto do caminho a L m de arco a frente da projecao do eixo, ou None (caminho nao chega)
    if pts is None or len(pts) < 2:
        return None
    s0 = C.projeta(pts)[0]
    if C.arco(pts)[-1] - s0 < L - 1e-9:
        return None
    return C.ponto(pts, s0 + L)


def mede(g, caminhos):
    # caminhos[metodo][i] = polilinha no carro ou None. Devolve por L: faixa (-1 fora da base, 0 >=1 m, 1 <1 m) e, por metodo, tem / erro / descartado
    n, usa = len(g['Q']), validos(g)
    out = {}
    for L in DIST:
        faixa = np.full(n, -1)
        R = {m: dict(tem=np.zeros(n, bool), err=np.full(n, np.nan), ponta=np.full(n, np.nan)) for m in caminhos}
        for i in np.flatnonzero(usa):
            ref, arcos, idx = referencia(g, i)
            alvo = g['s'][i] + L
            perto = np.abs(arcos - alvo) <= 0.2 + 1e-9
            if perto.sum() < 4 or not np.isfinite(ref[perto]).all():
                continue
            w = g['larg'][idx[np.argmin(np.abs(arcos - alvo))]]
            faixa[i] = 0 if w >= 1.0 else 1
            for m, c in caminhos.items():
                q = no_arco(c[i], L)
                if q is None:
                    continue
                R[m]['tem'][i] = True
                d, ponta = distancia_ao_meio(q, ref)
                R[m]['ponta' if ponta else 'err'][i] = d
        out[L] = dict(faixa=faixa, m=R)
    return out


def apaga(g, sem_cor, espaca):
    D = g['D']
    fica = np.ones(len(D), bool)
    if sem_cor:
        fica &= (D[:, 3] > 0.5) != (sem_cor == 'verde')
    if espaca:
        # por cor, em ordem de arco: sai o cone cuja falta deixa vao de no maximo `espaca` entre o anterior mantido e o seguinte
        fora = []
        for cor in (True, False):
            r = sorted((c for c in g['cones'] if c['verde'] == cor), key=lambda c: c['s'])
            ant = r[0] if r else None
            for c, prox in zip(r[1:-1], r[2:]):
                if np.hypot(prox['x'] - ant['x'], prox['y'] - ant['y']) <= espaca:
                    fora.append((c['x'], c['y']))
                else:
                    ant = c
        if fora:
            X, Y = G.mundo(g['Q'][D[:, 0].astype(int), 1:4], D[:, 1], D[:, 2])
            f = np.array(fora)
            fica &= np.hypot(X[:, None] - f[None, :, 0], Y[:, None] - f[None, :, 1]).min(1) >= 0.3
        print(f'  --espaca: {len(fora)} de {len(g["cones"])} cones do gabarito apagados, {100 * (~fica).mean():.0f}% das deteccoes removidas')
    return D[fica]


def roda_novo(g, D, p):
    # Planejador e Condutor na mesma pose e no tempo do quadro. Devolve o caminho que o Condutor usou (no carro) e o estado por quadro
    Q = g['Q']
    n = len(Q)
    pl, cd = C.Planejador(p), C.Condutor(p)
    cam, estado, comp, kmax, rel = [None] * n, np.zeros(n, int), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    quadro = D[:, 0].astype(int)
    for i in range(n):
        t, pose = Q[i, 0], tuple(Q[i, 1:4])
        if i and any(Q[i - 1, 0] <= b < t for _, b in g['ignorar']):
            pl.reinicia()
            cd.reinicia()
        d = D[quadro == i]
        res = pl.quadro(d[:, 1], d[:, 2], d[:, 3] > 0.5, pose, t)
        ant = None if cd.guardado is None else C.para_carro(pose, cd.guardado)
        lei = cd.ciclo(res, pose, Q[i, 7], t)
        estado[i] = lei.estado
        if lei.estado:
            if lei.estado == 2:
                usado = ant
            else:
                usado = C.para_carro(pose, res.pts)
                s, resto = C._resto(usado)
                if resto > 1e-6 and C._comeca_a_frente(usado, s):
                    usado = C._liga(usado, ant, C.para_carro(pose, res.cones), p)[0]
            assert abs(C.projeta(usado)[1] - lei.e) < 1e-9, ('caminho reconstruido difere do que o Condutor usou', t)
            cam[i], comp[i] = usado, lei.L
            kmax[i] = np.max(np.abs(C.curvatura(usado, C.arco(usado))))
        m = pl.mapa
        c = C.para_carro(pose, m[:, :2])
        k = (c[:, 0] > -1.0) & (c[:, 0] < 2.0)   # que cor esta a esquerda, pelos rotulos perto do carro: +1 verde, -1 a outra, 0 sem rotulo
        rel[i] = np.sign(np.sum(m[k, C.LADO] * np.where(m[k, C.VERDE] > 0.5, 1, -1)))
    return cam, dict(estado=estado, L=comp, kmax=kmax, rel=rel)


def cam_atual(g):
    x = np.arange(0.0, 2.5 + 1e-9, 0.05)
    return [None if not np.isfinite(e) else np.column_stack([x, e + x * np.tan(psi) + c * x * x]) for e, psi, c in g['Q'][:, 4:7]]


def saltos(g, cam, L=1.2):
    # distancia (no mundo) do ponto a L m do caminho deste quadro ate o caminho do quadro anterior: o caminho mudou de lugar no mesmo arco
    Q, usa, out = g['Q'], validos(g), []
    for i in range(1, len(Q)):
        q = no_arco(cam[i], L) if usa[i] and usa[i - 1] and Q[i, 0] - Q[i - 1, 0] < 0.25 else None
        if q is None or cam[i - 1] is None:
            continue
        w = C.para_mundo(tuple(Q[i, 1:4]), q[:1], q[1:])[0]
        ant = C.para_mundo(tuple(Q[i - 1, 1:4]), cam[i - 1][:, 0], cam[i - 1][:, 1])
        s, d = C.projeta(ant, w)
        if 1e-6 < s < C.arco(ant)[-1] - 1e-6:
            out.append(abs(d))
    return out


def tabela(nome, runs, dados, comparar):
    metodos = ['atual', 'novo', 'reto'] if comparar else ['novo']
    print(f'\n=== {nome}: {" ".join(r[9:] for r in runs)} ===')
    print('metodo | L [m] | largura | quadros | cobertura | n erro | mediana | p95 [cm] | limite | p95<limite | cobertura>=atual | descartados na ponta (> limite)')
    for L in DIST:
        faixa = np.concatenate([dados[r]['med'][L]['faixa'] for r in runs])
        cat = lambda m, c: np.concatenate([dados[r]['med'][L]['m'][m][c] for r in runs])
        for k, (rot, lim) in enumerate(list(FAIXAS.items()) + [('todas', None)]):
            base = faixa == k if lim is not None else faixa >= 0
            if not base.sum():
                continue
            comum = base.copy()
            if comparar:
                comum &= np.isfinite(cat('atual', 'err')) & np.isfinite(cat('novo', 'err'))
            for m in metodos:
                err, ponta = cat(m, 'err'), cat(m, 'ponta')[base]
                e = 100 * err[comum & np.isfinite(err)]
                cob = cat(m, 'tem')[base].mean()
                med, p95 = (np.median(e), np.percentile(e, 95)) if len(e) else (np.nan, np.nan)
                passa = '-' if lim is None or not len(e) else ('PASSA' if p95 < 100 * lim else 'REPROVA')
                a1b = '-' if not comparar or m != 'novo' else ('PASSA' if cob >= cat('atual', 'tem')[base].mean() else 'REPROVA')
                np_ = np.isfinite(ponta)
                print(f'{m:6s} | {L:.1f}   | {rot:7s} | {base.sum():5d}   | {100 * cob:5.0f}%    | {len(e):5d}  | {med:5.1f}   | {p95:5.1f}    | '
                      f'{"-" if lim is None else f"{100 * lim:.1f}":6s} | {passa:10s} | {a1b:16s} | {np_.sum()} ({0 if lim is None else (ponta[np_] > lim).sum()})')
        if comparar:   # o novo tambem onde o atual nao tem caminho
            e = 100 * cat('novo', 'err')[faixa >= 0]
            e = e[np.isfinite(e)]
            if len(e):
                print(f'       novo a {L:.1f} m em TODOS os quadros em que tem caminho: n {len(e)}, mediana {np.median(e):.1f}, p95 {np.percentile(e, 95):.1f} cm')
    junta = lambda f: np.concatenate([f(dados[r]) for r in runs])
    est = junta(lambda d: d['extra']['estado'][d['usa']])
    L_ = junta(lambda d: d['extra']['L'][d['usa']])
    L_ = L_[np.isfinite(L_)]
    dL = junta(lambda d: np.abs(np.diff(np.where(d['usa'], d['extra']['L'], np.nan))))
    dL = dL[np.isfinite(dL)]
    km = junta(lambda d: d['extra']['kmax'][d['usa']])
    km = km[np.isfinite(km)]
    trocas = [dados[r]['trocas'] for r in runs]
    print(f'extras (quadros com v > 0,15 fora das viradas: {len(est)}):')
    print(f'  novo: sem caminho {100 * np.mean(est == 0):.1f}% | do quadro anterior (guardado) {100 * np.mean(est == 2):.1f}% | novo {100 * np.mean(est == 1):.1f}%'
          + (f' || atual sem medida no quadro {100 * np.mean(junta(lambda d: np.array([c is None for c in d["cam"]["atual"]])[d["usa"]])):.1f}%' if comparar else ''))
    if len(L_):
        print(f'  comprimento confiavel [m]: mediana {np.median(L_):.2f} (p10 {np.percentile(L_, 10):.2f}, p90 {np.percentile(L_, 90):.2f}) | |variacao entre quadros| mediana '
              f'{np.median(dL):.2f}, p90 {np.percentile(dL, 90):.2f} | curvatura maxima por quadro [1/m]: mediana {np.median(km):.2f}, p95 {np.percentile(km, 95):.2f}, '
              f'acima de 1/R_MIN em {100 * np.mean(km > 1 / C.P["R_MIN"] + 1e-6):.0f}%')
    print(f'  trocas de lado (cor a esquerda muda): {sum(trocas)} ({" ".join(str(x) for x in trocas)} por corrida)')
    for m in metodos[:2]:
        j = np.array(sum((dados[r]['saltos'][m] for r in runs), []))
        if len(j):
            print(f'  salto entre quadros no mesmo arco (1,2 m), {m}: mediana {100 * np.median(j):.1f} cm, p95 {100 * np.percentile(j, 95):.1f} cm, > 30 cm {100 * np.mean(j > SALTO):.1f}% (n {len(j)})')


def piores(runs, dados, n=6):
    cand = []
    for r in runs:
        d = dados[r]
        E = np.array([np.nan_to_num(d['med'][L]['m']['novo']['err'], nan=-1) for L in DIST])
        cand += [(E[:, i].max(), r, d['t'][i], E[0, i], E[1, i], d['extra']['estado'][i]) for i in np.flatnonzero(E.max(0) > 0)]
    sel = []
    for c in sorted(cand, reverse=True):
        if all(c[1] != o[1] or abs(c[2] - o[2]) > 2.0 for o in sel):
            sel.append(c)
        if len(sel) == n:
            break
    print('\npiores erros do novo (um por episodio de 2 s):')
    for _, r, t, a, b, est in sel:
        print(f'  {r[9:]} t = {t:5.2f} s | a 0,6 m {100 * a:4.0f} cm | a 1,2 m {100 * b:4.0f} cm | estado {est}   (-100 = sem valor)')
    trechos = []
    for r in runs:
        d = dados[r]
        ruim = d['usa'] & (d['extra']['estado'] == 0)
        ini = None
        for i, x in enumerate(np.append(ruim, False)):
            if x and ini is None:
                ini = i
            elif not x and ini is not None:
                trechos.append((d['t'][i - 1] - d['t'][ini], r, d['t'][ini], d['t'][i - 1], i - ini))
                ini = None
    print('maiores trechos andando sem caminho (novo):')
    for dur, r, a, b, q in sorted(trechos, reverse=True)[:n]:
        print(f'  {r[9:]} t = {a:5.2f} a {b:5.2f} s ({dur:.2f} s, {q} quadros)')


def avalia(a):
    p = dict(C.P, K_FEIXE=a.k)
    comparar = not (a.sem_cor or a.espaca)
    print(f'K_FEIXE {a.k} | sem cor: {a.sem_cor} | espaca: {a.espaca} | rumo pelo modelo em todas: {a.rumo_modelo} | pesos padrao')
    dados = {}
    for run in a.corridas or CORRIDAS:
        g = carrega(run, a.rumo_modelo)
        prepara(g)
        cam, extra = roda_novo(g, apaga(g, a.sem_cor, a.espaca), p)
        cams = dict(novo=cam)
        if comparar:
            x = np.column_stack([np.arange(0.0, 2.5, 0.05), np.zeros(50)])
            cams.update(atual=cam_atual(g), reto=[x] * len(cam))
        usa = validos(g)
        rel = extra['rel'].copy()
        trocas, ant = 0, 0
        for i in range(len(rel)):
            if i and any(g['Q'][i - 1, 0] <= b < g['Q'][i, 0] for _, b in g['ignorar']):
                ant = 0
            if usa[i] and rel[i]:
                trocas += int(ant != 0 and rel[i] != ant)
                ant = rel[i]
        dados[run] = dict(med=mede(g, cams), extra=extra, usa=usa, cam=cams, t=g['Q'][:, 0], trocas=trocas,
                          saltos={m: saltos(g, c) for m, c in cams.items()}, sem_giro=g['sem_giro'], g=g)
    com = [r for r, d in dados.items() if not d['sem_giro']]
    sem = [r for r, d in dados.items() if d['sem_giro']]
    if com:
        tabela('COM giroscopio' + (' (rumo trocado pelo modelo)' if a.rumo_modelo else ' (as unicas que julgam o metodo)'), com, dados, comparar)
    if sem:
        tabela('SEM giroscopio, rumo refeito pelo esterco (SO INFORMATIVO; o atual rodou com rumo 0)', sem, dados, comparar)
    for runs, nome in ((com, 'com giro'), (sem, 'sem giro')):
        if runs:
            print(f'\n[{nome}]', end='')
            piores(runs, dados)
    return dados


def teste():
    # gabarito sintetico (reta + arco) com uma lacuna de NaN no meio
    s = np.arange(0.0, 12.0, 0.1)
    R = 2.0
    th = np.where(s < 5, 0.0, (s - 5) / R)
    cx = np.where(s < 5, s, 5 + R * np.sin(th))
    cy = np.where(s < 5, 0.0, R * (1 - np.cos(th)))
    centro = np.column_stack([cx, cy])
    com_nan = centro.copy()
    com_nan[(s > 4.0) & (s < 4.8)] = np.nan
    Q = np.column_stack([s, th, cx, cy, np.zeros((len(s), 3)), np.ones(len(s))])[:90]
    g = dict(Q=Q, grade=s, centro=com_nan, larg=np.where(s < 6, 1.2, 0.9), ignorar=[])
    prepara(g)
    normal = np.column_stack([-np.sin(th), np.cos(th)])
    caminhos = {}
    for nome, desl in (('meio', 0.0), ('desl', 0.10)):
        caminhos[nome] = []
        for i in range(len(Q)):
            q = (centro + desl * normal)[max(i - 5, 0):i + 30]
            caminhos[nome].append(np.column_stack(G.no_carro(Q[i, 1:4], q[:, 0], q[:, 1])))
    out = mede(g, caminhos)
    for L in DIST:
        base = out[L]['faixa'] >= 0
        assert 40 < base.sum() < len(Q) and set(out[L]['faixa'][base]) == {0, 1}, base.sum()
        assert not base[int(round((4.4 - L) / 0.1))], 'quadro que olha para dentro da lacuna entrou na base'
        for nome in caminhos:
            r = out[L]['m'][nome]
            assert r['tem'][base].all() and np.isfinite(r['err'][base]).all(), (L, nome, np.flatnonzero(base & ~np.isfinite(r['err'])))
        assert out[L]['m']['meio']['err'][base].max() < 0.01
        assert abs(np.median(out[L]['m']['desl']['err'][base]) - 0.10) < 0.01
    linha = np.array([[0.0, 0], [1, 0], [np.nan, np.nan], [3, 0], [4, 0]])
    assert distancia_ao_meio(np.array([1.5, 0.1]), linha)[1] and distancia_ao_meio(np.array([2.8, 0.1]), linha)[1]   # dentro da lacuna: ponta
    assert distancia_ao_meio(np.array([0.5, 0.2]), linha) == (0.2, False)
    assert no_arco(np.array([[0.0, 0], [1, 0]]), 1.2) is None
    print(f'teste ok: base {[int((out[L]["faixa"] >= 0).sum()) for L in DIST]} quadros; meio: erro max {100 * max(np.nanmax(out[L]["m"]["meio"]["err"]) for L in DIST):.2f} cm; '
          f'deslocado 10 cm: mediana {[round(float(100 * np.nanmedian(out[L]["m"]["desl"]["err"])), 2) for L in DIST]} cm')


def argumentos(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('corridas', nargs='*')
    ap.add_argument('--teste', action='store_true')
    ap.add_argument('--k', type=int, default=C.P['K_FEIXE'])
    ap.add_argument('--sem-cor', choices=('verde', 'outra'))
    ap.add_argument('--espaca', type=float)
    ap.add_argument('--rumo-modelo', action='store_true')
    return ap.parse_args(argv)


if __name__ == '__main__':
    a = argumentos()
    teste() if a.teste else avalia(a)
