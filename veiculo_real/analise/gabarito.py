# -*- coding: utf-8 -*-
"""GABARITO APROXIMADO de uma corrida de cones: onde os cones e o meio do corredor estavam, usando a corrida INTEIRA fora de tempo real.
So deteccoes PROXIMAS (x < X_PERTO), postas no referencial do odometro (giroscopio + encoder) e agrupadas por cor. NAO e verdade de campo:
usa o mesmo detector, a mesma homografia e a mesma odometria do carro (erro de calibracao e cone que o detector nunca ve passam batido).

Rodar de veiculo_real/analise:
  python gabarito.py 20261030_044903 [mais corridas]     (--refaz relê o video)      python gabarito.py --teste
Grava rotulos/det_<corrida>.npz (deteccoes e medidas por quadro), rotulos/gabarito_<corrida>.json e figuras_chaves/gab_<corrida>.png.
CORRECAO A MAO: crie rotulos/gabarito_edicoes_<corrida>.json com o que precisar e rode de novo:
  {"apagar": [12, 15], "trocar_cor": [7], "adicionar": [[x, y, "verde", t]], "ignorar_t": [[10.0, 19.0]]}
(numeros = os da figura; t = instante em que o carro passa por ali; ignorar_t = trechos fora da avaliacao, ex.: carro na mao)"""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
X_PERTO = 2.0      # m -- cones do gabarito saem das deteccoes mais perto que isto...
X_LONGE = 3.5      # m -- ...e so onde nao ha nenhum assim, das ate aqui (menos precisos, MIN_OBS_LONGE; vazados na figura)
MIN_OBS_LONGE = 5
RAIO = 0.30        # m -- deteccao a menos disto de um grupo da mesma cor entra nele
T_SOLTA = 4.0      # s -- grupo sem observacao ha mais que isto fecha (deriva do odometro, volta na pista)
MIN_OBS = 3        # observacoes minimas para ser um cone
VAO_MAX = 2.0      # m de trajeto -- fileira so e interpolada entre cones mais proximos que isto
LARGURA = (0.4, 2.8)   # m -- o corredor pode ter de 0,5 a 2,5 m, variando inclusive nas curvas (requisito de 30/11), com folga para o erro dos cones
PASSO = 0.1        # m de trajeto entre pontos do meio


def coleta(run, refaz=False):
    # por quadro: t, pose de captura (th, x, y), medida (e, psi, c) do main.py do disco ou nan, v; por deteccao: quadro, x, y (no carro), verde
    cache = AQUI / 'rotulos' / f'det_{run}.npz'
    if cache.exists() and not refaz:
        return dict(np.load(cache))
    import replay_mapa as R
    Q, D = [], []
    car = np.genfromtxt(R.C.ROXO / run / 'car.csv', delimiter=',', names=True)

    def gancho(m, img, t, medida):
        pose = m._pose_em(t - m.MAPA_ATRASO_CAMERA)
        if pose is None:
            return
        x, y, verde = m._cones_no_chao(m._estado['desenho_cones'][0])
        D.extend((len(Q), a, b, c) for a, b, c in zip(x, y, verde))
        Q.append((t, *pose, *(medida if medida is not None else (np.nan,) * 3), np.interp(t, car['t'], car['v'])))

    R.roda(run, True, gancho=gancho, PSI_MAX_CONES=np.deg2rad(40.0))
    dados = dict(quadros=np.array(Q, float), det=np.array(D, float).reshape(-1, 4))
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, **dados)
    return dados


def mundo(pose, x, y):
    th, xf, yf = pose[..., 0], pose[..., 1], pose[..., 2]
    return xf + np.cos(th) * x - np.sin(th) * y, yf + np.sin(th) * x + np.cos(th) * y


def no_carro(pose, X, Y):
    th, xf, yf = pose
    dx, dy = X - xf, Y - yf
    return np.cos(th) * dx + np.sin(th) * dy, -np.sin(th) * dx + np.cos(th) * dy


def agrupa(Q, D, x_min=0.0, x_max=X_PERTO, min_obs=MIN_OBS):
    # cones = lista de dicts: x, y (mundo), verde, n, t0, t1, esp (espalhamento rms das observacoes, m)
    k = (D[:, 1] >= x_min) & (D[:, 1] < x_max)
    i = D[k, 0].astype(int)
    X, Y = mundo(Q[i, 1:4], D[k, 1], D[k, 2])
    t, w, verde = Q[i, 0], 1.0 / np.maximum(D[k, 1], 0.5) ** 2, D[k, 3] > 0.5
    abertos, todos = [], []
    for j in np.argsort(t, kind='stable'):
        abertos = [g for g in abertos if t[j] - g['t1'] <= T_SOLTA]
        perto = [(np.hypot(X[j] - g['x'], Y[j] - g['y']), n) for n, g in enumerate(abertos) if g['verde'] == verde[j]]
        if perto and min(perto)[0] < RAIO:
            g = abertos[min(perto)[1]]
        else:
            g = dict(verde=bool(verde[j]), obs=[], t0=t[j], t1=t[j], x=X[j], y=Y[j])
            abertos.append(g)
            todos.append(g)
        g['obs'].append((X[j], Y[j], w[j]))
        o = np.array(g['obs'])
        g['x'], g['y'], g['t1'] = *(o[:, :2] * o[:, 2:]).sum(0) / o[:, 2].sum(), t[j]
    cones = []
    for g in todos:
        o = np.array(g['obs'])
        if len(o) >= min_obs:
            esp = float(np.sqrt(np.mean((o[:, 0] - g['x']) ** 2 + (o[:, 1] - g['y']) ** 2)))
            cones.append(dict(x=float(g['x']), y=float(g['y']), verde=g['verde'], n=len(o), t0=float(g['t0']), t1=float(g['t1']), esp=esp))
    return cones


def completa(cones, longe):
    # cones de longe so entram onde nao ha cone de perto da mesma cor a menos de 0,5 m
    novos = [dict(c, longe=True) for c in longe if all(c['verde'] != p['verde'] or np.hypot(c['x'] - p['x'], c['y'] - p['y']) > 0.5 for p in cones)]
    return cones + novos


def trajeto(Q):
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(Q[:, 2]), np.diff(Q[:, 3])))])
    return s, Q[:, 0]


def meio(Q, cones):
    # s de cada cone = arco do trajeto no ponto mais perto dele, entre a 1a vista e 4 s depois da ultima. Fileira = cones de uma cor em ordem de s,
    # interpolada; o meio so existe onde as DUAS fileiras existem e a largura e plausivel (nenhuma suposicao de largura)
    s, t = trajeto(Q)
    for c in cones:
        j = np.flatnonzero((t >= c['t0'] - 0.5) & (t <= c['t1'] + 4.0))
        c['s'] = float(s[j[np.argmin(np.hypot(Q[j, 2] - c['x'], Q[j, 3] - c['y']))]])
    grade = np.arange(0.0, s[-1] + 4.0, PASSO)
    fil = []
    for cor in (True, False):
        r = sorted((c for c in cones if c['verde'] == cor), key=lambda c: c['s'])
        p = np.full((len(grade), 2), np.nan)
        for a, b in zip(r[:-1], r[1:]):
            if 0 < b['s'] - a['s'] <= VAO_MAX and np.hypot(b['x'] - a['x'], b['y'] - a['y']) <= VAO_MAX:
                k = (grade >= a['s']) & (grade <= b['s'])
                f = (grade[k] - a['s']) / (b['s'] - a['s'])
                p[k] = np.outer(1 - f, (a['x'], a['y'])) + np.outer(f, (b['x'], b['y']))
        fil.append(p)
    larg = np.hypot(*(fil[0] - fil[1]).T)
    centro = (fil[0] + fil[1]) / 2.0
    centro[~((larg >= LARGURA[0]) & (larg <= LARGURA[1]))] = np.nan
    return grade, centro, fil, larg


def meio_de_uma(centro, fil, larg):
    # onde so ha UMA fileira: o meio e ela deslocada meia largura (a mediana desta corrida) para o lado onde a outra cor aparece nos trechos com as duas.
    # E uma SUPOSICAO (largura constante, a mesma que um metodo por fileira faria): avaliar separado. Devolve o meio completo
    duas = np.isfinite(centro[:, 0])
    if duas.sum() < 5:
        return centro.copy()
    w = np.median(larg[duas])
    cheio = centro.copy()
    for c in (0, 1):
        p, o = fil[c], fil[1 - c]
        t = np.full_like(p, np.nan)
        t[1:-1] = p[2:] - p[:-2]
        n = np.column_stack([-t[:, 1], t[:, 0]]) / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        sinal = np.sign(np.sum(n * (o - p), axis=1))   # em que lado desta fileira esta a outra, onde ha as duas
        ref = np.flatnonzero(duas & np.isfinite(sinal))
        so = np.flatnonzero(np.isfinite(n[:, 0]) & ~np.isfinite(o[:, 0]) & ~np.isfinite(cheio[:, 0]))
        if len(ref):   # o lado de cada cor MUDA ao longo da pista: vale o do trecho com as duas mais perto em s
            perto = ref[np.argmin(np.abs(so[:, None] - ref[None, :]), axis=1)]
            cheio[so] = p[so] + sinal[perto, None] * n[so] * w / 2.0
    return cheio


def y_do_gabarito(Q, i, grade, centro, L):
    # y [m] do meio do corredor a L m a frente do eixo dianteiro, no referencial do carro no quadro i; nan se o gabarito nao existe ali
    s = trajeto(Q)[0][i]
    k = (grade >= s - 1.0) & (grade <= s + 4.0)
    x, y = no_carro(Q[i, 1:4], centro[k, 0], centro[k, 1])
    cruza = np.flatnonzero((x[:-1] <= L) & (x[1:] > L) & np.isfinite(y[:-1]) & np.isfinite(y[1:]) & (np.abs(y[:-1]) < 2.0))
    if not len(cruza):
        return np.nan
    j = cruza[np.argmin(np.abs(grade[k][cruza] - (s + L)))]
    return float(y[j] + (L - x[j]) / (x[j + 1] - x[j]) * (y[j + 1] - y[j]))


def constroi(run, refaz=False):
    d = coleta(run, refaz)
    Q, D = d['quadros'], d['det']
    cones = completa(agrupa(Q, D), agrupa(Q, D, X_PERTO, X_LONGE, MIN_OBS_LONGE))
    for n, c in enumerate(cones):
        c['id'] = n
    arq = AQUI / 'rotulos' / f'gabarito_edicoes_{run}.json'
    ed = json.loads(arq.read_text(encoding='utf-8')) if arq.exists() else {}
    cones = [c for c in cones if c['id'] not in ed.get('apagar', [])]
    for c in cones:
        if c['id'] in ed.get('trocar_cor', []):
            c['verde'] = not c['verde']
    for x, y, cor, t in ed.get('adicionar', []):
        cones.append(dict(id=1000 + len(cones), x=x, y=y, verde=cor == 'verde', n=0, t0=t - 2.0, t1=t, esp=0.0))
    grade, centro, fil, larg = meio(Q, cones)
    return dict(Q=Q, D=D, cones=cones, grade=grade, centro=centro, cheio=meio_de_uma(centro, fil, larg), fil=fil, larg=larg, ignorar=ed.get('ignorar_t', []))


def figura(run, g):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(18, 16), dpi=100)
    Q = g['Q']
    ax.plot(Q[:, 2], Q[:, 3], color='0.6', lw=1, label='trajeto do carro')
    for s in range(0, int(Q[-1, 0]) + 1, 2):
        i = int(np.argmin(np.abs(Q[:, 0] - s)))
        ax.plot(Q[i, 2], Q[i, 3], '.', color='0.4')
        if s % 4 == 0:
            ax.annotate(f'{s} s', (Q[i, 2], Q[i, 3]), fontsize=8, color='0.4')
    for cor, p in zip(('green', 'red'), g['fil']):
        ax.plot(p[:, 0], p[:, 1], color=cor, lw=1, alpha=0.6)
    ax.plot(g['cheio'][:, 0], g['cheio'][:, 1], color='orange', lw=2, label='meio suposto de UMA fileira (largura constante)')
    ax.plot(g['centro'][:, 0], g['centro'][:, 1], 'm', lw=2.5, label='meio medido com as DUAS fileiras')
    for c in g['cones']:
        ax.plot(c['x'], c['y'], 'o', color='green' if c['verde'] else 'red', ms=6, fillstyle='none' if c.get('longe') else 'full')
        ax.annotate(str(c['id']), (c['x'], c['y']), fontsize=8, xytext=(3, 3), textcoords='offset points')
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.legend()
    w = g['larg'][np.isfinite(g['centro'][:, 0])]
    ax.set_title(f"{run}: gabarito de {len(g['cones'])} cones | espalhamento rms mediano {100 * np.median([c['esp'] for c in g['cones'] if c['n']]):.0f} cm | "
                 f"largura do corredor mediana {np.median(w) if len(w) else float('nan'):.2f} m (p10 {np.percentile(w, 10) if len(w) else 0:.2f}, p90 {np.percentile(w, 90) if len(w) else 0:.2f})")
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / f'gab_{run[9:]}.png')
    plt.close(fig)


def vies_por_distancia(g):
    # a mesma deteccao vista de longe cai antes ou depois do cone do gabarito? (erro ao longo do eixo do carro, + = mais longe que o gabarito)
    Q, D = g['Q'], g['D']
    P = np.array([(c['x'], c['y'], c['verde'], c['t0'], c['t1']) for c in g['cones'] if not c.get('longe')], float)   # so cones medidos de perto
    out = []
    for q, x, y, v in D:
        i = int(q)
        k = np.flatnonzero((P[:, 2] == v) & (P[:, 3] - 4.0 <= Q[i, 0]) & (P[:, 4] + 0.5 >= Q[i, 0]))
        if not len(k):
            continue
        cx, cy = no_carro(Q[i, 1:4], P[k, 0], P[k, 1])
        d = np.hypot(cx - x, cy - y)
        j = np.argmin(d)
        if d[j] < 0.5:
            out.append((x, x - cx[j], y - cy[j]))
    return np.array(out, float).reshape(-1, 3)


def teste():
    # corredor sintetico (reta + arco), cones a cada 0,6 m, deteccoes com ruido crescendo com x^2: o gabarito tem de achar os cones e o meio
    rng = np.random.default_rng(1)
    s = np.arange(0.0, 12.0, 0.1)
    R = 3.0
    th = np.where(s < 5, 0.0, (s - 5) / R)
    cx = np.where(s < 5, s, 5 + R * np.sin(th))
    cy = np.where(s < 5, 0.0, R * (1 - np.cos(th)))
    Q = np.column_stack([s / 1.0, th, cx, cy, np.zeros((len(s), 3)), np.ones(len(s))])
    verdade = []
    for i in range(0, len(s), 6):
        for lado, verde in ((0.6, 1.0), (-0.6, 0.0)):
            verdade.append((cx[i] - lado * np.sin(th[i]), cy[i] + lado * np.cos(th[i]), verde))
    verdade = np.array(verdade)
    D = []
    for i in range(len(s)):
        x, y = no_carro(Q[i, 1:4], verdade[:, 0], verdade[:, 1])
        for j in np.flatnonzero((x > 0.75) & (x < 4.0) & (np.abs(np.arctan2(y, x)) < np.deg2rad(40))):
            D.append((i, x[j] + rng.normal(0, 0.01 * x[j] ** 2), y[j] + rng.normal(0, 0.01), verdade[j, 2]))
    cones = agrupa(Q, np.array(D))
    err = [min(np.hypot(c['x'] - v[0], c['y'] - v[1]) for v in verdade) for c in cones]
    assert np.median(err) < 0.04 and max(err) < 0.15, (np.median(err), max(err))
    grade, centro, _, larg = meio(Q, cones)
    ys = np.array([y_do_gabarito(Q, i, grade, centro, 1.0) for i in range(15, 80)])
    certo = np.array([y_do_gabarito(Q, i, s, np.column_stack([cx, cy]), 1.0) for i in range(15, 80)])
    dif = np.abs(ys - certo)
    assert np.isfinite(dif).mean() > 0.8 and np.nanmedian(dif) < 0.05, (np.isfinite(dif).mean(), np.nanmedian(dif))
    print(f'teste ok: {len(cones)} cones, erro mediano {100 * np.median(err):.1f} cm (max {100 * max(err):.1f}) | meio a 1 m: erro mediano {100 * np.nanmedian(dif):.1f} cm, '
          f'coberto {100 * np.isfinite(dif).mean():.0f}% | largura mediana {np.nanmedian(larg[np.isfinite(centro[:, 0])]):.2f} m (verdade 1,20)')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--teste' in sys.argv:
        teste()
    vies = []
    for run in args:
        g = constroi(run, '--refaz' in sys.argv)
        figura(run, g)
        vies.append(vies_por_distancia(g))
        resumo = {'corrida': run, 'cones': g['cones'], 'ignorar_t': g['ignorar']}
        (AQUI / 'rotulos' / f'gabarito_{run}.json').write_text(json.dumps(resumo, indent=1), encoding='utf-8')
        s = trajeto(g['Q'])[0][-1]
        w = g['larg'][np.isfinite(g['centro'][:, 0])]
        print(f"{run}: {len(g['cones'])} cones | trajeto {s:.1f} m | meio com 2 fileiras {100 * np.isfinite(g['centro'][:int(s / PASSO), 0]).mean():.0f}%, com 1 ou 2 {100 * np.isfinite(g['cheio'][:int(s / PASSO), 0]).mean():.0f}% | "
              f"espalhamento {100 * np.median([c['esp'] for c in g['cones'] if c['n']]):.0f} cm | largura {np.median(w):.2f} m (p10 {np.percentile(w, 10):.2f}, p90 {np.percentile(w, 90):.2f})")
    if vies:
        V = np.vstack(vies)
        print('deteccao menos gabarito, no eixo do carro (+ = a camera poe o cone mais LONGE):')
        for a, b in ((0.7, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.5), (3.5, 5.0)):
            k = (V[:, 0] >= a) & (V[:, 0] < b)
            if k.sum() > 20:
                print(f'  {a:.1f}-{b:.1f} m: n {k.sum():5d} | em x: mediana {100 * np.median(V[k, 1]):+4.0f} cm (p25 {100 * np.percentile(V[k, 1], 25):+4.0f}, p75 {100 * np.percentile(V[k, 1], 75):+4.0f}) | em y: mediana {100 * np.median(V[k, 2]):+3.0f} cm')
