# -*- coding: utf-8 -*-
"""Variantes do ajuste do corredor para a LEITURA EM CURVA, sobre cones ja detectados (cache): leitura_estatica.py leva 3 min por variante porque renderiza e detecta
a cada quadro; aqui as deteccoes (x, y, verde no eixo dianteiro) e a verdade ficam em rotulos/leitura_cache.pkl e cada variante roda em segundos.
Mesmas cenas e metrica de leitura_estatica.py (leitura crua, sem previsao, sem EKF, sem mapa).
Rodar de veiculo_real/analise:  python leitura_local.py [refaz]"""
import pickle
import sys
from pathlib import Path

import numpy as np

import leitura_estatica as L
import sim_curva_mapa as S

CACHE = Path(__file__).resolve().parent / 'rotulos' / 'leitura_cache.pkl'


def gera_cache():
    m = S.carrega_main({'mapa': False, 'fuzzy': False})
    rng = np.random.default_rng(0)
    out = []
    for mundo in L.MUNDOS:
        for mu, s, xf, yf, th in L.amostras(mundo):
            m._estado.clear()
            m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
            img = L.TC.renderiza(mu.cones, xf, yf, th, rng=rng)
            cones = m.detecta_cones(img)
            x, y, verde = m._cones_no_chao(cones)
            ev, pv, sv = mu.verdade(xf, yf, th)
            trans = min(abs(s - 4.0), abs(s - (4.0 + np.pi / 2 * L.MUNDOS[mundo]['R']))) < 2.0
            out.append(dict(mundo=mundo, s=s, trans=trans, x=x, y=y, verde=verde, ev=ev, pv=pv))
    pickle.dump(out, open(CACHE, 'wb'))
    return out


def mapa_ideal(x_min=-0.6, sigma=0.02, semente=1):
    """O que o MAPA entregaria com memoria perfeita: todos os cones da cena de x_min a X_MAX_CONES no eixo dianteiro, posicao + ruido gaussiano (sigma, m).
    Nao testa a deteccao nem o casamento do mapa; testa so se o AJUSTE le bem quando os cones de perto (que a camera nao ve) existem."""
    rng = np.random.default_rng(semente)
    out = []
    for mundo in L.MUNDOS:
        for mu, s, xf, yf, th in L.amostras(mundo):
            c = np.array([[X, Y] for _, X, Y in mu.cones])
            verde = np.array([cor == 'verde' for cor, _, _ in mu.cones])
            dx, dy = np.cos(th) * (c[:, 0] - xf) + np.sin(th) * (c[:, 1] - yf), -np.sin(th) * (c[:, 0] - xf) + np.cos(th) * (c[:, 1] - yf)
            k = (dx > x_min) & (dx < 5.0)
            ev, pv, sv = mu.verdade(xf, yf, th)
            trans = min(abs(s - 4.0), abs(s - (4.0 + np.pi / 2 * L.MUNDOS[mundo]['R']))) < 2.0
            out.append(dict(mundo=mundo, s=s, trans=trans, x=dx[k] + rng.normal(0, sigma, k.sum()), y=dy[k] + rng.normal(0, sigma, k.sum()), verde=verde[k], ev=ev, pv=pv))
    return out


def carrega():
    return pickle.load(open(CACHE, 'rb')) if CACHE.exists() and 'refaz' not in sys.argv else gera_cache()


def avalia(nome, amostras, patch=None, detalhe=False, **consts):
    m = S.carrega_main({'mapa': False, 'fuzzy': False})
    for k, v in consts.items():
        setattr(m, k, v)
    if patch is not None:
        patch(m)
    linhas = []
    for a in amostras:
        m._estado.clear()
        m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
        z = m._corredor_dos_cones(a['x'], a['y'], a['verde'], None, [])
        linhas.append((a, z is not None, np.nan if z is None else z[0] - a['ev'], np.nan if z is None else (z[1] - a['pv'] + np.pi) % (2 * np.pi) - np.pi))
    ok = [l for l in linhas if l[1]]
    f = lambda sel: (np.sqrt(np.mean([l[2] ** 2 for l in sel])) * 100, np.degrees(np.sqrt(np.mean([l[3] ** 2 for l in sel]))), max(abs(l[2]) for l in sel) * 100)
    tr, nt = [l for l in ok if l[0]['trans']], [l for l in ok if not l[0]['trans']]
    a, b, c = f(ok), f(tr), f(nt)
    print(f"{nome:46s} lidos {100 * len(ok) / len(linhas):3.0f}% | tudo: e {a[0]:5.1f} cm  psi {a[1]:5.1f} gr  (max e {a[2]:3.0f}) | transicoes: e {b[0]:5.1f}  psi {b[1]:5.1f} | interior: e {c[0]:5.1f}  psi {c[1]:5.1f}", flush=True)
    if detalhe:
        for mundo in L.MUNDOS:
            sel = [l for l in ok if l[0]['mundo'] == mundo]
            print(f"     {mundo:9s} e {np.sqrt(np.mean([l[2] ** 2 for l in sel])) * 100:5.1f} cm psi {np.degrees(np.sqrt(np.mean([l[3] ** 2 for l in sel]))):5.1f} gr")
    return linhas


if __name__ == '__main__':
    am = carrega()
    print(len(am), 'amostras')
    avalia('camera, main.py (disco)', am, detalhe=True)
    ln = avalia('mapa ideal, main.py (disco)', mapa_ideal(), detalhe=True)
    e, psi = np.array([[l[2], l[3]] for l in ln if l[1]]).T
    assert len(e) >= 0.99 * len(ln) and np.sqrt(np.mean(e ** 2)) < 0.03 and np.degrees(np.sqrt(np.mean(psi ** 2))) < 4.0, 'leitura em arco com o mapa ideal piorou (centro das fileiras concentricas?)'
    print('OK')
