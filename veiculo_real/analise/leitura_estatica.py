# -*- coding: utf-8 -*-
"""Erro da LEITURA do corredor (e, psi no eixo dianteiro) contra a verdade, quadro a quadro, SEM malha fechada e SEM ruido de pixel alem do da cena:
mundos do simulador (reta de 4 m + arco de 90 graus + reta), o carro posto em varias posicoes ao longo do caminho (com desvios lateral e de rumo), a imagem renderizada,
o mede_cones do main.py SEM previsao (leitura crua, o que o EKF recebe) e a diferenca para Mundo.verdade. Mostra onde o modelo do ajuste (parabola) erra.
Variantes do ajuste (monkeypatch): X_MAX_CONES, expoente do peso, quantidade de cones. Rodar de veiculo_real/analise:  python leitura_estatica.py"""
import sys

import numpy as np

import sim_curva_mapa as S
import testa_cones as TC

MUNDOS = {'R2.5 dir': dict(R=2.5, sentido=-1), 'R1.8 dir': dict(R=1.8, sentido=-1), 'R2.5 esq': dict(R=2.5, sentido=+1), 'R4 dir': dict(R=4.0, sentido=-1)}
DESV = [(0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, np.deg2rad(8)), (0.0, -np.deg2rad(8))]   # (deslocamento lateral m, rumo rad) em relacao ao centro


def amostras(mundo, passo=0.3):
    mu = S.Mundo(**MUNDOS[mundo])
    out = []
    for s in np.arange(0.5, mu.S_fim - 0.5, passo):
        i = int(round(s / 0.01))
        for d, dth in DESV:
            th = mu.TH[i] + dth
            xf, yf = mu.X[i] - d * np.sin(mu.TH[i]), mu.Y[i] + d * np.cos(mu.TH[i])
            out.append((mu, s, xf, yf, th))
    return out


def le(m, mu, xf, yf, th, rng):
    m._estado.clear()
    m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
    z = m.mede_cones(TC.renderiza(mu.cones, xf, yf, th, rng=rng), None)
    ev, pv, sv = mu.verdade(xf, yf, th)
    return z, ev, pv, sv


def avalia(nome, ajuste_fn=None, **consts):
    cfg = {'mapa': False, 'fuzzy': False}
    m = S.carrega_main(cfg)
    for k, v in consts.items():
        setattr(m, k, v)
    if ajuste_fn is not None:
        orig = m._ajusta_fileiras
        m._ajusta_fileiras = lambda *a, **k: ajuste_fn(m, orig, *a, **k)
    rng = np.random.default_rng(0)
    linhas = []
    for mundo in MUNDOS:
        for mu, s, xf, yf, th in amostras(mundo):
            z, ev, pv, sv = le(m, mu, xf, yf, th, rng)
            trans = min(abs(s - 4.0), abs(s - (4.0 + np.pi / 2 * MUNDOS[mundo]['R']))) < 2.0   # perto do inicio ou do fim do arco
            linhas.append((mundo, s, trans, z is not None, np.nan if z is None else z[0] - ev, np.nan if z is None else (z[1] - pv + np.pi) % (2 * np.pi) - np.pi))
    ok = [l for l in linhas if l[3]]
    f = lambda sel: (np.sqrt(np.mean([l[4] ** 2 for l in sel])) * 100, np.degrees(np.sqrt(np.mean([l[5] ** 2 for l in sel]))), max(abs(l[4]) for l in sel) * 100)
    tr, nt = [l for l in ok if l[2]], [l for l in ok if not l[2]]
    a, b, c = f(ok), f(tr), f(nt)
    print(f"{nome:46s} lidos {100 * len(ok) / len(linhas):3.0f}% | tudo: e {a[0]:5.1f} cm  psi {a[1]:5.1f} gr  (max e {a[2]:3.0f}) | transicoes: e {b[0]:5.1f}  psi {b[1]:5.1f} | retas/arco interior: e {c[0]:5.1f}  psi {c[1]:5.1f}", flush=True)


def ajuste_janelas(m, orig, x, y, verde, k_fixo, previsto=None, janelas=(5.0, 4.0, 3.2, 2.4), tol=0.06):
    """Variante: o ajuste do main.py com os cones ate x_max, da MAIOR janela para a menor, e fica com a maior em que TODOS os cones da janela ficam a menos de tol
    [m] das fileiras ajustadas (a regiao perto do carro, que decide e e psi, nunca e sacrificada por cones longe que ja estao numa curva). Sem nenhuma janela
    consistente, a menor com cones suficientes."""
    ultimo = None
    for xmax in janelas:
        k = x <= xmax
        if np.count_nonzero(k) < m.CONE_MIN_PONTOS or np.ptp(x[k]) < m.CONE_MIN_TRECHO:
            continue
        aj = orig(x[k], y[k], verde[k], k_fixo, previsto)
        if aj is None:
            continue
        ultimo = aj
        if np.max(m._fora_das_fileiras(x[k], y[k], verde[k], aj)) < tol:
            return aj
    return ultimo


if __name__ == '__main__':
    avalia('main.py como esta (disco)')
    for tol in (0.04, 0.06, 0.10):
        avalia(f'janelas 5/4/3.2/2.4 m, tol {tol} m', ajuste_fn=lambda m, o, *a, tol=tol, **k: ajuste_janelas(m, o, *a, tol=tol, **k))
    avalia('janelas 5/4/3/2 m, tol 0.06', ajuste_fn=lambda m, o, *a, **k: ajuste_janelas(m, o, *a, janelas=(5.0, 4.0, 3.0, 2.0), **k))
    avalia('janelas 5/4.5/4/3.5/3/2.5 m, tol 0.06', ajuste_fn=lambda m, o, *a, **k: ajuste_janelas(m, o, *a, janelas=(5.0, 4.5, 4.0, 3.5, 3.0, 2.5), **k))
