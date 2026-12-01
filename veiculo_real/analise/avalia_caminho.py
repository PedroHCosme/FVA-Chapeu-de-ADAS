# -*- coding: utf-8 -*-
"""Compara metodos de caminho contra o gabarito (gabarito.py), nos mesmos quadros. Rodar de veiculo_real/analise:
  python avalia_caminho.py 20261030_044903 [mais corridas]     (--mesmos: so quadros em que todos os metodos tem caminho)
UM METODO e uma funcao (g, i) -> y(x) (funcao: x [m] a frente do eixo -> y [m], + = esquerda) ou None (sem caminho naquele quadro). Metodo novo: some em METODOS.
Medidas, so com o carro andando, fora dos trechos ignorados e onde o gabarito existe a L m a frente:
  erro = y do metodo - y do gabarito | cobertura = % dos quadros com caminho | salto = o erro muda mais de 30 cm entre quadros seguidos"""
import sys

import numpy as np

import gabarito as G

DISTANCIAS = (0.0, 0.6, 1.2, 1.8)
PIOR = 0.30   # m
REFERENCIAS = {'DUAS fileiras (medido)': 'centro', '1 ou 2 fileiras (com largura suposta)': 'cheio'}


def atual(g, i):
    # main.py do disco no replay: o arco (e, psi, c) medido neste quadro
    e, p, c = g['Q'][i, 4:7]
    return None if not np.isfinite(e) else (lambda x: e + x * np.tan(p) + c * x * x)


def reto(g, i):
    # referencia boba: "o meio esta sempre bem a frente". Um metodo que nao ganha disto nao esta ajudando
    return lambda x: 0.0


def do_log(g, i):
    # o que o CARRO usou (lateral.csv, e_med e psi do mesmo quadro). Sem curvatura no log: so vale no eixo
    L = g['lat']
    j = int(np.argmin(np.abs(L['t_quadro'] - g['Q'][i, 0])))
    if abs(L['t_quadro'][j] - g['Q'][i, 0]) > 0.06:
        return None
    e = L['e_med'][j]
    return lambda x: e if x == 0 else np.nan


METODOS = {'atual (replay)': atual, 'carro (log)': do_log, 'sempre reto': reto}


def avalia(runs, metodos=METODOS, mesmos=False):
    acc = {(ref_nome, n, L): dict(err=[], tem=0, total=0, salto=[]) for ref_nome in REFERENCIAS for n in metodos for L in DISTANCIAS}
    for run in runs:
        g = G.constroi(run)
        lat = G.AQUI.parent / 'tools' / 'experimentos' / 'roxo' / run / 'lateral.csv'
        g['lat'] = np.genfromtxt(lat, delimiter=',', names=True)
        Q = g['Q']
        usa = Q[:, 7] > 0.15
        for a, b in g['ignorar']:
            usa &= ~((Q[:, 0] >= a) & (Q[:, 0] <= b))
        ref = {(r, L): np.array([G.y_do_gabarito(Q, i, g['grade'], g[chave], L) if usa[i] else np.nan for i in range(len(Q))]) for r, chave in REFERENCIAS.items() for L in DISTANCIAS}
        caminhos = {n: [f(g, i) if usa[i] else None for i in range(len(Q))] for n, f in metodos.items()}
        for r, L in ref:
            valem = [n for n in metodos if L == 0 or n != 'carro (log)']
            y = {n: np.array([np.nan if c is None else c(L) for c in caminhos[n]]) for n in valem}
            base = np.isfinite(ref[(r, L)])
            if mesmos:   # so os quadros em que TODOS os metodos tem caminho: comparacao no mesmo conjunto
                for n in valem:
                    base &= np.isfinite(y[n])
            for n in valem:
                a = acc[(r, n, L)]
                ant = None
                for i in np.flatnonzero(base):
                    a['total'] += 1
                    if not np.isfinite(y[n][i]):
                        ant = None
                        continue
                    a['tem'] += 1
                    erro = y[n][i] - ref[(r, L)][i]
                    a['err'].append(erro)
                    if ant is not None and Q[i, 0] - ant[0] < 0.25:
                        a['salto'].append(abs(erro - ant[1]) > PIOR)
                    ant = (Q[i, 0], erro)
    return acc


def imprime(acc):
    atual_ref = None
    for (r, n, L), a in acc.items():
        if not a['err']:
            continue
        if r != atual_ref:
            atual_ref = r
            print()
            print(f'gabarito: {r}')
            print('metodo          | a frente | quadros | cobertura | |erro| mediana | p90 | > 30 cm | vies   | saltos > 30 cm')
        e = 100 * np.array(a['err'])
        print(f"{n:15s} | {L:5.1f} m  | {a['total']:6d}  | {100 * a['tem'] / a['total']:6.0f}%   | {np.median(np.abs(e)):9.0f} cm   | {np.percentile(np.abs(e), 90):3.0f} | "
              f"{100 * np.mean(np.abs(e) > 100 * PIOR):5.1f}%  | {np.median(e):+4.0f}   | {100 * np.mean(a['salto']) if a['salto'] else float('nan'):5.1f}%")


if __name__ == '__main__':
    runs = [a for a in sys.argv[1:] if not a.startswith('--')]
    imprime(avalia(runs, mesmos='--mesmos' in sys.argv))
