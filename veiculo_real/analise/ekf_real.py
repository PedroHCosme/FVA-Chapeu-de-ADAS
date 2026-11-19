# -*- coding: utf-8 -*-
"""Ruido REAL da medida de cones, sem verdade de campo: a INOVACAO entre medidas consecutivas. Para cada par de quadros com medida (<= 0,25 s de intervalo),
anda a medida anterior com a odometria real (v do car.csv, esterco st do lateral.csv, a mesma _anda_fita do main.py) e compara com a medida nova.
Se o modelo de movimento fosse perfeito, a inovacao teria variancia 2 R^2 (duas medidas ruidosas) + Q^2 ds. O que sobra e ruido de medida + erro de
modelo, que e exatamente o que o EKF enfrenta. Grava rotulos/ekf_real.pkl e imprime desvio robusto (MAD), caudas e disponibilidade por corrida.
Rodar de veiculo_real/analise:  python ekf_real.py"""
import pickle
from pathlib import Path

import numpy as np

import compara_controle as C
import replay_mapa as R
from bev_real import RUNS

SAIDA = Path(__file__).resolve().parent / 'rotulos' / 'ekf_real.pkl'
MAD = 1.4826


def inovacoes(run):
    car = np.genfromtxt(C.ROXO / run / 'car.csv', delimiter=',', names=True)
    lat = np.genfromtxt(C.ROXO / run / 'lateral.csv', delimiter=',', names=True)
    quadros, m = R.roda(run, False)      # medida de cada quadro, odometria real, sem mapa (carimbo = quadro)
    ts = np.array([q['t'] for q in quadros])
    saida, anterior = [], None
    for q in quadros:
        if q['medida'] is None:
            continue
        if anterior is not None and 0 < q['t'] - anterior[0] <= 0.25:
            t0, z0 = anterior
            tt = np.linspace(t0, q['t'], 12)
            v = np.interp(tt, car['t'], car['v'])
            ds = float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(tt)))
            delta = float(np.interp(0.5 * (t0 + q['t']), lat['t'], lat['st']))
            e, psi = m._anda_fita(z0[0], z0[1], z0[2], ds, delta)
            z = q['medida']
            saida.append((q['t'], ds, z[0] - e, (z[1] - psi + np.pi) % (2 * np.pi) - np.pi, z[2] - z0[2], q['t'] - t0, z[0], z[1], z[2]))
        anterior = (q['t'], q['medida'])
    frac = len([q for q in quadros if q['medida'] is not None]) / max(len(quadros), 1)
    return np.array(saida), frac, len(quadros)


if __name__ == '__main__':
    todos = {}
    print('corrida          | pares | medida em | inovacao MAD (e cm | psi graus | c 1/m) | cauda: fracao > 4 MAD (e | psi) | maior |e| cm')
    for run in RUNS:
        s, frac, n = inovacoes(run)
        todos[run] = dict(inov=s, frac=frac, n_quadros=n)
        mad = [MAD * np.median(np.abs(s[:, k] - np.median(s[:, k]))) for k in (2, 3, 4)]
        cauda = [np.mean(np.abs(s[:, k]) > 4 * mad[i]) for i, k in enumerate((2, 3))]
        print(f'{run} | {len(s):5d} | {100 * frac:4.0f}%     | {100 * mad[0]:5.1f} | {np.degrees(mad[1]):5.1f} | {mad[2]:.3f} | {100 * cauda[0]:4.1f}% | {100 * cauda[1]:4.1f}% | {100 * np.abs(s[:, 2]).max():5.0f}', flush=True)
    pickle.dump(todos, open(SAIDA, 'wb'))
    s = np.vstack([t['inov'] for t in todos.values()])
    mad = [MAD * np.median(np.abs(s[:, k] - np.median(s[:, k]))) for k in (2, 3, 4)]
    print(f"TODAS ({len(s)} pares): MAD e {100 * mad[0]:.1f} cm, psi {np.degrees(mad[1]):.1f} graus, c {mad[2]:.3f} | desvio padrao e {100 * s[:, 2].std():.1f} cm, psi {np.degrees(s[:, 3].std()):.1f} graus, c {s[:, 4].std():.3f}")
    print('por faixa de ds (m andados entre os quadros): MAD de e [cm], psi [graus]')
    for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.3)):
        k = (s[:, 1] >= lo) & (s[:, 1] < hi)
        if k.sum() > 20:
            print(f'   ds {lo:.2f}-{hi:.2f}: n {k.sum():4d}  e {100 * MAD * np.median(np.abs(s[k, 2] - np.median(s[k, 2]))):.1f}  psi {np.degrees(MAD * np.median(np.abs(s[k, 3] - np.median(s[k, 3])))):.1f}')
