# -*- coding: utf-8 -*-
"""Teste do BEV (chao via H_CHAO) em corridas REAIS de cones, sem verdade de campo: a geometria do corredor tem de sair PARALELA e de LARGURA CONSTANTE
com a distancia se a calibracao (horizonte, altura, FOV) estiver certa. Se o horizonte esta errado, a largura cresce/diminui com a distancia.
Para cada corrida, tres variantes de horizonte: fixo 100 (o inicial), fixo no valor aprendido no fim da propria corrida, automatico a partir de 100.
Por quadro com |psi medido| < 10 graus e |curvatura| < 0,3: ajusta uma reta a cada cor (>=3 cones, trecho >= 1 m) e mede (a) o angulo entre as retas,
(b) a largura = distancia do cone de uma cor a reta da outra, por faixa de distancia.
Rodar de veiculo_real/analise:  python bev_real.py   -> rotulos/bev_real.pkl (e imprime a tabela)"""
import pickle
from pathlib import Path

import numpy as np

import compara_controle as C
import replay_mapa as R

RUNS = ['20261029_234708', '20261029_234823', '20261029_235020', '20261029_235132', '20261029_235321', '20261030_002315']
FAIXAS = [(0.6, 1.2), (1.2, 1.8), (1.8, 2.4), (2.4, 3.0), (3.0, 3.8)]
SAIDA = Path(__file__).resolve().parent / 'rotulos' / 'bev_real.pkl'


def horizonte_final(run):
    lat = np.genfromtxt(C.ROXO / run / 'lateral.csv', delimiter=',', names=True)
    return float(lat['horizonte'][-1])


def faz_gancho(acc):
    def gancho(m, img, t, medida):
        if medida is None or abs(medida[1]) > np.deg2rad(10) or abs(medida[2]) > 0.3:
            return
        x, y, verde = m._cones_no_chao(m._estado['desenho_cones'][0])
        if len(x) < 6 or verde.sum() < 3 or (~verde).sum() < 3:
            return
        ret = {}
        for nome, sel in (('v', verde), ('r', ~verde)):
            if np.ptp(x[sel]) < 1.0:
                return
            ret[nome] = np.polyfit(x[sel], y[sel], 1)     # y = b x + a
        ang = np.degrees(np.arctan(ret['v'][0]) - np.arctan(ret['r'][0]))
        larg = []
        for sel, outro in ((verde, 'r'), (~verde, 'v')):
            b, a = ret[outro]
            for xi, yi in zip(x[sel], y[sel]):
                larg.append((xi, abs(yi - (b * xi + a))))
        acc.append(dict(t=t, ang=ang, larg=np.array(larg), n=len(x), h=m.LINHA_HORIZONTE))
    return gancho


def roda_variante(run, nome, chaves):
    acc = []
    R.roda(run, False, gancho=faz_gancho(acc), **chaves)
    return acc


def resume(acc):
    if not acc:
        return None
    larg = np.vstack([a['larg'] for a in acc])
    por_faixa = []
    for lo, hi in FAIXAS:
        s = larg[(larg[:, 0] >= lo) & (larg[:, 0] < hi), 1]
        por_faixa.append((len(s), np.median(s) if len(s) else np.nan, np.percentile(s, 25) if len(s) else np.nan, np.percentile(s, 75) if len(s) else np.nan))
    ang = np.array([a['ang'] for a in acc])
    return dict(quadros=len(acc), ang_med=float(np.median(ang)), ang_abs=float(np.median(np.abs(ang))), faixas=por_faixa, h_fim=acc[-1]['h'])


if __name__ == '__main__':
    saida = {}
    for run in RUNS:
        hf = horizonte_final(run)
        variantes = {'fixo 100': dict(HORIZONTE_AUTO=False, LINHA_HORIZONTE=100.0),
                     f'fixo {hf:.0f} (final da corrida)': dict(HORIZONTE_AUTO=False, LINHA_HORIZONTE=hf),
                     'auto (de 100)': dict(HORIZONTE_AUTO=True, LINHA_HORIZONTE=100.0)}
        for nome, ch in variantes.items():
            r = resume(roda_variante(run, nome, ch))
            saida[(run, nome)] = r
            if r is None:
                print(run, nome, 'sem quadros retos')
                continue
            fx = '  '.join(f'{lo:.1f}-{hi:.1f}m: {100 * mm:3.0f} cm (n={n})' for (lo, hi), (n, mm, q1, q3) in zip(FAIXAS, r['faixas']))
            print(f"{run} | {nome:26s} | {r['quadros']:3d} quadros | angulo entre fileiras {r['ang_med']:+5.1f} graus (|.| {r['ang_abs']:.1f}) | {fx}", flush=True)
    pickle.dump(saida, open(SAIDA, 'wb'))
