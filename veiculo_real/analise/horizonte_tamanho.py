# -*- coding: utf-8 -*-
"""Horizonte por TAMANHO dos cones, independente da geometria do corredor. Um objeto de altura H em pe no chao, com o pe na linha v, tem altura em pixels
a = (H / h_cam) * (v - v_h)   (h_cam = altura da camera, v_h = linha do horizonte): reta que cruza zero no horizonte. Idem a largura da base.
Cada cone detectado e um ponto (v_pe, a): a regressao da o horizonte SEM supor fileiras paralelas (o metodo do main.py supoe, entao concordancia aqui
e evidencia independente) e a inclinacao H/h_cam e uma checagem da altura da camera / do cone.
Para cada corrida real de cones compara: horizonte aprendido (fileiras, o do main.py) x por altura x por largura, e o v_h com inclinacao fixa
H/h = 0,17/0,255. Rodar de veiculo_real/analise:  python horizonte_tamanho.py   -> rotulos/horizonte_tamanho.pkl"""
import pickle
from pathlib import Path

import numpy as np

import replay_mapa as R
from bev_real import RUNS

SAIDA = Path(__file__).resolve().parent / 'rotulos' / 'horizonte_tamanho.pkl'
RAZAO = 0.17 / 0.255      # H / h_cam supostos (cone 17 cm, camera a 25,5 cm): a inclinacao esperada de altura-em-pixels por linha


def reta_robusta(x, y, n=6):
    # minimos quadrados com corte iterativo de residuos grandes (cone cortado, dois cones colados): (inclinacao, intercepto, n usados)
    ok = np.ones(len(x), bool)
    for _ in range(n):
        if ok.sum() < 10:
            break
        b, a = np.polyfit(x[ok], y[ok], 1)
        r = y - (b * x + a)
        s = 1.4826 * np.median(np.abs(r[ok] - np.median(r[ok]))) + 1e-9
        ok = np.abs(r) < 2.5 * s
    return b, a, int(ok.sum())


def coleta(run):
    pts, h_auto = [], []

    def gancho(m, img, t, medida):
        h_auto.append(m.LINHA_HORIZONTE)
        for c in m._estado['desenho_cones'][0]:
            if c['v0'] <= 1 or c['v0'] + c['altura'] >= img.shape[0] - 2 or c['u0'] <= 1 or c['u0'] + c['largura'] >= img.shape[1] - 2:
                continue   # cone cortado pela borda: altura/largura enganam
            pts.append((c['v_pe'], c['altura'], c['largura'], t, m.LINHA_HORIZONTE))
    R.roda(run, False, gancho=gancho)
    return np.array(pts), np.array(h_auto)


if __name__ == '__main__':
    saida = {}
    print('corrida          | cones | h fileiras (main: mediana | no fim) | por ALTURA: v_h (incl; n) | por LARGURA: v_h (incl; n) | v_h com inclinacao fixa 0,667 (mediana, IQR)')
    for run in RUNS:
        p, ha = coleta(run)
        b, a, n = reta_robusta(p[:, 0], p[:, 1])
        bl, al, nl = reta_robusta(p[:, 0], p[:, 2])
        fixo = p[:, 0] - p[:, 1] / RAZAO
        saida[run] = dict(pts=p, h_auto=ha, alt=(b, a, n), larg=(bl, al, nl))
        print(f'{run} | {len(p):5d} | {np.median(ha):5.0f} | {ha[-1]:5.0f} | {-a / b:6.1f} ({b:.3f}; {n}) | {-al / bl:6.1f} ({bl:.3f}; {nl}) | {np.median(fixo):6.1f}  [{np.percentile(fixo, 25):.0f}, {np.percentile(fixo, 75):.0f}]', flush=True)
    pickle.dump(saida, open(SAIDA, 'wb'))
