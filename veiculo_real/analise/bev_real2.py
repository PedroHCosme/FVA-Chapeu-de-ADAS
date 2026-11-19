# -*- coding: utf-8 -*-
"""Teste independente do horizonte: o chao com o horizonte achado pelo TAMANHO dos cones (horizonte_tamanho.py, inclinacao fixa 0,667) em cada corrida:
a largura do corredor sai constante com a distancia? (O horizonte automatico do main.py usa o paralelismo das fileiras, entao este teste nao e circular.)
Rodar depois de horizonte_tamanho.py:  python bev_real2.py   -> rotulos/bev_real2.pkl"""
import pickle
from pathlib import Path

import numpy as np

from bev_real import FAIXAS, RUNS, resume, roda_variante

AQUI = Path(__file__).resolve().parent

if __name__ == '__main__':
    ht = pickle.load(open(AQUI / 'rotulos' / 'horizonte_tamanho.pkl', 'rb'))
    saida = {}
    for run in RUNS:
        p = ht[run]['pts']
        h = float(np.median(p[:, 0] - p[:, 1] / (0.17 / 0.255)))
        r = resume(roda_variante(run, 'tamanho', dict(HORIZONTE_AUTO=False, LINHA_HORIZONTE=h)))
        saida[run] = (h, r)
        if r is None:
            print(run, f'h {h:.1f}: sem quadros retos')
            continue
        fx = '  '.join(f'{lo:.1f}-{hi:.1f}m: {100 * mm:3.0f} cm (n={n})' for (lo, hi), (n, mm, q1, q3) in zip(FAIXAS, r['faixas']))
        print(f"{run} | horizonte por tamanho {h:5.1f} | {r['quadros']:3d} quadros | angulo entre fileiras {r['ang_med']:+5.1f} graus (|.| {r['ang_abs']:.1f}) | {fx}", flush=True)
    pickle.dump(saida, open(AQUI / 'rotulos' / 'bev_real2.pkl', 'wb'))
