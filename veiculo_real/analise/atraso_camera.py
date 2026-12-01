# -*- coding: utf-8 -*-
"""O atraso da camera atrapalha a curva? Malha fechada no simulador (mapa + fuzzy, K_SOFT do disco, ruido real da medida + perda de quadros),
5 curvas x 3 sementes por linha. Varia a IDADE VERDADEIRA do quadro (lat_img +- jit_img) e o que o main.py ASSUME (MAPA_ATRASO_CAMERA).
Casos: (a) constante 0,20 compensado 0,20 (o que o simulador sempre supos); (b)/(c) idade 0,20 com jitter +-0,07 / +-0,10 (fila do cap.read: o intervalo
entre quadros nos logs vai de 29 a 75 ms); (d) idem compensando menos/mais; (e) camera sem fila (idade 0,06 +- 0,02) com a compensacao reajustada; (f) sem fila mas
esquecendo de reajustar a compensacao (0,20).
Rodar de veiculo_real/analise:  python atraso_camera.py"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ekf_sim as E
import sim_curva_mapa as S

CURVAS = list(E.CENARIOS) + ['R1.5 dir']
EXTRA = {'R1.5 dir': dict(R=1.5, sentido=-1)}
CASOS = [   # (nome, lat_img, jit_img, compensacao assumida)
    ('a  idade 0.20 fixa,        comp 0.20', 0.20, 0.00, 0.20),
    ('b  idade 0.20 +-0.07,      comp 0.20', 0.20, 0.07, 0.20),
    ('c  idade 0.20 +-0.10,      comp 0.20', 0.20, 0.10, 0.20),
    ('d1 idade 0.20 +-0.10,      comp 0.10', 0.20, 0.10, 0.10),
    ('d2 idade 0.20 +-0.10,      comp 0.30', 0.20, 0.10, 0.30),
    ('e  sem fila 0.06 +-0.02,   comp 0.06', 0.06, 0.02, 0.06),
    ('f  sem fila 0.06 +-0.02,   comp 0.20', 0.06, 0.02, 0.20),
]
RUIDO = (('sem ruido', False), ('ruido real + perda', True))


def tarefa(a):
    (nome, lat, jit, comp), curva, sem, ruido = a
    cfg = {**E.CENARIOS.get(curva, EXTRA.get(curva)), 'mapa': True, 'fuzzy': True, 'lat_img': lat, 'jit_img': jit, 'const_MAPA_ATRASO_CAMERA': comp, 'semente': sem}
    if ruido:
        cfg.update(ruido_medida=E.ruido_real(), perda=E.PERDA)
    r = S.roda(cfg)
    P = r['passo']
    mov = (P[:, 0] > 2.0) & (P[:, 4] > 0.1)
    e = P[mov, 11]
    st = P[mov, 5]
    b = np.where(st > np.deg2rad(5), 1, np.where(st < -np.deg2rad(5), -1, 0))
    b = b[b != 0]
    dur = P[mov, 0][-1] - P[mov, 0][0] if mov.sum() > 1 else 1.0
    return (nome, ruido), dict(ok=r['motivo'] == 'chegou', rms=float(np.sqrt(np.mean(e ** 2))), p95=float(np.percentile(np.abs(e), 95)), emax=r['e_max'],
                               bat=float(np.mean(np.abs(st) >= np.deg2rad(20) - 0.02)), inv=float(np.sum(np.diff(b) != 0) / dur), v=float(P[mov, 4].mean()))


if __name__ == '__main__':
    ts = [(c, cv, s, rr) for c in CASOS for cv in CURVAS for s in range(3) for _, rr in RUIDO]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, ts, chunksize=1))
    print('ruido               caso                                  | falhas | RMS cm | p95 |e| cm | |e|max cm | batente | inv/s | v')
    for rn, rr in RUIDO:
        for c in CASOS:
            m = [x[1] for x in res if x[0] == (c[0], rr)]
            print(f"{rn:19s} {c[0]:37s} | {sum(not x['ok'] for x in m):2d}/{len(m)} | {100 * np.mean([x['rms'] for x in m]):5.1f}  | {100 * np.mean([x['p95'] for x in m]):6.1f}    | "
                  f"{100 * np.max([x['emax'] for x in m]):5.0f}     | {100 * np.mean([x['bat'] for x in m]):4.0f}%   | {np.mean([x['inv'] for x in m]):.2f}  | {np.mean([x['v'] for x in m]):.2f}")
    print('FIM')
