# -*- coding: utf-8 -*-
"""A previsao entre quadros com o esterco medido pelo giroscopio (PROPAGA_COM_GIRO) segura a velocidade alta? Malha fechada no simulador com a direcao REAL
(atraso 0,30 s, 1a ordem 0,10 s, ganho 0,80: o simulador usava 0,15 s), K_SOFT do disco, ruido real da medida + perda de quadros, imagem 0,2 s +- 0,07 velha.
3 curvas x 2 sementes por linha, V_REF 0,7 / 1,2 / 2,0, chave desligada e ligada.
Rodar de veiculo_real/analise:  python giro_prop.py"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ekf_sim as E
import sim_curva_mapa as S

CURVAS = {'R2.5 dir': E.CENARIOS['R2.5 dir'], 'R1.8 dir': E.CENARIOS['R1.8 dir'], 'R1.5 dir': dict(R=1.5, sentido=-1)}
VELS = (0.7, 1.2, 2.0)


def tarefa(a):
    v, giro, curva, sem = a
    cfg = {**CURVAS[curva], 'mapa': True, 'fuzzy': True, 'atraso_dir': 0.30, 'tau_dir': 0.10, 'ganho_dir': 0.80, 'lat_img': 0.20, 'jit_img': 0.07,
           'const_V_REF': v, 'const_PROPAGA_COM_GIRO': giro, 'ruido_medida': E.ruido_real(), 'perda': E.PERDA, 'semente': sem}
    r = S.roda(cfg)
    P = r['passo']
    mov = (P[:, 0] > 2.0) & (P[:, 4] > 0.1)
    st = P[mov, 5]
    b = np.where(st > np.deg2rad(5), 1, np.where(st < -np.deg2rad(5), -1, 0))
    b = b[b != 0]
    dur = P[mov, 0][-1] - P[mov, 0][0] if mov.sum() > 1 else 1.0
    return (v, giro), dict(ok=r['motivo'] == 'chegou', rms=float(np.sqrt(np.mean(P[mov, 11] ** 2))), emax=r['e_max'], bat=float(np.mean(np.abs(st) >= np.deg2rad(20) - 0.02)),
                           inv=float(np.sum(np.diff(b) != 0) / dur), v=float(P[mov, 4].mean()), dst=float(np.degrees(np.mean(np.abs(np.diff(st))))))


if __name__ == '__main__':
    ts = [(v, g, c, s) for v in VELS for g in (False, True) for c in CURVAS for s in range(2)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, ts, chunksize=1))
    print('V_REF | giro | falhas | RMS cm | |e|max cm | batente | inv/s | v medio | variacao do st por ciclo (graus)')
    for v in VELS:
        for g in (False, True):
            m = [x[1] for x in res if x[0] == (v, g)]
            print(f"{v:4.1f}  | {'sim' if g else 'nao'}  | {sum(not x['ok'] for x in m)}/{len(m)}  | {100 * np.mean([x['rms'] for x in m]):5.1f}  | {100 * np.max([x['emax'] for x in m]):5.0f}    | "
                  f"{100 * np.mean([x['bat'] for x in m]):4.0f}%   | {np.mean([x['inv'] for x in m]):5.2f} | {np.mean([x['v'] for x in m]):.2f}    | {np.mean([x['dst'] for x in m]):.2f}")
    print('FIM')
