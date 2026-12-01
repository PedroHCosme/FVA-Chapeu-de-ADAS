# -*- coding: utf-8 -*-
"""O limite de velocidade pela curvatura medida (VEL_POR_CURVATURA, A_LAT_CURVA) ajuda em velocidade alta? Malha fechada no simulador: direcao real (atraso 0,30 s),
ruido real da medida + perda, PROPAGA_COM_GIRO do disco. 3 curvas x 2 sementes por linha, V_REF 1,2 e 2,0; sem o limite e com A_LAT_CURVA 0,2 / 0,33 / 0,5.
Sem metrica de folga ate o cone de dentro (o simulador nao a tem): olha |e| (RMS e maximo), batente, inversoes e o tempo de percurso.
Rodar de veiculo_real/analise:  python vel_curvatura.py"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ekf_sim as E
import sim_curva_mapa as S

CURVAS = {'R2.5 dir': E.CENARIOS['R2.5 dir'], 'R1.8 dir': E.CENARIOS['R1.8 dir'], 'R1.5 dir': dict(R=1.5, sentido=-1)}
VELS = (1.2, 2.0)
LIMITES = (None, 0.2, 0.33, 0.5)   # None = chave desligada


def tarefa(a):
    v, lim, curva, sem = a
    cfg = {**CURVAS[curva], 'mapa': True, 'fuzzy': True, 'atraso_dir': 0.30, 'tau_dir': 0.10, 'ganho_dir': 0.80, 'lat_img': 0.20, 'jit_img': 0.07,
           'const_V_REF': v, 'const_VEL_POR_CURVATURA': lim is not None, 'const_A_LAT_CURVA': lim or 0.33, 'ruido_medida': E.ruido_real(), 'perda': E.PERDA, 'semente': sem}
    r = S.roda(cfg)
    P = r['passo']
    mov = (P[:, 0] > 2.0) & (P[:, 4] > 0.1)
    st = P[mov, 5]
    b = np.where(st > np.deg2rad(5), 1, np.where(st < -np.deg2rad(5), -1, 0))
    b = b[b != 0]
    dur = P[mov, 0][-1] - P[mov, 0][0] if mov.sum() > 1 else 1.0
    return (v, lim), dict(ok=r['motivo'] == 'chegou', t_fim=r['t_fim'], rms=float(np.sqrt(np.mean(P[mov, 11] ** 2))), emax=r['e_max'], bat=float(np.mean(np.abs(st) >= np.deg2rad(20) - 0.02)),
                          inv=float(np.sum(np.diff(b) != 0) / dur), v=float(P[mov, 4].mean()), v90=float(np.percentile(P[mov, 4], 90)))


if __name__ == '__main__':
    ts = [(v, lim, c, s) for v in VELS for lim in LIMITES for c in CURVAS for s in range(2)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, ts, chunksize=1))
    print('V_REF | A_LAT   | falhas | RMS cm | |e|max cm | batente | inv/s | v medio | v p90 | chegou em s')
    for v in VELS:
        for lim in LIMITES:
            m = [x[1] for x in res if x[0] == (v, lim)]
            tf = [x['t_fim'] for x in m if x['ok']]
            print(f"{v:4.1f}  | {'desl' if lim is None else f'{lim:.2f}':5s}   | {sum(not x['ok'] for x in m)}/{len(m)}  | {100 * np.mean([x['rms'] for x in m]):5.1f}  | {100 * np.max([x['emax'] for x in m]):5.0f}    | "
                  f"{100 * np.mean([x['bat'] for x in m]):4.0f}%   | {np.mean([x['inv'] for x in m]):5.2f} | {np.mean([x['v'] for x in m]):.2f}    | {np.mean([x['v90'] for x in m]):.2f}  | {np.mean(tf) if tf else float('nan'):5.1f}")
    print('FIM')
