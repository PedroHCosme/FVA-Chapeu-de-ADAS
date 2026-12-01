# -*- coding: utf-8 -*-
"""O feedforward de curvatura (FF_CURVATURA) com zona morta tira o erro por fora na curva sem piorar a reta? Malha fechada no simulador com a direcao como a REAL
(atraso 0,30 s, 1a ordem 0,10 s, ganho 0,70), K_SOFT do disco, ruido real da medida + perda, PROPAGA_COM_GIRO do disco. Curvas dos DOIS lados.
Viés para fora = media(e verdadeiro) * (-sentido) em cm (positivo = por fora, como nos logs reais), sobre o percurso inteiro (retas contam zero).
Rodar de veiculo_real/analise:  python ff_curvatura_real.py"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ekf_sim as E
import sim_curva_mapa as S

CURVAS = {'R2.5 dir': dict(R=2.5, sentido=-1), 'R2.5 esq': dict(R=2.5, sentido=1), 'R1.8 dir': dict(R=1.8, sentido=-1), 'R1.8 esq': dict(R=1.8, sentido=1),
          'R1.5 esq': dict(R=1.5, sentido=1), 'saida torta': E.CENARIOS['saida torta']}
VELS = (1.0, 2.0)
GANHOS = (None, 0.5, 1.0)   # None = FF desligado


def tarefa(a):
    v, g, curva, sem = a
    cfg = {**CURVAS[curva], 'mapa': True, 'fuzzy': True, 'atraso_dir': 0.30, 'tau_dir': 0.10, 'ganho_dir': 0.70, 'lat_img': 0.20, 'jit_img': 0.07, 'const_V_REF': v,
           'const_FF_CURVATURA': g is not None, 'const_GANHO_FF_CURVATURA': g or 1.0, 'ruido_medida': E.ruido_real(), 'perda': E.PERDA, 'semente': sem}
    r = S.roda(cfg)
    P = r['passo']
    mov = (P[:, 0] > 2.0) & (P[:, 4] > 0.1)
    st = P[mov, 5]
    b = np.where(st > np.deg2rad(5), 1, np.where(st < -np.deg2rad(5), -1, 0))
    b = b[b != 0]
    dur = P[mov, 0][-1] - P[mov, 0][0] if mov.sum() > 1 else 1.0
    sentido = CURVAS[curva].get('sentido', -1)
    return (v, g, curva), dict(ok=r['motivo'] == 'chegou', rms=float(np.sqrt(np.mean(P[mov, 11] ** 2))), emax=r['e_max'], fora=float(np.mean(P[mov, 11]) * -sentido),
                               bat=float(np.mean(np.abs(st) >= np.deg2rad(20) - 0.02)), inv=float(np.sum(np.diff(b) != 0) / dur), v=float(P[mov, 4].mean()))


if __name__ == '__main__':
    ts = [(v, g, c, s) for v in VELS for g in GANHOS for c in CURVAS for s in range(2)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, ts, chunksize=1))
    print('V_REF | ganho FF | falhas | RMS cm | vies p/ fora cm | |e|max cm | batente | inv/s | v medio   (por lado: vies p/ fora esq / dir)')
    for v in VELS:
        for g in GANHOS:
            m = [x[1] for x in res if x[0][:2] == (v, g)]
            esq = [x[1]['fora'] for x in res if x[0][:2] == (v, g) and 'esq' in x[0][2]]
            dr = [x[1]['fora'] for x in res if x[0][:2] == (v, g) and 'dir' in x[0][2]]
            print(f"{v:4.1f}  | {'desl' if g is None else f'{g:.1f}':5s}    | {sum(not x['ok'] for x in m)}/{len(m)} | {100 * np.mean([x['rms'] for x in m]):5.1f}  | {100 * np.mean([x['fora'] for x in m]):+5.1f}          | "
                  f"{100 * np.max([x['emax'] for x in m]):5.0f}    | {100 * np.mean([x['bat'] for x in m]):4.0f}%   | {np.mean([x['inv'] for x in m]):5.2f} | {np.mean([x['v'] for x in m]):.2f}   ({100 * np.mean(esq):+.1f} / {100 * np.mean(dr):+.1f})")
    print('FIM')
