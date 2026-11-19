# -*- coding: utf-8 -*-
"""O ganho do Stanley (K_STANLEY 2.33 1/s, K_SOFT 0.2 m/s) esta agressivo demais?
(A) nos logs REAIS das 6 corridas de cone: periodo dominante e fracao do esterco no batente / com inversoes (limite de ciclo por atraso?).
(B) malha fechada no simulador (atraso 0,15 s + lag 0,10 s + ganho 0,85 da direcao, imagem 0,2 s velha, ruido real da medida e perda de medida), varrendo K_STANLEY e K_SOFT;
    mapa + fuzzy, MAPA_PRIMEIRO desligado. Metrica: erro lateral verdadeiro RMS, esterco no batente, inversoes de sinal do esterco por segundo, velocidade media, falhas.
Rodar de veiculo_real/analise:  python ganho_stanley.py"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import compara_controle as C
import cones_falsos_reais as F
import ekf_sim as E
import sim_curva_mapa as S

BAT = np.deg2rad(20.0)
GRADE = [(1.0, 0.2), (1.5, 0.2), (2.33, 0.2), (3.5, 0.2), (2.33, 0.5), (1.5, 0.5)]   # (K_STANLEY, K_SOFT)
CEN = ('R2.5 dir', 'R1.8 dir', 'saida torta')


def reais():
    print('== (A) logs reais, carro andando (v > 0.1 m/s) ==')
    print(f"{'corrida':17s} tempo andando | periodo dominante do esterco | esterco no batente | inversoes do esterco por s (cruza +-5 graus)")
    for run in F.RUNS:
        lat = np.genfromtxt(C.ROXO / run / 'lateral.csv', delimiter=',', names=True)
        car = np.genfromtxt(C.ROXO / run / 'car.csv', delimiter=',', names=True)
        t, st = lat['t'], lat['st']
        v = np.interp(t, car['t'], car['v'])
        k = (v > 0.1) & (t > 2.0)
        if k.sum() < 100:
            print(f'{run:17s} so {k.sum()} amostras andando')
            continue
        tt, ss = t[k], st[k]
        g = np.arange(tt[0], tt[-1], 0.05)
        s = np.interp(g, tt, ss)
        s = s - s.mean()
        f = np.fft.rfftfreq(len(s), 0.05)
        a = np.abs(np.fft.rfft(s * np.hanning(len(s))))
        band = (f > 0.15) & (f < 2.5)
        per = 1.0 / f[band][np.argmax(a[band])]
        sat = np.mean(np.abs(ss) >= BAT - 0.02)
        bin_ = np.where(ss > np.deg2rad(5), 1, np.where(ss < -np.deg2rad(5), -1, 0))
        bin_ = bin_[bin_ != 0]
        inv = np.sum(np.diff(bin_) != 0) / (tt[-1] - tt[0])
        print(f'{run:17s} {k.sum() * np.median(np.diff(t)):6.1f} s        | {per:5.2f} s                      | {100 * sat:4.0f}%               | {inv:.2f}')


def tarefa(a):
    (k, ks), cen, sem = a
    r = S.roda({**E.CENARIOS[cen], 'mapa': True, 'fuzzy': True, 'const_K_STANLEY': k, 'const_K_SOFT': ks, 'ruido_medida': E.ruido_real(), 'perda': E.PERDA, 'semente': sem})
    P = r['passo']
    mov = (P[:, 0] > 2.0) & (P[:, 4] > 0.1)
    st = P[mov, 5]
    b = np.where(st > np.deg2rad(5), 1, np.where(st < -np.deg2rad(5), -1, 0))
    b = b[b != 0]
    dur = P[mov, 0][-1] - P[mov, 0][0] if mov.sum() > 1 else 1.0
    return (k, ks), dict(motivo=r['motivo'], e_rms=float(np.sqrt(np.mean(P[mov, 11] ** 2))), e_max=r['e_max'], sat=float(np.mean(np.abs(st) >= BAT - 0.02)),
                         inv=float(np.sum(np.diff(b) != 0) / dur), v=float(P[mov, 4].mean()), t_fim=r['t_fim'])


if __name__ == '__main__':
    reais()
    ts = [(g, c, s) for g in GRADE for c in CEN for s in (0, 1)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, ts, chunksize=1))
    print('\n== (B) simulador em malha fechada (3 cenarios x 2 sementes, ruido real + perda) ==')
    print(f"{'K_STANLEY':>9s} {'K_SOFT':>6s} | falhas | |e| RMS cm | |e| max cm | esterco no batente | inversoes/s | v m/s | chegou em (s)")
    for g in GRADE:
        m = [x[1] for x in res if x[0] == g]
        tf = [x['t_fim'] for x in m if x['motivo'] == 'chegou']
        print(f"{g[0]:9.2f} {g[1]:6.2f} | {sum(x['motivo'] != 'chegou' for x in m):2d}/{len(m)}  | {100 * np.mean([x['e_rms'] for x in m]):7.1f}  | {100 * np.max([x['e_max'] for x in m]):7.0f}   | {100 * np.mean([x['sat'] for x in m]):8.0f}%         | {np.mean([x['inv'] for x in m]):6.2f}      | {np.mean([x['v'] for x in m]):.2f}  | {np.mean(tf) if tf else float('nan'):5.1f}")
