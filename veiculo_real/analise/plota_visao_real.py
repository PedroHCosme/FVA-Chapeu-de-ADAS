# -*- coding: utf-8 -*-
"""Como o carro vai lidar com a visao e computar o caminho nos cones, com o main.py DE HOJE sobre as 6 corridas REAIS de cone (replay de camera.mp4 + car.csv; MALHA ABERTA: o
replay mostra o que o main.py LERIA e o esterco que o Stanley mandaria com a velocidade e a pose da corrida; o carro de verdade teria andado diferente).
Precisa de rotulos/cones_falsos_reais.pkl (cones_falsos_reais.py). Rodar de veiculo_real/analise:  python plota_visao_real.py
-> figuras_chaves/23_visao_real_topo.png, 24_visao_real_linha_tempo.png, 25_visao_real_quadros.png e uma tabela por corrida."""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import compara_controle as C
import cones_falsos_reais as F
import mostra_falsos as MF
import replay_mapa as RM

AQUI = Path(__file__).resolve().parent
K_STANLEY, K_SOFT, BATENTE = 2.33, 0.2, np.deg2rad(20.0)   # os do main.py ([DIRECAO])
COR_FONTE = {0: '#0072B2', 1: '#E69F00'}   # quadro, mapa


def arco_mundo(arco, pose, x0=0.3, x1=3.2, n=40):
    s, p, k = arco
    x = np.linspace(x0, x1, n)
    f = s + p * x + k * x * x
    y = f if abs(k) < 1e-6 else (1 - np.sqrt(np.maximum(1 - 4 * k * f, 0))) / (2 * k)
    return F.pos_mundo(pose, x, y)


def serie(run, res):
    q = res[run]['quadros']
    car = np.genfromtxt(C.ROXO / run / 'car.csv', delimiter=',', names=True)
    lat = np.genfromtxt(C.ROXO / run / 'lateral.csv', delimiter=',', names=True)
    t = np.array([x['t'] for x in q])
    e = np.array([np.nan if x['medida'] is None else x['medida'][0] for x in q])
    psi = np.array([np.nan if x['medida'] is None else x['medida'][1] for x in q])
    v = np.interp(t, car['t'], car['v'])
    P = res[run]['passos']   # t, e, psi, v, delta, st logado, sem_fita: a cada ciclo de controle, com o estado PREVISTO que a direcao() usa
    delta = np.interp(t + 0.12, P[:, 0], P[:, 4])   # a medida do quadro de t entra no estado ~0,1 s depois (LAT do replay + ciclo)
    fonte = np.array([x['fonte'] for x in q])
    ncor = np.array([[np.sum(x['alcance'] & x['verde']), np.sum(x['alcance'] & ~x['verde'])] for x in q])
    return dict(t=t, e=e, psi=psi, v=v, delta=delta, fonte=fonte, ncor=ncor, lat=lat, P=P)


def tabela(res):
    print(f"{'corrida':17s} quadros | com medida (quadro / mapa) | pulo p90 entre medidas seguidas: e cm, psi graus | esterco no batente (+-20) | esterco logado no batente (carro, codigo da epoca)")
    for run in F.RUNS:
        s = serie(run, res)
        ok = np.isfinite(s['e'])
        je, jp = np.abs(np.diff(s['e'][ok])) * 100, np.degrees(np.abs(np.diff(s['psi'][ok])))
        P = s['P']
        mov = (P[:, 0] > 3.0) & (P[:, 3] > 0.05)
        sat = np.mean(np.abs(P[mov, 4]) >= BATENTE - 1e-6)
        sat_log = np.mean(np.abs(P[mov, 5]) >= BATENTE - 0.02)   # st logado (lateral.csv, radianos), nos mesmos ciclos
        print(f"{run:17s} {len(ok):5d}   | {100 * ok.mean():3.0f}% ({100 * np.mean(ok & (s['fonte'] == 0)):3.0f}% / {100 * np.mean(ok & (s['fonte'] == 1)):2.0f}%)       "
              f"| {np.percentile(je, 90):5.1f}   {np.percentile(jp, 90):5.1f}                  | {100 * sat:4.0f}%                     | {100 * sat_log:4.0f}%")


def fig_topo(res, arquivo):
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for ax, run in zip(axs.ravel(), F.RUNS):
        r = res[run]
        q = r['quadros']
        traj = np.array([[x['pose'][1], x['pose'][2]] for x in q])
        for x in q[::2]:
            ax.plot(x['xw'][x['alcance'] & x['verde']], x['yw'][x['alcance'] & x['verde']], '.', color='#2e7d32', ms=2.5, alpha=0.18)
            ax.plot(x['xw'][x['alcance'] & ~x['verde']], x['yw'][x['alcance'] & ~x['verde']], '.', color='#c62828', ms=2.5, alpha=0.18)
        for t in r['conf']:   # cones que persistem >= 4 deteccoes: o mapa de cones (posicao media, cor da maioria)
            xs, ys = zip(*[(q[f]['xw'][j], q[f]['yw'][j]) for f, j in t['dets']])
            verde = np.mean([q[f]['verde'][j] for f, j in t['dets']]) > 0.5
            ax.plot(np.median(xs), np.median(ys), '^' if verde else 'v', color='#2e7d32' if verde else '#c62828', ms=6, mec='k', mew=0.5)
        for x in q[::6]:
            if x['arco'] is not None and x['medida'] is not None:
                ax.plot(*arco_mundo(x['arco'], x['pose']), '-', color=COR_FONTE[x['fonte']], lw=1.2, alpha=0.8)
        ax.plot(traj[:, 0], traj[:, 1], 'k-', lw=1.8, label='carro (odometro + giroscopio)')
        ax.plot(*traj[0], 'ko', ms=7)
        n_ok = np.mean([x['medida'] is not None for x in q])
        ax.set_title(f'{run}: {100 * n_ok:.0f}% dos quadros com corredor lido', fontsize=9)
        ax.set_aspect('equal')
        ax.set_xlabel('x do odometro (m)')
        ax.set_ylabel('y (m)')
    axs[0, 0].plot([], [], '-', color=COR_FONTE[0], label='centro lido (do quadro)')
    axs[0, 0].plot([], [], '-', color=COR_FONTE[1], label='centro lido (do mapa)')
    axs[0, 0].plot([], [], '^', color='#2e7d32', mec='k', label='cone verde (trilha >= 4 deteccoes)')
    axs[0, 0].plot([], [], 'v', color='#c62828', mec='k', label='cone vermelho')
    axs[0, 0].legend(fontsize=7, loc='best')
    fig.suptitle('O que o carro "enxerga" e o caminho que computa: vista de cima no referencial do odometro (replay do video real, main.py de hoje)\n'
                 'pontos claros = todas as deteccoes; marcadores = cones que persistem; curvas = o centro do corredor lido a cada 6 quadros (~0,6 s)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=105)
    plt.close(fig)


def fig_tempo(res, arquivo, runs=('20261029_235020', '20261030_002315')):
    fig, axs = plt.subplots(5, len(runs), figsize=(8 * len(runs), 11.5), sharex='col')
    for c, run in enumerate(runs):
        s = serie(run, res)
        a0, a1, a2, a3, a4 = axs[:, c]
        a0.plot(s['t'], s['ncor'][:, 0], color='#2e7d32', lw=1.3, label='verdes ao alcance (0,2 a 5 m)')
        a0.plot(s['t'], s['ncor'][:, 1], color='#c62828', lw=1.3, label='vermelhos')
        a0.axhline(3, color='k', ls=':', lw=0.8)   # CONE_MIN_PONTOS
        a0.set_ylabel('cones em vista\n(pontilhado = minimo p/ medir)')
        a0.legend(fontsize=7, loc='upper right')
        a0.set_title(run, fontsize=10)
        ok = np.isfinite(s['e'])
        for tt, o, f in zip(s['t'], ok, s['fonte']):
            a1.axvspan(tt - 0.05, tt + 0.05, color=('#d0d0d0' if not o else COR_FONTE[f]), lw=0)
        a1.set_yticks([])
        a1.set_ylabel('corredor lido?')
        a1.text(0.01, 0.5, 'azul = do quadro | laranja = do mapa | cinza = sem medida', transform=a1.transAxes, fontsize=7, va='center')
        lat = s['lat']
        a2.plot(lat['t'], 100 * lat['e_med'], color='0.6', lw=1.2, label='logado no carro (codigo da epoca)')
        a2.plot(s['t'], 100 * s['e'], '.', color='#009E73', ms=4, label='lido hoje (replay)')
        a2.set_ylabel('e (cm)')
        a2.axhline(0, color='k', lw=0.5)
        a2.legend(fontsize=7)
        a3.plot(lat['t'], np.degrees(lat['psi_e_med']), color='0.6', lw=1.2)
        a3.plot(s['t'], np.degrees(s['psi']), '.', color='#009E73', ms=4)
        a3.set_ylabel('psi_e (graus)')
        a3.axhline(0, color='k', lw=0.5)
        a4.plot(lat['t'], np.degrees(lat['st']), color='0.6', lw=1.2, label='esterco logado (carro)')
        a4.plot(s['P'][:, 0], np.degrees(s['P'][:, 4]), color='#D55E00', lw=1.1, label='Stanley com o estado previsto de hoje (replay)')
        a4.axhspan(-20, -19, color='r', alpha=0.2)
        a4.axhspan(19, 20, color='r', alpha=0.2, label='batente (+-20)')
        a4.set_ylabel('esterco (graus)')
        a4.set_xlabel('t (s)')
        a4.legend(fontsize=7, loc='upper right')
    fig.suptitle('Linha do tempo: cones em vista, corredor lido (replay de hoje) contra o que o carro logou na epoca, e o esterco que o Stanley mandaria\n'
                 '(malha aberta: o carro real nao seguiria a mesma trajetoria; serve para ver DISPONIBILIDADE e SALTOS da leitura)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=100)
    plt.close(fig)


def fig_quadros(res, arquivo, run='20261030_002315'):
    r = res[run]
    q = r['quadros']
    m = RM.modulo(True, F.H[run], HORIZONTE_AUTO=False)
    Hi = np.linalg.inv(m.H_CHAO)
    s = serie(run, res)
    ok = np.flatnonzero(np.isfinite(s['e']))
    escolhe = list(ok[np.linspace(0, len(ok) - 1, 6).astype(int)[[1, 2, 3, 4]]])
    mapa = np.flatnonzero((s['fonte'] == 1) & np.isfinite(s['e']))
    nada = [i for i in np.flatnonzero(~np.isfinite(s['e'])) if q[i]['t'] > 3.0 and q[i]['alcance'].sum() >= 1]
    if len(mapa):
        escolhe.append(mapa[len(mapa) // 2])
    if nada:
        escolhe.append(nada[len(nada) // 2])
    escolhe = sorted(escolhe[:6], key=lambda i: q[i]['t'])
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))
    for ax, i in zip(axs.ravel(), escolhe):
        x = q[i]
        ax.imshow(MF.quadro_video(run, x['t']))
        for k, (u0, v0, w, h) in enumerate(x['caixa']):
            ax.add_patch(plt.Rectangle((u0, v0), w, h, fill=False, ec='#2e7d32' if x['verde'][k] else '#c62828', lw=1.6 if x['alcance'][k] else 0.6, ls='-' if x['alcance'][k] else ':'))
        if x['arco'] is not None and x['medida'] is not None:
            gx = np.linspace(0.3, 3.2, 40)
            s_, p_, k_ = x['arco']
            f = s_ + p_ * gx + k_ * gx * gx
            gy = f if abs(k_) < 1e-6 else (1 - np.sqrt(np.maximum(1 - 4 * k_ * f, 0))) / (2 * k_)
            pix = Hi @ np.vstack([gx, gy, np.ones_like(gx)])
            ax.plot(pix[0] / pix[2], pix[1] / pix[2], '-', color='yellow', lw=3, label='centro lido')
            e, psi, c = x['medida']
            delta = np.degrees(s['delta'][i])
            txt = f"{'MAPA' if x['fonte'] else 'quadro'}: e {100 * e:+.0f} cm, psi {np.degrees(psi):+.0f} gr -> esterco {delta:+.0f} gr"
        else:
            txt = 'SEM MEDIDA: o carro segura a previsao e o fuzzy freia'
        ax.set_title(f"t {x['t']:.1f} s, v {s['v'][i]:.2f} m/s, {x['alcance'].sum()} cones ao alcance | {txt}", fontsize=8)
        ax.set_xlim(0, 640)
        ax.set_ylim(480, 150)
        ax.axis('off')
    fig.suptitle(f'{run}: o que a visao ve (caixas; pontilhado = fora do alcance), o centro do corredor que o ajuste computa (amarelo) e o esterco resultante', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=100)
    plt.close(fig)


def fig_stanley(res, arquivo):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2))
    e = np.linspace(-0.4, 0.4, 400)
    for v, c in ((0.3, '#0072B2'), (0.5, '#009E73'), (0.7, '#D55E00')):
        d = np.degrees(np.clip(np.arctan(K_STANLEY * e / (K_SOFT + v)), -BATENTE, BATENTE))
        a.plot(100 * e, d, color=c, lw=2, label=f'v = {v} m/s')
        e_sat = np.tan(BATENTE) * (K_SOFT + v) / K_STANLEY
        a.axvline(100 * e_sat, color=c, ls=':', lw=1)
        a.text(100 * e_sat + 1, -17 - 3 * (v - 0.3) * 10, f'{100 * e_sat:.0f} cm', color=c, fontsize=8)
    a.set_xlabel('e lido (cm), com psi_e = 0')
    a.set_ylabel('esterco do Stanley (graus)')
    a.set_title('lei de direcao do main.py: o batente (+-20) chega com ~8 a 15 cm de erro', fontsize=10)
    a.legend()
    a.axhline(0, color='k', lw=0.5)
    todos_e, pulos = [], []
    for run in F.RUNS:
        s = serie(run, res)
        ok = np.isfinite(s['e'])
        todos_e.append(np.abs(s['e'][ok]))
        pulos.append(np.abs(np.diff(s['e'][ok])))
    for dados, rot, c in ((np.concatenate(todos_e), '|e| lido', '#009E73'), (np.concatenate(pulos), 'pulo de e entre duas medidas seguidas (~0,1 s)', '#D55E00')):
        x = np.sort(dados) * 100
        b.plot(x, np.arange(1, len(x) + 1) / len(x), color=c, lw=2, label=rot)
    b.axvline(100 * np.tan(BATENTE) * (K_SOFT + 0.5) / K_STANLEY, color='k', ls=':', label='e que satura a v = 0,5 m/s')
    b.set_xlim(0, 60)
    b.set_xlabel('cm')
    b.set_ylabel('fracao das medidas')
    b.set_title('o que o carro leu de verdade (6 corridas reais, replay de hoje)', fontsize=10)
    b.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=105)
    plt.close(fig)
    print(f"mediana |e| lido {100 * np.median(np.concatenate(todos_e)):.1f} cm; |e| > 11 cm em {100 * np.mean(np.concatenate(todos_e) > 0.109):.0f}% das medidas; pulo mediano {100 * np.median(np.concatenate(pulos)):.1f} cm, pulo > 11 cm em {100 * np.mean(np.concatenate(pulos) > 0.109):.0f}%")


if __name__ == '__main__':
    res = pickle.load(open(AQUI / 'rotulos' / 'cones_falsos_reais.pkl', 'rb'))
    tabela(res)
    fig_topo(res, '23_visao_real_topo.png')
    fig_tempo(res, '24_visao_real_linha_tempo.png')
    fig_quadros(res, '25_visao_real_quadros.png')
    fig_stanley(res, '26_stanley_saturacao.png')
    print('figuras 23 a 25 gravadas')
