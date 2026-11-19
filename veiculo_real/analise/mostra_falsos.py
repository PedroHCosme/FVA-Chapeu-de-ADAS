# -*- coding: utf-8 -*-
"""Imagens reais dos casos que cones_falsos_reais.py marcou (fora do corredor persistente, cor inconsistente, troca suspeita) e das trilhas CURTAS (falsos transitorios).
Rodar depois de cones_falsos_reais.py, de veiculo_real/analise:  python mostra_falsos.py   -> figuras_chaves/21_falsos_exemplos.png, 22_falsos_resumo.png"""
import pickle
from pathlib import Path

import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import compara_controle as C
import cones_falsos_reais as F

AQUI = Path(__file__).resolve().parent


def quadro_video(run, t, cache={}):
    if run not in cache:
        pasta = C.ROXO / run
        cache[run] = ([f.to_ndarray(format='rgb24') for f in av.open(str(pasta / 'camera.mp4')).decode(video=0)], np.genfromtxt(pasta / 'video_timestamps.csv', delimiter=',', names=True)['t'])
    frames, ts = cache[run]
    return frames[int(np.argmin(np.abs(ts[:len(frames)] - t)))]


def casos(res):
    out = []
    for run, r in res.items():
        q = r['quadros']
        for t in r['fora'][:2]:
            f, j = t['dets'][len(t['dets']) // 2]
            out.append((run, f, j, 'fora do corredor persistente'))
        for t in sorted(r['mistas'], key=lambda t: -len(t['dets']))[:1]:
            f, j = t['dets'][len(t['dets']) // 2]
            out.append((run, f, j, 'cor inconsistente na trilha'))
        k = [(f, j) for f, qq in enumerate(q) for j in range(len(qq['x'])) if np.isfinite(qq['d_own'][j]) and qq['d_other'][j] < F.D_OK and qq['d_own'][j] > F.D_FORA]
        if k:
            out.append((run, *k[len(k) // 2], 'troca suspeita (na fileira da outra cor)'))
    return out


def desenha(ax, res, run, f, j, rotulo):
    q = res[run]['quadros'][f]
    img = quadro_video(run, q['t'])
    ax.imshow(img)
    for k, (u0, v0, w, h) in enumerate(q['caixa']):
        cor = '#2e7d32' if q['verde'][k] else '#c62828'
        ax.add_patch(plt.Rectangle((u0, v0), w, h, fill=False, ec='yellow' if k == j else cor, lw=3.5 if k == j else 1.5))
    ax.set_title(f"{run[-6:]} t {q['t']:.1f} s: {rotulo}\ncone {'VERDE' if q['verde'][j] else 'VERMELHO'} x {q['x'][j]:.1f} m (amarelo)", fontsize=8)
    ax.axis('off')


if __name__ == '__main__':
    res = pickle.load(open(AQUI / 'rotulos' / 'cones_falsos_reais.pkl', 'rb'))
    cs = casos(res)
    n = len(cs)
    cols = 3
    fig, axs = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(15, 3.9 * np.ceil(n / cols)))
    for ax in np.ravel(axs):
        ax.axis('off')
    for ax, (run, f, j, rot) in zip(np.ravel(axs), cs):
        desenha(ax, res, run, f, j, rot)
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / '21_falsos_exemplos.png', dpi=100)
    plt.close(fig)
    print(n, 'exemplos')
    print(f"{'corrida':17s} trilhas curtas (<4 deteccoes ou <0,3 s): trilhas, deteccoes, % das deteccoes")
    for run, r in res.items():
        curtas = [t for t in r['trilhas'] if t not in r['conf']]
        dc = sum(len(t['dets']) for t in curtas)
        print(f"{run:17s} {len(curtas):4d} {dc:5d} {100 * dc / max(r['n_det'], 1):5.1f}%")
