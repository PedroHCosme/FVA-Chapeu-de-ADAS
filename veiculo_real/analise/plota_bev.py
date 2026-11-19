# -*- coding: utf-8 -*-
"""Figura 16: (esq.) quanto o BEV erra a distancia por linha de horizonte errada (calculo exato da homografia do main.py);
(dir.) largura do corredor lida no chao vs distancia em 6 corridas reais, 3 horizontes (saida de bev_real.py).
Rodar de veiculo_real/analise depois de bev_real.py:  python plota_bev.py   -> figuras_chaves/16_bev_validacao.png"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import replay_mapa as R
from bev_real import FAIXAS, RUNS

AQUI = Path(__file__).resolve().parent
COR = {'fixo 100': '#7f7f7f', 'fixo final': '#E69F00', 'auto': '#009E73'}   # Okabe-Ito
H0 = 140.0


def erro_distancia():
    m = R.modulo(False, H0)
    Hi = np.linalg.inv(m.H_CHAO)
    dist = np.arange(0.5, 4.01, 0.1)
    linhas = []
    for x in dist:
        u, v, w = Hi @ [x, 0.0, 1.0]
        linhas.append((u / w, v / w))
    saida = {}
    for d in (-10, -5, -3, 3, 5, 10):
        m.LINHA_HORIZONTE = H0 + d
        H = m.homografia_pinhole()
        e = []
        for (u, v) in linhas:
            p = H @ [u, v, 1.0]
            e.append(100.0 * (p[0] / p[2] / 1.0) / 1.0)
        saida[d] = np.array(e) / 100.0
    return dist, saida


def chave(nome):
    return 'fixo 100' if nome == 'fixo 100' else 'auto' if nome.startswith('auto') else 'fixo final'


if __name__ == '__main__':
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
    dist, saida = erro_distancia()
    cmap = {-10: '#0072B2', -5: '#56B4E9', -3: '#a6d4f0', 3: '#f2c08b', 5: '#E69F00', 10: '#D55E00'}
    for d, x in saida.items():
        ax_a.plot(dist, 100 * (x / dist - 1.0), color=cmap[d], lw=2, label=f'{d:+d} linhas')
    ax_a.axhline(0, color='k', lw=0.6)
    ax_a.set_xlabel('distancia verdadeira ao chao (m)')
    ax_a.set_ylabel('erro de escala do chao no BEV (%): distancia e largura erram igual')
    ax_a.set_title(f'Horizonte errado em N linhas (verdadeiro = {H0:.0f}): o chao inteiro estica ou encolhe', fontsize=10)
    ax_a.legend(fontsize=8, title='erro do horizonte', ncol=2)
    centros = [(lo + hi) / 2 for lo, hi in FAIXAS]
    cores_corr = plt.cm.tab10(np.linspace(0, 1, 10))
    pk = pickle.load(open(AQUI / 'rotulos' / 'bev_real.pkl', 'rb'))
    for i, run in enumerate(RUNS):
        for (r, nome), res in pk.items():
            if r != run or res is None:
                continue
            k = chave(nome)
            pts = [(c, 100 * mm) for c, (n, mm, q1, q3) in zip(centros, res['faixas']) if n >= 10 and np.isfinite(mm)]
            if len(pts) >= 2:
                xs, ys = zip(*pts)
                ax_b.plot(np.array(xs) + (i - 2.5) * 0.015, np.array(ys) + 0 * i, '-o', ms=3.5, lw=1.4, color=COR[k], alpha=0.85)
    for k, c in COR.items():
        ax_b.plot([], [], '-o', color=c, label={'fixo 100': 'horizonte fixo em 100 (valor inicial)', 'fixo final': 'fixo no valor aprendido no FIM da corrida', 'auto': 'automatico (como o main.py roda)'}[k])
    ax_b.set_xlabel('distancia a frente (m)')
    ax_b.set_ylabel('largura do corredor lida no chao (cm)')
    ax_b.set_ylim(0, 190)
    ax_b.set_title('Corredor real em quadros retos (6 corridas, cada linha = uma corrida; so faixas com >= 10 cones)\nse o chao estiver certo, a largura e constante com a distancia', fontsize=10)
    ax_b.legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / '16_bev_validacao.png', dpi=110)
    print('gravado')
