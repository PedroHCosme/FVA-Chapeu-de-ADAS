# -*- coding: utf-8 -*-
"""Quadros REAIS da corrida 20261030_002315 (a do travamento na curva): o que o main.py de hoje enxerga em cada um, contra o que o carro registrou.
Rodar de veiculo_real/analise:  python plota_trava_real.py   (grava figuras_chaves/10_trava_real.png)
Replay com o carro de mentira (v e giroscopio do car.csv): nos quadros com o carro PARADO (>= 18,5 s) o estado do carro nao muda, entao a leitura vale
como o que o codigo de hoje leria no mesmo lugar; nos quadros em movimento ela e so uma comparacao."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import compara_controle as C
import replay_mapa as R

RUN = '20261030_002315'
INSTANTES = [14.0, 16.0, 17.0, 17.75, 18.53, 19.99]
VERDE, VERMELHO, MAGENTA = '#2e7d32', '#c62828', '#d81b60'
guardado = {}


def gancho(m, img, t, medida):
    alvo = min(INSTANTES, key=lambda a: abs(a - t))
    if abs(alvo - t) < 0.07 and alvo not in guardado:
        cones, arco = m._estado['desenho_cones']
        guardado[alvo] = dict(t=t, img=img[..., ::-1].copy(), cones=[dict(c) for c in cones], arco=arco, medida=medida, fonte=m._estado.get('fonte_mapa', 0),
                              n_mapa=m._estado.get('n_mapa', 0), Hinv=np.linalg.inv(m.H_CHAO), xs=np.arange(0.3, m.X_MAX_CONES, 0.05))


def curva_em_pixels(g):
    s, p, k = g['arco']
    xs = g['xs']
    a = s + p * xs + k * xs * xs
    d = 1.0 - 4.0 * k * a
    ok = d >= 0
    y = 2.0 * a[ok] / (1.0 + np.sqrt(d[ok]))
    u, v, w = g['Hinv'] @ np.vstack([xs[ok], y, np.ones(ok.sum())])
    return u / w, v / w


if __name__ == '__main__':
    R.roda(RUN, True, 0.0, 22.0, gancho=gancho)
    lat = np.genfromtxt(C.ROXO / RUN / 'lateral.csv', delimiter=',', names=True)
    fig, eixos = plt.subplots(2, 3, figsize=(15, 8.6))
    for ax, alvo in zip(eixos.ravel(), INSTANTES):
        g = guardado[alvo]
        ax.imshow(g['img'])
        for c in g['cones']:
            cor = VERMELHO if c['cor'] == 'vermelho' else VERDE
            ax.add_patch(plt.Rectangle((c['u0'], c['v0']), c['largura'], c['altura'], fill=False, ec=cor, lw=1.8))
        if g['arco'] is not None:
            u, v = curva_em_pixels(g)
            ax.plot(u, v, '-', color=MAGENTA, lw=2.4)
            hoje = f"main.py de hoje:   e {100 * g['medida'][0]:+.0f} cm, psi {np.degrees(g['medida'][1]):+.0f} graus"
        else:
            hoje = 'main.py de hoje:   SEM MEDIDA'
        i = np.searchsorted(lat['t'], alvo + 0.1)
        velho = f"carro na corrida: e {100 * lat['e_med'][i]:+.0f} cm, psi {np.degrees(lat['psi_e_med'][i]):+.0f} graus"
        alt, larg = g['img'].shape[:2]
        ax.set_xlim(0, larg)
        ax.set_ylim(alt, 0)
        ax.set_title(f"t = {g['t']:.2f} s: {len(g['cones'])} cones no quadro, {g['n_mapa']:.0f} no mapa\n{hoje}\n{velho}", fontsize=10, loc='left')
        ax.axis('off')
    fig.suptitle(f"Corrida {RUN} (travou na curva): cones detectados (caixas verde/vermelha) e centro do corredor (magenta), com o main.py de hoje.\n"
                 "O carro parou em ~18 s e ficou parado; so a fileira verde aparece na curva (a vermelha sai do campo da camera pela direita).", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    saida = Path(__file__).resolve().parent / 'figuras_chaves' / '10_trava_real.png'
    fig.savefig(saida, dpi=110)
    print('gravado', saida)
