# -*- coding: utf-8 -*-
"""Bird's eye view (vista de cima) dos quadros reais, com a MESMA homografia do main.py (H_CHAO: pixel -> chao). Rodar de veiculo_real/analise:  python bev.py
Grava figuras_chaves/14_bev.png (quadro, vista de cima, cones/corredor do main.py) e imprime o que a vista de cima faz com a resolucao e com a altura dos cones.
Nao e um detector: e a avaliacao da ideia do professor (transformar a imagem inteira em vista de cima) antes de construir qualquer coisa."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import compara_controle as C
import replay_mapa as R

RES = 0.01                       # m por pixel da vista de cima
X0, X1, Y0, Y1 = 0.3, 4.0, -1.6, 1.6
RUN, INSTANTES = '20261030_002315', [14.0, 16.0, 17.75, 19.99]
guardado = {}


def bev(img, Hinv):
    # amostragem por vizinho mais proximo: cada celula (x, y) do chao busca o pixel da imagem; fora do quadro = branco
    xs, ys = np.arange(X0, X1, RES), np.arange(Y1, Y0, -RES)
    gy, gx = np.meshgrid(ys, xs)   # linhas = x (de perto para longe), colunas = y (da esquerda do carro para a direita)
    u, v, w = Hinv @ np.vstack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
    u, v = np.round(u / w).astype(int), np.round(v / w).astype(int)
    dentro = (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
    saida = np.full((gx.size, 3), 255, np.uint8)
    saida[dentro] = img[v[dentro], u[dentro]]
    return saida.reshape(gx.shape + (3,)), dentro.reshape(gx.shape)


def gancho(m, img, t, medida):
    alvo = min(INSTANTES, key=lambda a: abs(a - t))
    if abs(alvo - t) < 0.07 and alvo not in guardado:
        cones, arco = m._estado['desenho_cones']
        x, y, verde = m._cones_no_chao(cones)
        guardado[alvo] = dict(t=t, img=img[..., ::-1].copy(), x=x, y=y, verde=verde, arco=arco, medida=medida, Hinv=np.linalg.inv(m.H_CHAO), H=m.H_CHAO,
                              altura_camera=m.ALTURA_CAMERA, LH=m.LINHA_HORIZONTE)


def resolucao(H):
    # centimetros de chao por pixel da imagem, na direcao do avanco e na lateral, a cada distancia
    Hi = np.linalg.inv(H)
    saida = []
    for x in (0.5, 1.0, 2.0, 3.0, 4.0):
        u, v, w = Hi @ [x, 0.0, 1.0]
        u, v = u / w, v / w
        x_v, _, _ = (H @ [u, v + 1.0, 1.0]) / (H @ [u, v + 1.0, 1.0])[2]
        _, y_u, _ = (H @ [u + 1.0, v, 1.0]) / (H @ [u + 1.0, v, 1.0])[2]
        saida.append((x, 100 * abs(x_v - x), 100 * abs(y_u)))
    return saida


if __name__ == '__main__':
    R.roda(RUN, True, 0.0, 21.0, gancho=gancho)
    g0 = next(iter(guardado.values()))
    h_cam = g0['altura_camera']
    print(f"altura da camera {100 * h_cam:.1f} cm, horizonte na linha {g0['LH']:.0f}")
    print('resolucao do chao por pixel da imagem (cm/pixel): distancia | no avanco (1 linha) | lateral (1 coluna)')
    for x, dv, du in resolucao(g0['H']):
        print(f'   {x:3.1f} m | {dv:5.2f} | {du:5.2f}')
    print(f"cone de 17 cm visto da camera a {100 * h_cam:.0f} cm: a ponta cai no chao a {1 / (1 - 0.17 / h_cam):.1f}x a distancia do pe "
          f"(um cone a 1,0 m vira um risco de 1,0 a {1 / (1 - 0.17 / h_cam):.1f} m na vista de cima)")
    fig, ax = plt.subplots(2, len(INSTANTES), figsize=(4.4 * len(INSTANTES), 11), gridspec_kw=dict(height_ratios=[1, 1.9]))
    for k, alvo in enumerate(INSTANTES):
        g = guardado[alvo]
        ax[0, k].imshow(g['img'])
        ax[0, k].set_title(f"t = {g['t']:.2f} s", fontsize=10)
        ax[0, k].axis('off')
        vista, _ = bev(g['img'], g['Hinv'])
        ax[1, k].imshow(vista, extent=(-Y1, -Y0, X0, X1), origin='lower', aspect='equal')   # eixo horizontal = -y (esquerda do carro a esquerda)
        for xx, yy, vd in zip(g['x'], g['y'], g['verde']):
            ax[1, k].plot(-yy, xx, 'o', ms=9, mfc='none', mec='#2e7d32' if vd else '#c62828', mew=2.2)
        if g['arco'] is not None:
            s, p, kk = g['arco']
            xs = np.arange(0.3, 4.0, 0.05)
            a = s + p * xs + kk * xs * xs
            d = 1.0 - 4.0 * kk * a
            ok = d >= 0
            ax[1, k].plot(-(2.0 * a[ok] / (1.0 + np.sqrt(d[ok]))), xs[ok], '-', color='#d81b60', lw=2.4)
        ax[1, k].set_xlabel('esquerda  <-  y (m)  ->  direita')
        ax[1, k].set_ylabel('x a frente (m)' if k == 0 else '')
    fig.suptitle("Vista de cima (bird's eye) de quadros reais da curva, mesma homografia do main.py, 1 cm por pixel. Circulos = pe de cada cone que o main.py usa; "
                 "magenta = centro do corredor.\nO cone, que e um objeto em pe, vira um risco que se alonga para longe; a resolucao cai com a distancia (ver impressao do script).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    saida = Path(__file__).resolve().parent / 'figuras_chaves' / '14_bev.png'
    fig.savefig(saida, dpi=100)
    print('gravado', saida)
