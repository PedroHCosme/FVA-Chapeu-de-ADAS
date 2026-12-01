# -*- coding: utf-8 -*-
"""Video de diagnostico de uma corrida de cones: camera com os cones detectados | vista de cima | numeros | graficos da corrida inteira.
  MAGENTA = corredor que o main.py DO DISCO tira deste quadro (replay no PC, malha aberta)
  AMARELO = corredor que o carro REALMENTE usou (lateral.csv: e, psi; sem curvatura, que nao esta no log)
  BRANCO  = para onde o carro vai com o esterco comandado (x 0,75, o ganho medido do esterco)
  quadrado cheio = cone visto neste quadro | vazado = cone guardado no mapa
Rodar de veiculo_real/analise:  python video_diagnostico.py 20261030_044903 [mais corridas]
Grava figuras_chaves/diag_<corrida>.mp4 e imprime quanto o replay concorda com o log."""
import io
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import replay_mapa as R

AQUI = Path(__file__).resolve().parent
GANHO_ESTERCO = 0.75
AMARELO, MAGENTA, BRANCO = (255, 220, 0), (255, 60, 255), (255, 255, 255)
FONTE = ImageFont.truetype(r'C:\Windows\Fonts\consola.ttf', 17)
GRANDE = ImageFont.truetype(r'C:\Windows\Fonts\arialbd.ttf', 24)


def graficos(lat, car):
    # 1280 x 240 com a corrida inteira; devolve a imagem e a conta t -> coluna
    fig, ax = plt.subplots(3, 1, figsize=(12.8, 2.4), dpi=100, sharex=True)
    t = lat['t']
    novo = np.r_[True, np.diff(lat['t_quadro']) != 0]
    ax[0].plot(t, 100 * lat['e'], color='#b8860b', lw=1)
    ax[0].plot(t[novo], 100 * lat['e_med'][novo], '.', color='k', ms=2)
    ax[0].set_ylabel('e [cm]', fontsize=8)
    ax[0].set_ylim(-100, 100)
    ax[1].plot(t, np.degrees(lat['st']), color='#1f77b4', lw=1)
    ax[1].set_ylabel('esterco', fontsize=8)
    ax[1].set_ylim(-22, 22)
    ax[2].plot(car['t'], car['v'], color='#2ca02c', lw=1)
    ax[2].set_ylabel('v [m/s]', fontsize=8)
    for a in ax:
        a.set_xlim(0, t[-1])
        a.tick_params(labelsize=7)
        a.grid(alpha=0.3)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.98, bottom=0.12, hspace=0.12)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    x0, x1 = (ax[0].transData.transform((s, 0))[0] for s in (0.0, t[-1]))
    plt.close(fig)
    return img, lambda s: x0 + (x1 - x0) * s / t[-1]


def renderiza(run):
    pasta = R.C.ROXO / run
    lat = np.genfromtxt(pasta / 'lateral.csv', delimiter=',', names=True)
    car = np.genfromtxt(pasta / 'car.csv', delimiter=',', names=True)
    base, coluna = graficos(lat, car)
    quadros, difs = [], []

    def gancho(m, img, t, medida):
        i = int(min(np.searchsorted(lat['t_quadro'], t - 1e-3), len(lat['t']) - 1))   # 1o ciclo do log que usou este quadro (ou o seguinte)
        v = float(np.interp(lat['t'][i], car['t'], car['v']))
        st, e, psi = lat['st'][i], lat['e'][i], lat['psi_e'][i]
        if abs(lat['t_quadro'][i] - t) < 0.06 and medida is not None:
            difs.append((abs(medida[0] - lat['e_med'][i]), abs(medida[1] - lat['psi_e_med'][i])))
        cones = m._estado['desenho_cones'][0]
        arco = m._circulo(*medida) if medida is not None else None
        xs = np.arange(0.5, 3.0, 0.03)
        vis = img.copy()
        vis[[m.CONE_LINHAS[0]]] = m.COR_FAIXA
        m._desenha_cones(vis, cones, arco, xs)
        for xx, yy, cor in ((xs, e + xs * np.tan(psi), AMARELO),):
            m._desenha_pontos(vis, xx[::2], yy[::2], cor[::-1])
        m._estado['desenho_cones'] = (cones, arco)
        fita = m._estado.pop('fita', None)
        pan = m.painel_bev(img, types.SimpleNamespace(t=t), 480)
        if fita is not None:
            m._estado['fita'] = fita
        pan = Image.fromarray(np.ascontiguousarray(pan[..., ::-1]))
        d = ImageDraw.Draw(pan)
        f = max(480 // int(round(m.BEV_ALCANCE / m.BEV_RES)), 1)
        alto = 480 - int(round(m.BEV_ALCANCE / m.BEV_RES)) * f
        px = lambda x, y: ((m.BEV_LARGURA - y) / m.BEV_RES * f, alto + (m.BEV_ALCANCE - x) / m.BEV_RES * f)
        x = np.arange(0.0, 2.0, 0.05)
        d.line([px(a, b) for a, b in zip(x, e + x * np.tan(psi))], fill=AMARELO, width=3)
        k = np.tan(GANHO_ESTERCO * st) / m.L_CARRO
        s = np.arange(0.0, 1.5, 0.05)
        d.line([px(np.sin(k * a) / k, (1 - np.cos(k * a)) / k) if abs(k) > 1e-3 else px(a, 0) for a in s], fill=BRANCO, width=2)
        tela = Image.new('RGB', (1280, 720), (20, 20, 20))
        tela.paste(Image.fromarray(np.ascontiguousarray(vis[..., ::-1])), (0, 0))
        tela.paste(pan, (640, 0))
        tela.paste(base, (0, 480))
        d = ImageDraw.Draw(tela)
        cx = coluna(lat['t'][i])
        d.line([(cx, 480), (cx, 716)], fill=(220, 0, 0), width=2)
        x0, y = 650 + pan.width, 10
        idade = lat['t'][i] - lat['t_quadro'][i]
        linhas = [f'corrida {run[9:]}', f't      {lat["t"][i]:6.1f} s', f'v      {v:6.2f} m/s', f'estercou {np.degrees(st):+5.0f} gr', '',
                  'O CARRO USOU (log)', f' e     {100 * e:+6.0f} cm', f' psi   {np.degrees(psi):+6.0f} gr', f' fator fuzzy {lat["fator"][i]:.2f}', f' cones no mapa {lat["n_mapa"][i]:.0f}', '',
                  'REPLAY deste quadro', f' cones vistos {len(cones)}',
                  (f' e     {100 * medida[0]:+6.0f} cm' if medida is not None else ' sem medida'), (f' psi   {np.degrees(medida[1]):+6.0f} gr' if medida is not None else '')]
        for texto in linhas:
            d.text((x0, y), texto, font=FONTE, fill=(230, 230, 230))
            y += 21
        avisos = []
        if lat['sem_fita'][i] > m.D_SEM_FITA or idade > 1.0:
            avisos.append('SEM MEDIDA')
        if lat['fonte_mapa'][i] == 0 and lat['t'][i] > 2:
            avisos.append('MAPA REINICIOU')
        if abs(lat['psi_e_med'][i]) > np.deg2rad(40):
            avisos.append('PSI > 40 GRAUS')
        if abs(np.degrees(st)) >= 19:
            avisos.append('BATENTE')
        for texto in avisos:
            d.text((x0, y + 4), texto, font=GRANDE, fill=(255, 80, 60))
            y += 28
        d.text((8, 458), 'amarelo = o carro usou | magenta = replay | branco = trajeto do esterco', font=FONTE, fill=AMARELO)
        quadros.append(np.asarray(tela))

    R.roda(run, True, gancho=gancho, PSI_MAX_CONES=np.deg2rad(40.0))
    import av
    saida = AQUI / 'figuras_chaves' / f'diag_{run[9:]}.mp4'
    cont = av.open(str(saida), 'w')
    fluxo = cont.add_stream('libx264', rate=10)
    fluxo.width, fluxo.height, fluxo.pix_fmt = 1280, 720, 'yuv420p'
    for q in quadros:
        for pacote in fluxo.encode(av.VideoFrame.from_ndarray(q, format='rgb24')):
            cont.mux(pacote)
    for pacote in fluxo.encode():
        cont.mux(pacote)
    cont.close()
    for k, n in enumerate((0.3, 0.6)):
        Image.fromarray(quadros[int(n * len(quadros))]).save(AQUI / 'figuras_chaves' / f'diag_{run[9:]}_{k}.png')
    d = np.array(difs)
    print(f'{saida.name}: {len(quadros)} quadros | replay x log em {len(d)} quadros: |de| mediana {100 * np.median(d[:, 0]):.0f} cm (p90 {100 * np.percentile(d[:, 0], 90):.0f}), '
          f'|dpsi| mediana {np.degrees(np.median(d[:, 1])):.0f} gr (p90 {np.degrees(np.percentile(d[:, 1], 90)):.0f})')


if __name__ == '__main__':
    for run in sys.argv[1:]:
        renderiza(run)
