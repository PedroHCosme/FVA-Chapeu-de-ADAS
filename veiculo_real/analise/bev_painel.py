# -*- coding: utf-8 -*-
"""Vista de depuracao do video (VIDEO_BEV): quadro com os cones/corredor do main.py + o painel_bev() DO main.py ao lado, em corrida real.
Rodar de veiculo_real/analise:  python bev_painel.py [corrida] [t_ini t_fim]
Grava figuras_chaves/15_bev_painel.png (6 instantes) e figuras_chaves/bev_painel.mp4 (o trecho inteiro, 1 quadro processado por quadro do video).
Legenda do painel: quadrado cheio = cone visto neste quadro, quadrado vazado = cone do mapa (na pose da captura), magenta = corredor medido,
ciano = fita/prevista; linhas cinza = grade de 1 m, eixo do carro no meio; escuro = fora do chao visivel (acima do horizonte / fora do quadro)."""
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import replay_mapa as R

AQUI = Path(__file__).resolve().parent
RUN = sys.argv[1] if len(sys.argv) > 1 else '20261030_002315'
T_INI, T_FIM = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.0, 21.0)
quadros = []


def gancho(m, img, t, medida):
    car = types.SimpleNamespace(t=t)
    vis = img.copy()
    xs = np.arange(0.3, m.X_MAX_CONES, 0.05)
    m._desenha_pontos(vis, xs, np.zeros(len(xs)), m.COR_EIXO)
    vis[[m.CONE_LINHAS[0]]] = m.COR_FAIXA
    m._desenha_cones(vis, *m._estado.get('desenho_cones', ([], None)), xs)
    m.VIDEO_BEV = False
    pan = m.painel_bev(img, car, vis.shape[0])
    quadro = np.hstack([vis, pan])[..., ::-1]   # BGR -> RGB
    im = Image.fromarray(np.ascontiguousarray(quadro))
    txt = f"t {t:5.2f} s  horizonte {m.LINHA_HORIZONTE:.0f}  cones {len(m._estado['desenho_cones'][0])}  mapa {m._estado.get('n_total', len(m._estado.get('mapa', ())))}  "
    txt += 'medida ' + ('ok' if medida is not None else 'NENHUMA')
    ImageDraw.Draw(im).text((8, 8), txt, fill=(255, 255, 0))
    quadros.append((t, np.asarray(im)))


if __name__ == '__main__':
    R.roda(RUN, True, T_INI, T_FIM, gancho=gancho)
    print(len(quadros), 'quadros')
    import av
    h, w = quadros[0][1].shape[:2]
    cont = av.open(str(AQUI / 'figuras_chaves' / 'bev_painel.mp4'), 'w')
    fluxo = cont.add_stream('libx264', rate=12)
    fluxo.width, fluxo.height, fluxo.pix_fmt = w - w % 2, h - h % 2, 'yuv420p'
    for t, q in quadros:
        for pacote in fluxo.encode(av.VideoFrame.from_ndarray(q[:fluxo.height, :fluxo.width], format='rgb24')):
            cont.mux(pacote)
    for pacote in fluxo.encode():
        cont.mux(pacote)
    cont.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    alvo = [14.0, 15.5, 17.0, 18.0, 19.0, 20.0]
    fig, ax = plt.subplots(3, 2, figsize=(16, 13))
    for a, t0 in zip(ax.ravel(), alvo):
        t, q = min(quadros, key=lambda p: abs(p[0] - t0))
        a.imshow(q)
        a.axis('off')
    fig.suptitle(f'Vista de depuracao (painel BEV do main.py ao lado do quadro), corrida real {RUN}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(AQUI / 'figuras_chaves' / '15_bev_painel.png', dpi=90)
    print('gravado')
