# -*- coding: utf-8 -*-
"""Video do caminho ATUAL x NOVO sobre uma corrida gravada (malha aberta): camera ao lado da vista de cima no referencial do carro.
Magenta = atual (replay), amarelo = novo (fva_car/caminho.py), branco = meio do gabarito (nao e verdade de campo).
Rodar de veiculo_real/analise:  python video_caminho.py 20261030_044903 [mais corridas]   -> figuras_chaves/novo_<hhmmss>.mp4"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import gabarito as G
import replay_mapa as R

AQUI = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('caminho', AQUI.parent / 'fva_car' / 'caminho.py')
C = importlib.util.module_from_spec(_s)
_s.loader.exec_module(C)
LADO, PPM = 640, 160   # px da vista de cima; px por metro (4 m x 4 m: de -0,8 a 3,2 m a frente)


def px(x, y):
    return [(LADO / 2 - b * PPM, LADO - (a + 0.8) * PPM) for a, b in zip(x, y)]


def linha(d, x, y, cor, larg):
    ok = np.isfinite(x) & np.isfinite(y)
    for a, b in zip(np.flatnonzero(ok[:-1] & ok[1:]), np.flatnonzero(ok[:-1] & ok[1:]) + 1):
        d.line(px(x[[a, b]], y[[a, b]]), fill=cor, width=larg)


def main(run):
    import av
    g = G.constroi(run)
    Q, D = g['Q'], g['D']
    imagens = {}
    R.roda(run, True, gancho=lambda m, img, t, medida: imagens.__setitem__(round(t, 3), img[..., ::-1]), PSI_MAX_CONES=np.deg2rad(40.0))
    pl, co = C.Planejador(), C.Condutor()
    cont = av.open(str(AQUI / 'figuras_chaves' / f'novo_{run[9:]}.mp4'), 'w')
    fluxo = cont.add_stream('libx264', rate=8)
    fluxo.width, fluxo.height, fluxo.pix_fmt = 2 * LADO, LADO, 'yuv420p'
    s = G.trajeto(Q)[0]
    for i, q in enumerate(Q):
        t, pose, v = q[0], tuple(q[1:4]), q[7]
        det = D[D[:, 0] == i]
        res = pl.quadro(det[:, 1], det[:, 2], det[:, 3] > 0.5, pose, t)
        lei = co.ciclo(res, pose, v, t)
        topo = Image.new('RGB', (LADO, LADO), (30, 30, 30))
        d = ImageDraw.Draw(topo)
        for x in range(0, 4):
            d.line(px([x, x], [-2, 2]), fill=(60, 60, 60))
            d.text(px([x], [1.95])[0], f'{x} m', fill=(130, 130, 130))
        k = (g['grade'] >= s[i] - 1.0) & (g['grade'] <= s[i] + 4.0)
        cx, cy = G.no_carro(q[1:4], g['centro'][k, 0], g['centro'][k, 1])
        linha(d, cx, cy, (255, 255, 255), 2)
        if np.isfinite(q[4]):
            x = np.arange(0.0, 2.51, 0.1)
            linha(d, x, q[4] + x * np.tan(q[5]) + q[6] * x ** 2, (255, 0, 255), 4)
        if len(res.pts) > 1:
            p = C.para_carro(pose, res.pts)
            linha(d, p[:, 0], p[:, 1], (255, 220, 0), 4)
        for a, b, verde in det[:, 1:4]:
            (u, w), = px([a], [b])
            d.ellipse([u - 6, w - 6, u + 6, w + 6], fill=(0, 200, 80) if verde > 0.5 else (230, 50, 50))
        d.polygon(px([0.08, -0.40, -0.40, 0.08], [0.125, 0.125, -0.125, -0.125]), outline=(200, 200, 200))
        estado = ('SEM CAMINHO (freia)', 'caminho deste quadro', 'caminho guardado')[lei.estado]
        d.text((8, 8), f'{run[9:]}  t = {t:5.1f} s  v = {v:.2f} m/s', fill=(255, 255, 255))
        d.text((8, 24), f'novo: {estado}   v max {lei.v_max:.2f} m/s   comprimento {lei.L:.1f} m', fill=(255, 220, 0))
        d.text((8, 40), 'atual: ' + ('com medida' if np.isfinite(q[4]) else 'sem medida neste quadro'), fill=(255, 0, 255))
        tela = Image.new('RGB', (2 * LADO, LADO))
        if round(t, 3) in imagens:
            cam = Image.fromarray(np.ascontiguousarray(imagens[round(t, 3)]))
            tela.paste(cam.resize((LADO, int(cam.height * LADO / cam.width))), (0, 80))
        tela.paste(topo, (LADO, 0))
        if i == len(Q) // 3:
            tela.save(AQUI / 'figuras_chaves' / f'novo_{run[9:]}.png')
        for pacote in fluxo.encode(av.VideoFrame.from_ndarray(np.asarray(tela), format='rgb24')):
            cont.mux(pacote)
    for pacote in fluxo.encode():
        cont.mux(pacote)
    cont.close()
    print(f'figuras_chaves/novo_{run[9:]}.mp4: {len(Q)} quadros')


if __name__ == '__main__':
    for r in sys.argv[1:] or ['20261030_044903']:
        main(r)
