# -*- coding: utf-8 -*-
"""Bancada C: o detecta_cones do disco sobre quadros reais alterados ou de outras condicoes (SPEC_SIM.md, secao 7). Rodar de veiculo_real/analise:
  python bancada_visao.py --videos                              videos de 26/11 alterados; grava rotulos/bancada.json
  python bancada_visao.py --parado PASTA --verdade cones.json   quadros parados: quantas vezes cada cone medido foi visto
  python bancada_visao.py --vazio PASTA                         pista sem cones: falsos por quadro
PASTA = quadros .png. cones.json = [{"cor": "verde", "x": 1.0, "y": 0.35}, ...] (m, a partir do eixo dianteiro, y > 0 = esquerda)"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import sim_caminho as C

NB = len(C.BX) - 1
_u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
_borra = lambda i, k: np.array(Image.fromarray(i).filter(ImageFilter.BoxBlur(((k - 1) / 2, 0))))
ALTERA = {f'ganho_{g}': (lambda i, g=g: _u8(i * g)) for g in (0.5, 0.75, 1.25, 1.5)}
ALTERA.update({f'gama_{g}': (lambda i, g=g: _u8(255 * (i / 255.0) ** g)) for g in (0.7, 1.4)})
ALTERA.update(quente=lambda i: _u8(i * [0.85, 1.0, 1.15]), frio=lambda i: _u8(i * [1.15, 1.0, 0.85]),   # BGR
              borrao_5=lambda i: _borra(i, 5), borrao_11=lambda i: _borra(i, 11),
              ruido_8=lambda i: _u8(i + np.random.default_rng(int(i[::40, ::40].sum())).normal(0, 8, i.shape)))


def detecta(img):
    m = C.disco()[0]
    return m._cones_no_chao(m.detecta_cones(img))


def faixa(x):
    return np.clip(np.searchsorted(C.BX, x) - 1, 0, NB - 1)


def videos(passo=5):
    import av
    soma = {n: np.zeros((5, NB)) for n in ALTERA}   # linhas: referencia, mantidos, cor trocada, novos (falsos), soma da mudanca de posicao
    quadros = 0
    for run in C.CORRIDAS:
        for k, f in enumerate(av.open(str(C.ROXO / run / 'camera.mp4')).decode(video=0)):
            if k % passo:
                continue
            img = f.to_ndarray(format='bgr24')
            rx, ry, rv = detecta(img)
            quadros += 1
            for nome, fn in ALTERA.items():
                x, y, v = detecta(fn(img))
                pares = C.casa(x, y, v, rx, ry, rv)
                s = soma[nome]
                np.add.at(s[0], faixa(rx), 1)
                for i, j in pares:
                    b = faixa(rx[j])
                    s[1, b] += 1
                    s[2, b] += v[i] != rv[j]
                    s[4, b] += np.hypot(x[i] - rx[j], y[i] - ry[j])
                np.add.at(s[3], faixa(x[[i for i in range(len(x)) if i not in {p[0] for p in pares}]]), 1)
    saida = {}
    print(f'{quadros} quadros; referencia = deteccoes do quadro sem alteracao')
    print(f"{'condicao':12s} mantidos % por faixa de {C.BX.tolist()} m | falsos/quadro | cor trocada % | mudanca cm")
    for nome, (n, ok, troca, novo, d) in soma.items():
        fator = np.where(n > 0, ok / np.maximum(n, 1), 1.0)
        saida[nome] = dict(fator_P=fator.tolist(), falsos_extra=(novo / quadros).tolist(), troca_extra=(troca / np.maximum(ok, 1)).tolist())
        print(f"{nome:12s} {' '.join(f'{100 * x:4.0f}' for x in fator)} | total {100 * ok.sum() / max(n.sum(), 1):3.0f} | {novo.sum() / quadros:6.3f} | "
              f"{100 * troca.sum() / max(ok.sum(), 1):5.1f} | {100 * d.sum() / max(ok.sum(), 1):5.1f}")
    (Path(__file__).parent / 'rotulos' / 'bancada.json').write_text(json.dumps(saida), encoding='utf-8')


def pasta_de_quadros(pasta):
    arqs = sorted(Path(pasta).glob('*.png'))
    assert arqs, f'sem png em {pasta}'
    return [np.asarray(Image.open(a).convert('RGB'))[..., ::-1].copy() for a in arqs]


def parado(pasta, verdade):
    cones = json.loads(Path(verdade).read_text(encoding='utf-8'))
    cx, cy, cv = (np.array([c[k] for c in cones]) for k in ('x', 'y', 'cor'))
    cv = cv == 'verde'
    imgs = pasta_de_quadros(pasta)
    visto, erro, falsos = np.zeros(len(cones)), [[] for _ in cones], 0
    for img in imgs:
        x, y, v = detecta(img)
        pares = C.casa(x, y, v, cx, cy, cv)
        for i, j in pares:
            visto[j] += 1
            erro[j].append((x[i] - cx[j], y[i] - cy[j]))
        falsos += len(x) - len(pares)
    for c, n, e in zip(cones, visto, erro):
        d = 100 * np.median(e, axis=0) if e else (np.nan, np.nan)
        print(f"{c['cor']:8s} x {c['x']:.2f} y {c['y']:+.2f}: visto {int(n)}/{len(imgs)}; erro mediano x {d[0]:+.0f} cm, y {d[1]:+.0f} cm")
    print(f'falsos por quadro: {falsos / len(imgs):.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', action='store_true')
    ap.add_argument('--parado')
    ap.add_argument('--verdade')
    ap.add_argument('--vazio')
    a = ap.parse_args()
    if a.videos:
        videos()
    if a.parado:
        parado(a.parado, a.verdade)
    if a.vazio:
        imgs = pasta_de_quadros(a.vazio)
        print(f'{len(imgs)} quadros sem cones: {sum(len(detecta(i)[0]) for i in imgs) / len(imgs):.3f} falsos por quadro')
