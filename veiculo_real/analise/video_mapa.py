# -*- coding: utf-8 -*-
"""Video da CONSTRUCAO DO MAPA numa corrida, comparado com a camera. Replay do main.py do disco (malha aberta): o mapa do carro nao e gravado no log,
este e o mapa RECONSTRUIDO no PC com os mesmos quadros, velocidade e giroscopio.

ESQUERDA (camera): o mapa ANTES de ver este quadro, reprojetado na imagem (a prova: a memoria acerta onde o cone esta?)
  triangulo verde/vermelho = cone do mapa que a camera confirmou neste quadro | triangulo AMARELO = o mapa diz que ha cone, a camera nao confirma
  caixa branca = deteccao que casou com o mapa | caixa CIANO = deteccao nova (nao casou: vira cone novo no mapa)
DIREITA (mapa, carro sempre apontando para cima; o mapa DEPOIS deste quadro)
  circulo cheio = visto neste quadro | vazado = so na memoria | numero = identidade do cone (numero novo = o mapa criou outro cone)
  pontinhos = deteccoes cruas dos ultimos 5 s | cruz branca = deteccao deste quadro | magenta = corredor ajustado
Rodar de veiculo_real/analise:  python video_mapa.py 20261030_044903
Grava figuras_chaves/mapa_<corrida>.mp4 e mapa_<corrida>_mundo.png e imprime os numeros do mapa."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import replay_mapa as R

AQUI = Path(__file__).resolve().parent
ALTURA_CONE, LARGURA_CONE = 0.17, 0.11   # m -- so para o desenho do triangulo (estimados, nao medidos)
VERDE, VERMELHO, AMARELO, CIANO, BRANCO, MAGENTA = (40, 230, 60), (255, 60, 50), (255, 220, 0), (0, 230, 255), (255, 255, 255), (255, 60, 255)
FONTE = ImageFont.truetype(r'C:\Windows\Fonts\consola.ttf', 17)
PEQ = ImageFont.truetype(r'C:\Windows\Fonts\consola.ttf', 13)
ESC = 110.0   # px por metro no painel do mapa
CARRO_PX = (320, 600)


def casa(m, x, y, verde, mapa, pose):
    # o MESMO casamento um a um do _mapa_integra: (indice da deteccao, indice do cone do mapa, distancia)
    if not len(x) or not len(mapa):
        return []
    th, xf, yf = pose
    obs = np.column_stack([xf + np.cos(th) * x - np.sin(th) * y, yf + np.sin(th) * x + np.cos(th) * y])
    d = np.hypot(obs[:, None, 0] - mapa[None, :, 0], obs[:, None, 1] - mapa[None, :, 1])
    d[verde[:, None] != (mapa[:, 2] > 0.5)[None, :]] = np.inf
    porta = m.MAPA_RAIO + m.MAPA_RAIO_X2 * x ** 2
    pares = []
    while np.isfinite(d).any():
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= porta[i]:
            break
        pares.append((int(i), int(j), float(d[i, j])))
        d[i, :], d[:, j] = np.inf, np.inf
    return pares


def identidades(antes, ids, depois, prox):
    # herda o numero do cone anterior mais perto da mesma cor (um a um); o que sobra ganha numero novo
    novo = [None] * len(depois)
    if len(antes) and len(depois):
        d = np.hypot(depois[:, None, 0] - antes[None, :, 0], depois[:, None, 1] - antes[None, :, 1])
        d[(depois[:, 2] > .5)[:, None] != (antes[:, 2] > .5)[None, :]] = np.inf
        while np.isfinite(d).any():
            i, j = np.unravel_index(np.argmin(d), d.shape)
            if d[i, j] > 0.7:
                break
            novo[i] = ids[j]
            d[i, :], d[:, j] = np.inf, np.inf
    for i in range(len(novo)):
        if novo[i] is None:
            novo[i], prox = prox, prox + 1
    return novo, prox


def coleta(run):
    estado = dict(chamada=None)
    original = R.modulo

    def modulo(*a, **k):
        m = original(*a, **k)
        integra = m._mapa_integra

        def espia(x, y, verde, pose):
            if estado['chamada'] is None:   # a 1a chamada do quadro (a 2a so acontece no reinicio, com o mapa vazio)
                mapa = m._estado.get('mapa', np.zeros((0, 5))).copy()
                estado['chamada'] = (x.copy(), y.copy(), np.asarray(verde, bool).copy(), pose, mapa)
            return integra(x, y, verde, pose)
        m._mapa_integra = espia
        return m

    R.modulo = modulo
    quadros, ant = [], dict(mapa=np.zeros((0, 5)), ids=[], prox=1, reinicios=0)

    def gancho(m, img, t, medida):
        ch, estado['chamada'] = estado['chamada'], None
        if ch is None:
            return
        x, y, verde, pose, antes = ch
        depois = m._estado.get('mapa', np.zeros((0, 5))).copy()
        reiniciou = m._estado.get('n_reinicios', 0) > ant['reinicios']
        ids_antes = ant['ids']
        ids, ant['prox'] = identidades(np.zeros((0, 5)) if reiniciou else ant['mapa'], [] if reiniciou else ids_antes, depois, ant['prox'])
        cones = m._estado['desenho_cones'][0]
        cx, cy = m.no_chao([c['u'] for c in cones], [c['v_pe'] for c in cones]) if cones else (np.zeros(0), np.zeros(0))
        alcance = np.isfinite(cx) & (cx > 0.2) & (cx < m.X_MAX_CONES)
        xm, ym = m._mapa_no_carro(antes, pose) if len(antes) else (np.zeros(0), np.zeros(0))
        vis = (xm >= m.MAPA_VISIVEL_X[0]) & (xm <= m.MAPA_VISIVEL_X[1]) & (np.abs(np.arctan2(ym, np.maximum(xm, 1e-3))) < m.MAPA_VISIVEL_ANG)
        quadros.append(dict(t=t, img=img, x=x, y=y, verde=verde, pose=pose, antes=antes, ids_antes=ids_antes, depois=depois, ids=ids, pares=casa(m, x, y, verde, antes, pose),
                            cones=[c for c, a in zip(cones, alcance) if a], xm=xm, ym=ym, visivel=vis, medida=medida, reiniciou=reiniciou, n_mapa=m._estado.get('n_mapa', 0),
                            Hinv=np.linalg.inv(m.H_CHAO), circ=None if medida is None else m._circulo(*medida)))
        ant.update(mapa=depois, ids=ids, reinicios=m._estado.get('n_reinicios', 0))

    _, m = R.roda(run, True, gancho=gancho, PSI_MAX_CONES=np.deg2rad(40.0))
    R.modulo = original
    return quadros, m


def numeros(run, quadros, m):
    lat = np.genfromtxt(R.C.ROXO / run / 'lateral.csv', delimiter=',', names=True)
    dif = [abs(q['n_mapa'] - lat['n_mapa'][min(np.searchsorted(lat['t_quadro'], q['t'] - 1e-3), len(lat['t']) - 1)]) for q in quadros]
    res = np.array([(q['x'][i], d) for q in quadros for i, j, d in q['pares']])
    vistos, sem = 0, 0
    for q in quadros:
        casados = {j for _, j, _ in q['pares']}
        vistos += int(q['visivel'].sum())
        sem += sum(1 for j in np.flatnonzero(q['visivel']) if j not in casados)
    ndet = sum(len(q['x']) for q in quadros)
    vida = {}
    for q in quadros:
        for i, c in zip(q['ids'], q['depois']):
            if c[4] == 0:
                vida[i] = vida.get(i, 0) + 1
    dup = []
    for q in quadros:
        mp = q['depois']
        d = np.hypot(mp[:, None, 0] - mp[None, :, 0], mp[:, None, 1] - mp[None, :, 1])
        mesma = (mp[:, 2] > .5)[:, None] == (mp[:, 2] > .5)[None, :]
        dup.append(int(np.sum(np.triu(mesma & (d < 0.30), 1))))
    v = np.array(list(vida.values()))
    print(f"corrida {run}: {len(quadros)} quadros | replay x carro: diferenca no numero de cones do mapa, mediana {np.median(dif):.0f}, p90 {np.percentile(dif, 90):.0f}")
    print(f"deteccoes {ndet} | casaram com o mapa {len(res)} ({100 * len(res) / max(ndet, 1):.0f}%) | cones do mapa que deveriam estar a vista {vistos}, SEM confirmacao {sem} ({100 * sem / max(vistos, 1):.0f}%)")
    print(f"cones criados (numeros diferentes) {len(v)} | confirmados so 1 ou 2 vezes {100 * np.mean(v <= 2):.0f}% | quadros com par duplicado (mesma cor a < 30 cm) {100 * np.mean(np.array(dup) > 0):.0f}% | reinicios {sum(q['reiniciou'] for q in quadros)}")
    print('erro entre a memoria e a camera (deteccoes casadas), por distancia do cone:')
    for a, b in ((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0)):
        k = (res[:, 0] >= a) & (res[:, 0] < b)
        if k.sum():
            print(f"  {a:.1f}-{b:.1f} m: n {k.sum():4d} | mediana {100 * np.median(res[k, 1]):3.0f} cm | p90 {100 * np.percentile(res[k, 1], 90):3.0f} cm | porta de casamento ate {100 * (m.MAPA_RAIO + m.MAPA_RAIO_X2 * b * b):.0f} cm")


def mundo_png(run, quadros):
    fig, ax = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
    for a, lim, titulo in ((ax[0], 5.0, 'todas as deteccoes (ate 5 m)'), (ax[1], 2.0, 'so deteccoes a menos de 2 m')):
        for cor, ver in (('green', True), ('red', False)):
            p = []
            for q in quadros:
                th, xf, yf = q['pose']
                k = (q['verde'] == ver) & (q['x'] < lim)
                p += list(zip(xf + np.cos(th) * q['x'][k] - np.sin(th) * q['y'][k], yf + np.sin(th) * q['x'][k] + np.cos(th) * q['y'][k]))
            p = np.array(p)
            if len(p):
                a.plot(p[:, 0], p[:, 1], '.', color=cor, ms=3, alpha=0.35)
        tr = np.array([q['pose'] for q in quadros])
        a.plot(tr[:, 1], tr[:, 2], 'k', lw=1)
        for s in range(0, int(quadros[-1]['t']) + 1, 5):
            i = int(np.argmin([abs(q['t'] - s) for q in quadros]))
            a.plot(tr[i, 1], tr[i, 2], 'ko', ms=3)
            a.annotate(f'{s} s', (tr[i, 1], tr[i, 2]), fontsize=8)
        a.set_title(titulo)
        a.set_aspect('equal')
        a.grid(alpha=0.3)
    fig.suptitle(f'{run}: cada deteccao posta no referencial do odometro (sem mapa, sem filtro). Um cone parado deveria virar UM ponto compacto')
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / f'mapa_{run[9:]}_mundo.png')
    plt.close(fig)


def graficos(quadros):
    t = [q['t'] for q in quadros]
    sem = [sum(1 for j in np.flatnonzero(q['visivel']) if j not in {p[1] for p in q['pares']}) for q in quadros]
    fig, ax = plt.subplots(figsize=(16, 1.8), dpi=100)
    ax.plot(t, [len(q['x']) for q in quadros], color='k', lw=1, label='cones vistos no quadro')
    ax.plot(t, [len(q['depois']) for q in quadros], color='#1f77b4', lw=1, label='cones no mapa')
    ax.plot(t, sem, color='#d4a000', lw=1, label='do mapa, sem confirmacao')
    for q in quadros:
        if q['reiniciou']:
            ax.axvline(q['t'], color='red', alpha=0.35, lw=1)
    ax.plot([], [], color='red', alpha=0.35, label='mapa reiniciou')
    ax.set_xlim(0, t[-1])
    ax.legend(fontsize=8, ncol=4, loc='upper left')
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
    fig.subplots_adjust(left=0.025, right=0.995, top=0.97, bottom=0.14)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    x0, x1 = (ax.transData.transform((s, 0))[0] for s in (0.0, t[-1]))
    plt.close(fig)
    return img, lambda s: x0 + (x1 - x0) * s / t[-1]


def desenha(quadros, k, m, base, coluna, extensao, ultimo_reinicio):
    q = quadros[k]
    tela = Image.new('RGB', (1600, 900), (20, 20, 20))
    # --- camera
    cam = Image.fromarray(np.ascontiguousarray(q['img'][..., ::-1])).resize((960, 720))
    d = ImageDraw.Draw(cam)
    casados_det = {i for i, _, _ in q['pares']}
    casados_map = {j for _, j, _ in q['pares']}
    # a lista q['cones'] e a q['x'] saem da mesma deteccao e do mesmo corte de alcance: indices iguais
    for i, c in enumerate(q['cones']):
        d.rectangle([1.5 * c['u0'], 1.5 * c['v0'], 1.5 * (c['u0'] + c['largura']), 1.5 * (c['v0'] + c['altura'])], outline=BRANCO if i in casados_det else CIANO, width=2)
    f = 320.0 / np.tan(np.deg2rad(m.FOV_HORIZONTAL) / 2)
    for j, (x, y) in enumerate(zip(q['xm'], q['ym'])):
        if not 0.5 < x < m.X_MAX_CONES:
            continue
        a, b, c = q['Hinv'] @ [x, y, 1.0]
        u, v = a / c, b / c
        if not (0 <= u < 640 and 0 <= v < 480):
            continue
        if j not in casados_map and not q['visivel'][j]:
            continue
        cor = (VERDE if q['antes'][j, 2] > .5 else VERMELHO) if j in casados_map else AMARELO
        h, w = f * ALTURA_CONE / (x - m.X_CAMERA), f * LARGURA_CONE / (x - m.X_CAMERA)
        p = [(1.5 * (u - w / 2), 1.5 * v), (1.5 * u, 1.5 * (v - h)), (1.5 * (u + w / 2), 1.5 * v)]
        d.line(p + [p[0]], fill=cor, width=3)
        if j < len(q['ids_antes']):
            d.text((1.5 * u - 6, 1.5 * v + 2), str(q['ids_antes'][j]), font=FONTE, fill=cor, stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((10, 8), f"CAMERA t {q['t']:5.1f} s | mapa de ANTES deste quadro reprojetado", font=FONTE, fill=BRANCO, stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((10, 692), 'triangulo: verde/vermelho = confirmado, AMARELO = nao confirmado | caixa: branca = casou, CIANO = nova', font=FONTE, fill=BRANCO, stroke_width=2, stroke_fill=(0, 0, 0))
    tela.paste(cam, (0, 0))
    # --- mapa (carro para cima)
    mp = Image.new('RGB', (640, 720), (35, 35, 38))
    d = ImageDraw.Draw(mp)
    th, xf, yf = q['pose']
    px = lambda x, y: (CARRO_PX[0] - ESC * y, CARRO_PX[1] - ESC * x)
    for g in range(-1, 6):
        d.line([(0, px(g, 0)[1]), (640, px(g, 0)[1])], fill=(65, 65, 70))
        d.text((4, px(g, 0)[1] - 15), f'{g} m', font=PEQ, fill=(130, 130, 130))
    for g in range(-2, 3):
        d.line([(px(0, g)[0], 0), (px(0, g)[0], 720)], fill=(65, 65, 70))
    ang = np.deg2rad(m.FOV_HORIZONTAL / 2)
    for lado in (-1, 1):
        d.line([px(m.X_CAMERA, 0), px(m.X_CAMERA + 5.0, lado * 5.0 * np.tan(ang))], fill=(120, 120, 130))
    for ant in quadros[max(k - 50, 0):k + 1]:
        if q['t'] - ant['t'] > 5.0:
            continue
        a_th, a_x, a_y = ant['pose']
        wx = a_x + np.cos(a_th) * ant['x'] - np.sin(a_th) * ant['y']
        wy = a_y + np.sin(a_th) * ant['x'] + np.cos(a_th) * ant['y']
        cx = np.cos(th) * (wx - xf) + np.sin(th) * (wy - yf)
        cy = -np.sin(th) * (wx - xf) + np.cos(th) * (wy - yf)
        for x, y, vd in zip(cx, cy, ant['verde']):
            u, v = px(x, y)
            d.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(30, 140, 45) if vd else (150, 45, 40))
    if q['circ'] is not None:
        s, p, c = q['circ']
        xs = np.arange(0.0, 4.5, 0.05)
        a = s + p * xs + c * xs * xs
        ok = 1 - 4 * c * a >= 0
        pts = [px(x, y) for x, y in zip(xs[ok], 2 * a[ok] / (1 + np.sqrt(1 - 4 * c * a[ok])))]
        if len(pts) > 1:
            d.line(pts, fill=MAGENTA, width=3)
    xm, ym = m._mapa_no_carro(q['depois'], q['pose'])
    for x, y, c, i in zip(xm, ym, q['depois'], q['ids']):
        u, v = px(x, y)
        cor = VERDE if c[2] > .5 else VERMELHO
        d.ellipse([u - 8, v - 8, u + 8, v + 8], fill=cor if c[4] == 0 and 0 < x else None, outline=cor, width=2)
        d.text((u + 9, v - 8), str(i), font=PEQ, fill=BRANCO)
    for x, y in zip(q['x'], q['y']):
        u, v = px(x, y)
        d.line([(u - 5, v), (u + 5, v)], fill=BRANCO)
        d.line([(u, v - 5), (u, v + 5)], fill=BRANCO)
    d.polygon([px(0.12, 0), px(-0.36, 0.1), px(-0.36, -0.1)], fill=(200, 200, 210))
    # inset: a corrida inteira no referencial do odometro
    x0, x1, y0, y1 = extensao
    s = 180.0 / max(x1 - x0, y1 - y0, 1.0)
    d.rectangle([448, 8, 632, 192], fill=(10, 10, 12), outline=(120, 120, 120))
    ins = lambda x, y: (450 + s * (x - x0), 190 - s * (y - y0))
    d.line([ins(p['pose'][1], p['pose'][2]) for p in quadros[:k + 1]] or [ins(xf, yf)] * 2, fill=(200, 200, 200))
    for c in q['depois']:
        u, v = ins(c[0], c[1])
        d.rectangle([u - 1, v - 1, u + 1, v + 1], fill=VERDE if c[2] > .5 else VERMELHO)
    u, v = ins(xf, yf)
    d.ellipse([u - 4, v - 4, u + 4, v + 4], outline=AMARELO, width=2)
    d.text((10, 8), 'MAPA depois deste quadro (carro para cima)', font=FONTE, fill=BRANCO)
    sem = sum(1 for j in np.flatnonzero(q['visivel']) if j not in casados_map)
    d.text((10, 30), f"vistos {len(q['x'])} | no mapa {len(q['depois'])} | novos {len(q['x']) - len(casados_det)} | sem confirmar {sem}", font=FONTE, fill=BRANCO)
    if q['medida'] is None:
        d.text((10, 52), 'sem corredor', font=FONTE, fill=AMARELO)
    if ultimo_reinicio is not None and q['t'] - ultimo_reinicio < 1.0:
        d.text((10, 74), 'MAPA REINICIOU', font=ImageFont.truetype(r'C:\Windows\Fonts\arialbd.ttf', 24), fill=(255, 80, 60))
    tela.paste(mp, (960, 0))
    tela.paste(base.crop((0, 0, 1600, 180)), (0, 720))
    ImageDraw.Draw(tela).line([(coluna(q['t']), 720), (coluna(q['t']), 896)], fill=(220, 0, 0), width=2)
    return tela


def main(run):
    quadros, m = coleta(run)
    numeros(run, quadros, m)
    mundo_png(run, quadros)
    base, coluna = graficos(quadros)
    tr = np.array([q['pose'] for q in quadros])
    extensao = (tr[:, 1].min() - 3, tr[:, 1].max() + 3, tr[:, 2].min() - 3, tr[:, 2].max() + 3)
    import av
    cont = av.open(str(AQUI / 'figuras_chaves' / f'mapa_{run[9:]}.mp4'), 'w')
    fluxo = cont.add_stream('libx264', rate=10)
    fluxo.width, fluxo.height, fluxo.pix_fmt = 1600, 900, 'yuv420p'
    reinicio = None
    for k, q in enumerate(quadros):
        reinicio = q['t'] if q['reiniciou'] else reinicio
        tela = desenha(quadros, k, m, base, coluna, extensao, reinicio)
        if k == int(np.argmin([abs(p['t'] - 15.9) for p in quadros])):
            tela.save(AQUI / 'figuras_chaves' / f'mapa_{run[9:]}_a.png')
        if k == int(np.argmin([abs(p['t'] - 30.9) for p in quadros])):
            tela.save(AQUI / 'figuras_chaves' / f'mapa_{run[9:]}_b.png')
        for pacote in fluxo.encode(av.VideoFrame.from_ndarray(np.asarray(tela), format='rgb24')):
            cont.mux(pacote)
    for pacote in fluxo.encode():
        cont.mux(pacote)
    cont.close()
    print('gravado')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '20261030_044903')
