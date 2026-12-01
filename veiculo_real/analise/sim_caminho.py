# -*- coding: utf-8 -*-
"""Malha fechada do main.py inteiro com as condicoes MEDIDAS nas corridas de cones (26/11), para comparar CAMINHO 'atual' x 'novo'.
Rodar de veiculo_real/analise:
  python sim_caminho.py --teste                      confere a distancia de toque, a injecao de falhas e os mundos
  python sim_caminho.py --mede [--refaz]             mede as corridas gravadas: rotulos/sim_medidas.json e rotulos/sim_aparencia.pkl
  python sim_caminho.py                              todos os mundos, v 1,0, direcao 'atraso' e 'misto', 3 sementes, figuras e videos
  python sim_caminho.py --v 0.7,1.0,1.3 --antecipa 0,0.33 --sementes 1 --saida varredura
  python sim_caminho.py --mundos reta,rec:044903 --metodo atual,novo --sem-giro
  python sim_caminho.py --valida                     'atual' simulado x o que o carro fez nas 8 corridas
Reusa: sim_curva_mapa.roda (ciclo, bicicleta, main.py), gabarito.py (cones reais). O detector que roda e o do main.py, sobre imagens
montadas com fundo e cones recortados dos quadros reais; a diferenca que sobra para as corridas reais e injetada nas deteccoes."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import csv
import hashlib
import io
import itertools
import json
import pickle
import importlib
import re
import sys
import time
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import analisa as A
import gabarito as G
import sim_curva_mapa as S

AQUI = Path(__file__).resolve().parent
REAL = AQUI.parent
MAIN = Path(os.environ.get('SIM_MAIN') or REAL / 'main.py').resolve()   # --main: outra copia do main.py (os processos do pool herdam)


class _Raiz(type(REAL)):
    # o analisa.carrega_main le REAL / 'main.py'; aqui esse nome vira o arquivo escolhido
    def __truediv__(self, nome):
        return MAIN if nome == 'main.py' else REAL / nome


A.REAL = _Raiz(REAL)
ROXO = REAL / 'tools' / 'experimentos' / 'roxo'
ARQ_MEDIDAS = AQUI / 'rotulos' / 'sim_medidas.json'
ARQ_APARENCIA = AQUI / 'rotulos' / 'sim_aparencia.pkl'
FIG = AQUI / 'figuras_chaves'

CORRIDAS = ['20261030_' + s for s in ('044903', '044312', '051343', '050526', '050216', '045529', '045414', '051807')]
VIRADAS = {'20261030_' + s for s in ('044903', '044312', '051807', '045414')}   # viradas na mao em s ~ 20-29 m: so a 1a perna
S_VIRADA = 20.0

L = 0.36            # m -- entre-eixos
TOQUE = 0.20        # m -- cone a menos disto do segmento eixo traseiro -> dianteiro = toque
DIR = dict(atraso=dict(atraso_dir=0.33, tau_dir=S.DT), misto=dict(atraso_dir=0.18, tau_dir=0.15))   # atraso puro | atraso menor + 1a ordem (ajuste em --mede)
GANHO_DIR = 0.8     # esterco efetivo / comandado (medido antes; raio minimo 1,19 m)
LAT_IMG, JIT_IMG = 0.2, 0.03   # s -- a imagem e mais velha que o carimbo (testa_estacionaridade.py); jitter suposto
A_ATRITO = 0.6      # m/s^2 -- sem freio
BX = np.array([0.4, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0])   # faixas de distancia x [m]
BA = np.array([0.0, 10.0, 20.0, 40.0])                # faixas de angulo ate o eixo da camera [graus]
EXPOSICAO = 0.02    # s -- borrao horizontal ao girar (suposto)


def porta(x):
    return np.maximum(0.3, 0.15 * np.asarray(x))   # casamento deteccao x cone: cresce com a distancia


# ---------------------------------------------------------------- camera (a do main.py do disco)
class Camera:
    def __init__(self, m):
        self.const = {k: getattr(m, k) for k in ('ALTURA_CAMERA', 'X_CAMERA', 'FOV_HORIZONTAL', 'LINHA_HORIZONTE', 'GUINADA_CAMERA')}
        self.W, self.H = m.RESOLUCAO
        self.F = (self.W / 2) / np.tan(np.deg2rad(m.FOV_HORIZONTAL) / 2)
        inc, b = np.arctan((self.H / 2 - m.LINHA_HORIZONTE) / self.F), np.deg2rad(m.GUINADA_CAMERA)
        self.eixo = np.array([np.cos(b) * np.cos(inc), np.sin(b) * np.cos(inc), -np.sin(inc)])
        self.XC, self.ALT, self.guinada = m.X_CAMERA, m.ALTURA_CAMERA, b
        self.H_inv = np.linalg.inv(m.homografia_pinhole())
        self.linhas = (int(min(m.LINHA_HORIZONTE, 300)), m.CONE_LINHAS[1])

    def aplica(self, m):
        # o sim_curva_mapa poe a camera sintetica dele; volta para a do carro
        for k, v in self.const.items():
            setattr(m, k, v)
        m.H_CHAO = m.homografia_pinhole()
        m.CONE_LINHAS = self.linhas

    def pixel(self, x, y):
        q = self.H_inv @ np.vstack([np.ravel(x), np.ravel(y), np.ones(np.size(x))])
        return q[0] / q[2], q[1] / q[2]

    def prof(self, x, y):
        return (x - self.XC) * self.eixo[0] + y * self.eixo[1] - self.ALT * self.eixo[2]

    def angulo(self, x, y):
        return np.degrees(np.abs(np.arctan2(y, x - self.XC) - self.guinada))

    def esperado(self, x, y):
        # o pe do cone cai dentro das linhas que o detector olha
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        ok = (x > 0.4) & (x < 5.0)
        u, v = self.pixel(np.where(ok, x, 1.0), y)
        return ok & (u > 15) & (u < self.W - 15) & (v > self.linhas[0] + 3) & (v < self.linhas[1] - 4)


@lru_cache(None)
def disco():
    try:
        m = A.carrega_main()
    except SyntaxError:           # main.py sendo editado neste instante: tenta de novo
        time.sleep(5)
        m = A.carrega_main()
    return m, Camera(m)


# ---------------------------------------------------------------- corridas gravadas
def _csv(run, nome):
    return np.genfromtxt(ROXO / run / nome, delimiter=',', names=True)


@lru_cache(None)
def gabarito(run, deriva=0.0):
    # gabarito.constroi so na 1a perna. Em 6 das 8 corridas o giroscopio veio todo nan e o cache do gabarito.py ficou com rumo 0 (pista "esticada"):
    # nelas o rumo e refeito pelo esterco do log, atrasado 0,33 s e com ganho 0,8 (agrupa os cones ~2x melhor que o rumo que o carro usou)
    # deriva [graus/s] = correcao de rumo somada na referencia (so para o teste do vies em --mede)
    d = G.coleta(run)
    Q, D = d['quadros'].copy(), d['det']
    car = _csv(run, 'car.csv')
    sem_giro = bool(np.isnan(car['w_imu']).all())
    if sem_giro:
        lat = _csv(run, 'lateral.csv')
        t = lat['t']
        dt = np.diff(t, prepend=t[0])
        v = np.maximum(np.interp(t, car['t'], car['v']), 0)
        th = np.cumsum(GANHO_DIR * v / L * np.tan(np.interp(t - 0.33, t, lat['st'])) * dt)
        pose = (th, np.cumsum(v * np.cos(th) * dt) + L * np.cos(th), np.cumsum(v * np.sin(th) * dt) + L * np.sin(th))
        for j, a in enumerate(pose):
            Q[:, 1 + j] = np.interp(Q[:, 0] - LAT_IMG, t, a)
    if run in VIRADAS:
        n = int(np.searchsorted(G.trajeto(Q)[0], S_VIRADA))
        Q, D = Q[:n], D[D[:, 0] < n]
    if deriva:
        giro = np.deg2rad(deriva) * (Q[:, 0] - Q[0, 0])
        tras = Q[:, 2:4] - L * np.column_stack([np.cos(Q[:, 1]), np.sin(Q[:, 1])])
        dp, c, s = np.diff(tras, axis=0), np.cos(giro[1:]), np.sin(giro[1:])
        tras = np.vstack([tras[:1], tras[:1] + np.cumsum(np.column_stack([c * dp[:, 0] - s * dp[:, 1], s * dp[:, 0] + c * dp[:, 1]]), axis=0)])
        Q[:, 1] += giro
        Q[:, 2:4] = tras + L * np.column_stack([np.cos(Q[:, 1]), np.sin(Q[:, 1])])
    original = G.coleta
    G.coleta = lambda *a, **k: dict(quadros=Q, det=D)
    try:
        g = G.constroi(run)
    finally:
        G.coleta = original
    g['sem_giro'] = sem_giro
    return g


def casa(x, y, verde, cx, cy, cv):
    # pares (deteccao, cone), um para um, o mais proximo primeiro; mesma cor antes, depois cor trocada
    if not len(x) or not len(cx):
        return []
    d = np.hypot(x[:, None] - cx[None], y[:, None] - cy[None])
    d[d > porta(x)[:, None]] = np.inf
    pares, usado_i, usado_j = [], set(), set()
    for mesma in (True, False):
        e = np.where((verde[:, None] == cv[None]) == mesma, d, np.inf)
        e[list(usado_i), :] = np.inf
        e[:, list(usado_j)] = np.inf
        while np.isfinite(e).any():
            i, j = np.unravel_index(np.argmin(e), e.shape)
            pares.append((int(i), int(j)))
            usado_i.add(i)
            usado_j.add(j)
            e[i, :], e[:, j] = np.inf, np.inf
    return pares


def observa(cam, g, i, det, rid):
    # det = (n, 3) x, y, verde no carro. Devolve linhas por cone esperado [corrida, quadro, cone, x, ang, visto, dx, dy, cor errada] e falsos [corrida, quadro, x, y, verde, X, Y]
    pose = g['Q'][i, 1:4]
    C = np.array([(c['x'], c['y'], c['verde'], c['s'], c.get('longe', False)) for c in g['cones']], float)
    cx, cy = G.no_carro(pose, C[:, 0], C[:, 1])
    s = G.trajeto(g['Q'])[0][i]
    espera = cam.esperado(cx, cy) & (C[:, 4] < 0.5) & (C[:, 3] - 5.0 <= s) & (s <= C[:, 3] + 0.5)
    pares = dict((j, k) for k, j in casa(det[:, 0], det[:, 1], det[:, 2] > 0.5, cx, cy, C[:, 2] > 0.5))
    obs = []
    for j in np.flatnonzero(espera):
        k = pares.get(int(j))
        obs.append((rid, i, j, cx[j], cam.angulo(cx[j], cy[j]), k is not None,
                    *((det[k, 0] - cx[j], det[k, 1] - cy[j], (det[k, 2] > 0.5) != (C[j, 2] > 0.5)) if k is not None else (np.nan, np.nan, 0))))
    casadas = set(pares.values())
    falsos = [(rid, i, det[k, 0], det[k, 1], det[k, 2], *G.mundo(pose, det[k, 0], det[k, 1])) for k in range(len(det)) if k not in casadas]
    return obs, falsos


def quadros_validos(g):
    return np.flatnonzero(g['Q'][:, 7] > 0.15)


# ---------------------------------------------------------------- aparencia: fundo e cones recortados dos quadros reais
def _soma_caixa(a, r):
    s = np.pad(a, ((r + 1, r), (r + 1, r)) + ((0, 0),) * (a.ndim - 2)).cumsum(0).cumsum(1)
    n = 2 * r + 1
    return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]


def limpa_fundo(m, img, cones, topo=60, horizonte=118):
    # tira os cones do quadro real e preenche com a media da vizinhanca: as caixas do detector e toda mancha com cor de cone (limiar folgado) inteira abaixo
    # do horizonte (o cone e mais baixo que a camera; porta e roupa que sobem acima dele ficam)
    reg = img[topo:].astype(np.float64)
    Lc, a, b = m._lab(img[topo:])
    cor = ((a >= 14) & (b >= -0.1 * a) & (b <= 1.7 * a) & (Lc >= 12)) | ((a <= -6) & (Lc >= 12))
    rot, objs = m._rotula(cor, oito=True)
    baixo = np.array([False] + [ys.start >= horizonte - topo for ys, _ in objs])
    mk = baixo[rot]
    for c in cones:
        if c['v0'] >= horizonte:
            mk[max(c['v0'] - topo - 4, 0):max(c['v0'] + c['altura'] - topo + 6, 0), max(c['u0'] - 6, 0):c['u0'] + c['largura'] + 6] = True
    mk = m._dilatacao(mk, 9, 9)
    vale = (~mk).astype(np.float64)
    saida, falta = reg.copy(), mk.copy()
    for r in (5, 12, 30, 80, 320):
        if not falta.any():
            break
        n, s = _soma_caixa(vale, r), _soma_caixa(reg * vale[..., None], r)
        k = falta & (n > 0.2 * (2 * r + 1) ** 2 if r < 320 else n > 0)
        saida[k] = s[k] / n[k, None]
        falta &= ~k
    out = img.copy()
    out[topo:] = saida.astype(np.uint8)
    return out


def recorta_cone(m, cam, img, c):
    # sprite (BGR, alfa) de um cone real inteiro, ou None
    h, w = c['altura'], c['largura']
    u0, u1 = max(c['u0'] - int(0.4 * w), 0), min(c['u0'] + int(1.4 * w), cam.W)
    v0, v1 = max(c['v0'] - 6, 0), min(c['v0'] + h + 10, cam.H)
    reg = img[v0:v1, u0:u1]
    Lc, a, b = m._lab(reg)
    mk = ((a >= 15) & (b >= -0.1 * a) & (b <= 1.7 * a) & (Lc >= 12)) if c['cor'] == 'vermelho' else ((a <= -6) & (Lc >= 12))
    mk = m._erosao(m._dilatacao(mk, 3, 3), 3, 3)
    rot, objs = m._rotula(mk, oito=True)
    if not objs:
        return None
    i = 1 + int(np.argmax([np.count_nonzero(rot[c['v0'] - v0:c['v0'] - v0 + h, c['u0'] - u0:c['u0'] - u0 + w] == k + 1) for k in range(len(objs))]))
    ys, xs = objs[i - 1]
    forma = rot[ys, xs] == i
    H, W = forma.shape
    if not 0.85 * h <= H <= 1.35 * h or W > 1.5 * w or xs.start == 0 or xs.stop == u1 - u0:
        return None
    cheio = np.maximum.accumulate(forma, axis=1) & np.maximum.accumulate(forma[:, ::-1], axis=1)[:, ::-1]   # enche a faixa clara do cone
    larg = cheio.sum(1)
    if larg[:max(H // 4, 1)].mean() > 0.65 * larg[-max(H // 4, 1):].mean() or not 0.35 < cheio.mean() < 0.75:
        return None
    rgb = reg[ys, xs].copy()
    rgb[~cheio] = np.median(rgb[cheio], axis=0)
    topo = np.flatnonzero(cheio[0])
    x, y = m.no_chao(c['u'], c['v_pe'])
    return dict(cor=c['cor'], bgr=rgb, alfa=(cheio * 255).astype(np.uint8), apice=float(np.median(topo) + 0.5) / W,
                altura_m=float(H * cam.prof(x, y) / cam.F), nota=float(H), cor_med=np.median(reg[ys, xs][cheio], axis=0))


def _jpeg(bgr, q=92):
    b = io.BytesIO()
    Image.fromarray(bgr[..., ::-1]).save(b, 'JPEG', quality=q)
    return b.getvalue()


@lru_cache(maxsize=256)
def _abre(dados):
    return np.asarray(Image.open(io.BytesIO(dados)))[..., ::-1].copy()


@lru_cache(None)
def aparencia():
    with open(ARQ_APARENCIA, 'rb') as f:
        ap = pickle.load(f)
    ap['atlas'] = {cor: [s for s in ap['sprites'] if s['cor'] == cor] for cor in ('verde', 'vermelho')}
    ap['altura_cone'] = float(np.median([s['altura_m'] for s in ap['sprites']]))
    ap['ruido'] = np.round(np.random.default_rng(7).normal(0, 1.5, (600, 1280))).astype(np.int16)
    return ap


def _cola(img, bgr, alfa, x0, y0):
    h, w = alfa.shape
    a0, a1, b0, b1 = max(y0, 0), min(y0 + h, img.shape[0]), max(x0, 0), min(x0 + w, img.shape[1])
    if a0 >= a1 or b0 >= b1:
        return
    a = alfa[a0 - y0:a1 - y0, b0 - x0:b1 - x0, None]
    dst = img[a0:a1, b0:b1]
    img[a0:a1, b0:b1] = (dst + a * (bgr[a0 - y0:a1 - y0, b0 - x0:b1 - x0] - dst.astype(np.float32))).astype(np.uint8)


def desenha(cam, fundo, itens, rng, borrao=1, lut=None):
    # itens = (x, y no carro, sprite, escala). Do longe para o perto, com reflexo fraco no piso, borrao horizontal, luz e ruido
    ap = aparencia()
    img = fundo.copy()
    for x, y, sp, esc in sorted(itens, key=lambda i: -cam.prof(i[0], i[1])):
        u, v = cam.pixel(x, y)
        h = int(round(cam.F * ap['altura_cone'] * esc / cam.prof(x, y)))
        if h < 3 or h > 700:
            continue
        sh, sw = sp['alfa'].shape
        w = max(int(round(h * sw / sh)), 1)
        filtro = Image.BOX if h < sh else Image.BILINEAR
        bgr = np.asarray(Image.fromarray(sp['bgr']).resize((w, h), filtro))
        alfa = np.asarray(Image.fromarray(sp['alfa']).resize((w, h), Image.BOX if h < sh else Image.BICUBIC), np.float32) / 255.0
        if h > sh:   # cone perto: o recorte e ampliado, a borda volta a ficar nitida
            alfa = np.clip((alfa - 0.5) * min(h / sh, 3.0) + 0.5, 0.0, 1.0)
        x0, base = int(round(float(u[0]) - sp['apice'] * w)), int(round(float(v[0])))
        _cola(img, bgr[::-1][:h // 2], alfa[::-1][:h // 2] * rng.uniform(0.03, 0.18), x0, base)   # reflexo
        _cola(img, bgr, alfa, x0, base - h)
    if borrao > 1 or lut is not None:
        pil = Image.fromarray(img)
        if borrao > 1:
            pil = pil.filter(ImageFilter.BoxBlur(((borrao - 1) / 2, 0)))
        img = np.array(pil if lut is None else pil.point(lut))
    faixa = img[100:420]
    r, c = int(rng.integers(0, 600 - faixa.shape[0])), int(rng.integers(0, 1280 - img.shape[1]))
    faixa[:] = np.clip(faixa.astype(np.int16) + aparencia()['ruido'][r:r + faixa.shape[0], c:c + img.shape[1], None], 0, 255)
    return img


def tabela_luz(rng, forca=1.0):
    ganho, gama = 1 + forca * rng.uniform(-0.12, 0.10), 1 + forca * rng.uniform(-0.12, 0.12)
    wb = 1 + forca * rng.uniform(-0.04, 0.04, 3)
    x = np.arange(256) / 255.0
    return np.concatenate([np.clip(255 * ganho * w * x ** gama, 0, 255) for w in wb]).astype(int).tolist()   # 256 por canal (Image.point)


def borrao_de(cam, dth, dt):
    return int(np.clip(round(cam.F * abs(dth) / max(dt, 1e-3) * EXPOSICAO), 1, 15))


# ---------------------------------------------------------------- injecao: o que falta para o detector no desenho errar como no real
class Injetor:
    def __init__(self, par, cam, n_cones, rng, dt=None):
        self.p, self.cam, self.rng = par, cam, rng
        r = 1.0 if dt is None else dt / par['dt_video']   # medido no video (10 Hz); a simulacao processa mais quadros por segundo
        self.rho = par['rho_perda'] ** r
        self.n_fant = max(par['n_fantasma'] / r, 1.0)
        self.z = rng.normal(size=(n_cones, 2))            # parte do erro de posicao que fica presa a cada cone
        self.perdeu, self.ganhou = np.zeros(n_cones, bool), np.zeros(n_cones, bool)
        self.fantasmas = []

    def _markov(self, estado, j, prob):
        estado[j] = self.rng.random() < (prob + self.rho * (1 - prob) if estado[j] else prob * (1 - self.rho))
        return estado[j]

    def _poe(self, c, x, y, verde):
        u, v = self.cam.pixel(x, y)
        u, v = float(u[0]), float(v[0])
        if c is None:
            h = max(int(self.cam.F * 0.17 / self.cam.prof(x, y)), 4)
            c = dict(u=u, v_pe=v, largura=max(int(0.7 * h), 3), altura=h, u0=int(u - 0.35 * h), v0=int(v - h))
        u0 = int(np.clip(c['u0'] + u - c['u'], 0, self.cam.W - c['largura'] - 1))
        v0 = int(np.clip(c['v0'] + v - c['v_pe'], 0, self.cam.H - c['altura'] - 1))
        return dict(c, cor='verde' if verde else 'vermelho', u=u, v_pe=v, u0=u0, v0=v0)

    def _erro(self, j, b, vies, desvio):
        rp = self.p['rho_pos']
        z = np.sqrt(rp) * self.z[j] + np.sqrt(1 - rp) * self.rng.normal(size=2)
        return (self.p[vies + '_x'][b] + self.p[desvio + '_x'][b] * z[0], self.p[vies + '_y'][b] + self.p[desvio + '_y'][b] * z[1])

    def __call__(self, det, chao, mundo, pose):
        # det = lista do detecta_cones; chao = (x, y) delas no carro; mundo = (n, 3) X, Y, verde; pose = (th, xf, yf) da captura
        cx, cy = G.no_carro(pose, mundo[:, 0], mundo[:, 1])
        verde = mundo[:, 2] > 0.5
        x, y = chao
        vd = np.array([c['cor'] == 'verde' for c in det], bool)
        pares = casa(x, y, vd, cx, cy, verde)
        da_det = dict(pares)
        do_cone = {j: i for i, j in pares}
        espera = self.cam.esperado(cx, cy)
        saida = [c for i, c in enumerate(det) if i not in da_det]
        for j in np.flatnonzero(espera | np.isin(np.arange(len(cx)), list(do_cone))):
            b = int(np.clip(np.searchsorted(BX, cx[j]) - 1, 0, len(BX) - 2))
            a = int(np.clip(np.searchsorted(BA, self.cam.angulo(cx[j], cy[j])) - 1, 0, len(BA) - 2))
            i = do_cone.get(int(j))
            if i is not None:
                if espera[j] and self._markov(self.perdeu, j, self.p['perde'][b][a]):
                    continue
                dx, dy = self._erro(j, b, 'vies_mais', 'desvio_mais')
                cor = bool(vd[i]) != bool(self.rng.random() < self.p['troca'][b])
                saida.append(self._poe(det[i], x[i] + dx, y[i] + dy, cor))
            elif self._markov(self.ganhou, j, self.p['ganha'][b][a]):
                dx, dy = self._erro(j, b, 'vies_real', 'desvio_real')
                saida.append(self._poe(None, cx[j] + dx, cy[j] + dy, verde[j]))
        # falsos a mais: aparecem presos ao chao e duram alguns quadros
        lam = np.array(self.p['falso'])
        if lam.sum() > 0:
            for _ in range(self.rng.poisson(lam.sum() / self.n_fant)):
                b = int(self.rng.choice(len(lam), p=lam / lam.sum()))
                pool = self.p['falsos_pool'][b]
                if pool:
                    fx, fy, fv = pool[int(self.rng.integers(len(pool)))]
                    self.fantasmas.append([*G.mundo(np.asarray(pose), fx, fy), fv, int(self.rng.geometric(1.0 / self.n_fant))])
        for f in self.fantasmas:
            fx, fy = G.no_carro(pose, f[0], f[1])
            if self.cam.esperado(fx, fy)[0]:
                saida.append(dict(self._poe(None, fx, fy, f[2] > 0.5), fantasma=True))
                f[3] -= 1
            else:
                f[3] = 0
        self.fantasmas = [f for f in self.fantasmas if f[3] > 0]
        return saida


# ---------------------------------------------------------------- velocidade
class Planta:
    """Acelerador integrador (o set_u do carro): dq/dt = K u(t - atraso), q >= -zona (zona morta da partida); v segue max(q, 0) com 1a ordem tau; sem freio."""

    def __init__(self, K, tau, zona, atraso, dt):
        self.K, self.tau, self.zona, self.dt, self.q = K, tau, zona, dt, -zona
        self.fila = [0.0] * int(round(atraso / dt))

    def __call__(self, car, v):
        self.fila.append(car.u)
        self.q = min(max(self.q + self.K * self.fila.pop(0) * self.dt, -self.zona), 1.8)
        a = min(max((max(self.q, 0.0) - v) / self.tau, -A_ATRITO), 2.0)
        return max(v + a * self.dt, 0.0)


@lru_cache(None)
def _dados_velocidade(run):
    car = _csv(run, 'car.csv')
    t = np.arange(0.5, gabarito(run)['Q'][-1, 0], 0.025)
    return (t, *(np.interp(t, car['t'], car[k]) for k in ('v', 'vref', 'u')))


def simula_velocidade(par, run):
    # a lei de velocidade do main.py do disco fechada na Planta, com o vref gravado; devolve (t, v medida simulada, v real)
    m = disco()[0]
    t, v, vref, u = _dados_velocidade(run)
    planta, car = Planta(*par, dt=0.025), types.SimpleNamespace(t=0.0, dt=0.025, v=0.0, u=0.0, v_filt=types.SimpleNamespace(n=20))
    m._estado.clear()
    m._zera_lei()
    media, vv, saida = [0.0] * 20, 0.0, np.empty(len(t))
    for k in range(len(t)):
        car.t, car.v = t[k], sum(media) / 20          # car.v = media movel de 20 amostras, como no car.py
        saida[k] = car.v
        if u[k] <= -0.999 and vref[k] <= 0:            # freio do control_func
            m._zera_lei()
            car.u = -1.0
        else:
            car.u = m.controlador_longitudinal(car, vref[k])
        vv = planta(car, vv)
        media = media[1:] + [vv]
    return t, saida, v


def _erro_velocidade(par):
    soma = n = 0
    for run in CORRIDAS:
        t, vs, v = simula_velocidade(par, run)
        soma, n = soma + np.sum((vs - v)[t > 1.0] ** 2), n + np.sum(t > 1.0)
    return float(np.sqrt(soma / n)), par


# ---------------------------------------------------------------- mundos
class Pista:
    """Mundo pronto para o sim_curva_mapa.roda: centro (X, Y, TH, S a cada 2 cm), cones [(cor, X, Y)], S_fim, partida do eixo traseiro."""

    def __init__(self, nome, X, Y, cones, S_fim, partida=(0.0, 0.0, 0.0), e_fora=1.5, fonte=None, largura=None, duas=None, s0=0.0):
        self.nome, self.X, self.Y = nome, X, Y
        self.S = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]) - s0   # s = 0 na partida (s0 = trecho antes dela)
        self.TH = np.unwrap(np.arctan2(np.gradient(Y), np.gradient(X)))
        self.cones, self.S_fim, self.partida, self.e_fora, self.fonte = cones, S_fim, partida, e_fora, fonte
        self.largura, self.duas = largura, duas      # duas: s em que o gabarito tem as duas fileiras (corridas gravadas)
        self.i = int(np.argmin(np.hypot(X - partida[0] - L * np.cos(partida[2]), Y - partida[1] - L * np.sin(partida[2]))))
        self.xy = np.array([(c[1], c[2], c[0] == 'verde') for c in cones], float)
        self.s_cone = np.array([self.S[np.argmin(np.hypot(X - c[1], Y - c[2]))] for c in cones])

    # --- o que o roda() pede
    def indice(self, xf, yf):
        a = max(self.i - 75, 0)
        j = a + int(np.argmin(np.hypot(self.X[a:self.i + 126] - xf, self.Y[a:self.i + 126] - yf)))   # janela: no retorno nao pula para a outra perna
        return j

    def verdade(self, xf, yf, th):
        j = self.i = self.indice(xf, yf)
        c, s = np.cos(self.TH[j]), np.sin(self.TH[j])
        dx, dy = xf - self.X[j], yf - self.Y[j]
        return float(s * dx - c * dy), float((self.TH[j] - th + np.pi) % (2 * np.pi) - np.pi), float(self.S[j] + c * dx + s * dy)

    def a_vista(self, xf, yf, th):
        x, y = G.no_carro((th, xf, yf), self.xy[:, 0], self.xy[:, 1])
        e = self.cam.esperado(x, y)
        return int(np.sum(e & (self.xy[:, 2] > 0.5))), int(np.sum(e & (self.xy[:, 2] < 0.5)))

    # --- ligacao com uma corrida simulada
    def prepara(self, semente, injeta=True, video=False, sem_giro=False, vies=False, variante='base'):
        # variante = trocas em fva_car.caminho.P: 'base' ou 'NOME=valor+NOME=valor'
        self.troca_p = {} if variante == 'base' else {k: float(v) for k, v in (t.split('=') for t in variante.split('+'))}
        self.cam = disco()[1]
        ap = aparencia()
        rng = self.rng = np.random.default_rng([semente, int(hashlib.md5(self.nome.encode()).hexdigest()[:8], 16)])
        self.banco = ap['fundos'][self.fonte or CORRIDAS[int(rng.integers(len(CORRIDAS)))]]
        self.banco_s = np.array([s for s, _ in self.banco])
        self.sprite = []
        for cor, *_ in self.cones:
            op = [s for s in ap['atlas'][cor] if s['corrida'] == self.fonte]
            op = op if len(op) >= 3 else ap['atlas'][cor]
            self.sprite.append(op[int(rng.integers(len(op)))])
        self.escala = 1 + 0.03 * rng.normal(size=len(self.cones))
        self.lut = tabela_luz(rng, 0.5 if self.fonte else 1.0)
        self.med = json.loads(ARQ_MEDIDAS.read_text(encoding='utf-8'))
        pares = np.array(self.med['quadro']['pares'])
        self.pares = pares
        par = self.med['injecao'] if vies else sem_vies(self.med['injecao'])
        self.injetor = Injetor(par, self.cam, len(self.cones), np.random.default_rng(rng.integers(2 ** 32)), float(pares[:, 0].mean())) if injeta else None
        self.pose_de, self.ultimo, self.ant, self.sem_giro = {}, None, None, sem_giro
        self.video, self.filme, self.t_video = video, [], -1.0

    def renderiza(self, cones, xf, yf, th, rng):
        s = self.S[self.indice(xf, yf)]
        k = int(np.argmin(np.abs(self.banco_s - (s if self.fonte else np.mod(s, self.banco_s[-1])))))
        x, y = G.no_carro((th, xf, yf), self.xy[:, 0], self.xy[:, 1])
        vis = (x > 0.35) & (x < 8.0) & (np.abs(y) < x + 0.5)
        if self.fonte:   # nas pistas reconstruidas os cones muito adiante estariam atras de uma parede
            vis &= self.s_cone < s + 6.0
        borrao = 1 if self.ant is None else borrao_de(self.cam, th - self.ant, 0.065)
        self.ant = th
        img = desenha(self.cam, _abre(self.banco[k][1]), [(x[j], y[j], self.sprite[j], self.escala[j]) for j in np.flatnonzero(vis)], rng, borrao, self.lut)
        self.pose_de[id(img)] = (th, xf, yf)
        return img

    def quadro(self, t_c, rng):
        dt, idade = self.pares[int(rng.integers(len(self.pares)))]
        return t_c + dt, idade

    def gancho_main(self, m, car):
        self.cam.aplica(m)
        car.v_filt.n = int(round(0.5 / S.DT))      # media movel do encoder (20 amostras no carro, ~0,5 s)
        self.media_v = [0.0] * car.v_filt.n
        original = m.detecta_cones

        def detecta(img):
            pose = self.pose_de.pop(id(img), None)
            if pose is None:
                return self.ultimo[1] if self.ultimo is not None and self.ultimo[0] is img else original(img)
            det = original(img)
            if self.injetor:
                chao = m.no_chao([c['u'] for c in det], [c['v_pe'] for c in det]) if det else (np.zeros(0), np.zeros(0))
                det = self.injetor(det, chao, self.xy, pose)
            self.ultimo = (img, det)
            return det
        m.detecta_cones = detecta
        if getattr(m, 'CAMINHO', 'atual') != 'atual':
            if 'fva_car' not in sys.modules:    # o main.py importa fva_car.caminho no 1o quadro, ja sem veiculo_real no sys.path
                pacote = types.ModuleType('fva_car')
                pacote.__path__ = [str(REAL / 'fva_car')]
                sys.modules['fva_car'] = pacote
            P = importlib.import_module('fva_car.caminho').P   # o main.py copia P ao criar o planejador; modulo novo a cada carga: nao vaza entre corridas
            assert set(self.troca_p) <= set(P), (self.troca_p, 'nao esta em caminho.P')
            P.update(self.troca_p)

    def gancho_passo(self, t, m, car, estado):
        self.media_v = self.media_v[1:] + [car.v]
        car.v = sum(self.media_v) / len(self.media_v)
        if self.sem_giro:
            car.w_imu = np.nan
        if not self.video or t - self.t_video < 0.0999:
            return
        self.t_video = t
        x, y, th, v = estado
        cam = None
        if self.ultimo is not None:
            im = Image.fromarray(self.ultimo[0][..., ::-1])
            d = ImageDraw.Draw(im)
            for c in self.ultimo[1]:
                d.rectangle([c['u0'], c['v0'], c['u0'] + c['largura'], c['v0'] + c['altura']], outline=(0, 255, 0) if c['cor'] == 'verde' else (255, 40, 40), width=2)
            b = io.BytesIO()
            im.resize((480, 360)).save(b, 'JPEG', quality=80)
            cam = b.getvalue()
        self.filme.append(dict(t=t, x=x, y=y, th=th, v=v, st=car.st, vref=car.vref, plano=plano(m, x, y, th), cam=cam))


def plano(m, x, y, th):
    # o caminho que o controle acredita seguir, no mundo simulado: pontos do metodo novo (odometro do main.py) ou o arco (e, psi, c) do atual
    est = m._estado
    pts = getattr(est.get('caminho'), 'pts', None)
    if pts is not None and est.get('pose', {}).get('hist'):
        _, thm, xm, ym = est['pose']['hist'][-1]
        xc, yc = G.no_carro((thm, xm, ym), np.asarray(pts)[:, 0], np.asarray(pts)[:, 1])
    elif 'fita' in est and est.get('visto'):
        e, psi, c = est['fita']
        xc = np.linspace(0.0, 2.0, 25)
        yc = e + xc * np.tan(psi) + (c if np.isfinite(c) else 0.0) * xc ** 2
    else:
        return None
    return np.column_stack(G.mundo(np.array([th, x + L * np.cos(th), y + L * np.sin(th)]), xc, yc))


def _centro_de_segmentos(segmentos, ds=0.02):
    k = np.concatenate([np.full(int(round(n / ds)), c) for n, c in segmentos])
    th = np.concatenate([[0.0], np.cumsum(k) * ds])
    X = np.concatenate([[0.0], np.cumsum(np.cos(th[:-1] + k * ds / 2)) * ds])
    Y = np.concatenate([[0.0], np.cumsum(np.sin(th[:-1] + k * ds / 2)) * ds])
    return X, Y, th, np.append(k, k[-1]), np.arange(len(th)) * ds


def _reto(n):
    return (n, 0.0)


def _arco(graus, R):
    return (np.deg2rad(abs(graus)) * R, float(np.sign(graus)) / R)


def _estreito(w):
    desce = (1.6 - w) / 0.25   # m, estreita 0,25 m por metro
    return dict(seg=[_reto(18.0 + 2 * desce)], larg=[(0, 1.6), (5, 1.6), (5 + desce, w), (8 + desce, w), (8 + 2 * desce, 1.6)])


SINTETICOS = {   # + = esquerda; largura [(s, m)]; falta = (cor, s0, s1)
    'reta': dict(seg=[_reto(22.0)]),
    'curva_esq': dict(seg=[_reto(6.0), _arco(90, 1.5), _reto(8.0)]),
    'curva_dir': dict(seg=[_reto(6.0), _arco(-90, 1.5), _reto(8.0)]),
    'retorno': dict(seg=[_reto(6.0), _arco(180, 2.2 - 0.6), _reto(9.0)]),   # fileira de fora com raio 2,2 m
    'estreito_1.0': _estreito(1.0),
    'estreito_0.8': _estreito(0.8),
    'falta_fileira': dict(seg=[_reto(9.0), _arco(90, 2.0), _reto(6.0)], falta=('vermelho', 7.0, 9.0)),   # fileira de fora, logo antes da curva
    # partida do repouso
    'partida_1.2': dict(seg=[_reto(9.0)]),
    'partida_2.0': dict(seg=[_reto(9.0)], larg=[(0, 2.0)]),
    'partida_2.5': dict(seg=[_reto(9.0)], larg=[(0, 2.5)]),
    'partida_curva': dict(seg=[_reto(2.0), _arco(90, 1.5), _reto(5.0)]),   # curva a 2 m do eixo dianteiro
}


def pista_sintetica(nome, semente=0):
    d = SINTETICOS[nome]
    rng = np.random.default_rng([11, semente, list(SINTETICOS).index(nome)])
    X, Y, TH, K, s = _centro_de_segmentos(d['seg'])
    larg = np.interp(s, *np.array(d.get('larg', [(0, 1.2)])).T)
    cones = []
    curvas = s[np.flatnonzero((np.abs(K) > 0.1))]
    for cor, lado in (('verde', 1.0), ('vermelho', -1.0)):
        fx, fy = X - lado * larg / 2 * np.sin(TH), Y + lado * larg / 2 * np.cos(TH)
        a = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(fx), np.diff(fy)))])   # arco da fileira: o espacamento e medido nela
        p = rng.uniform(0.0, 0.4)
        while p < a[-1]:
            sc = float(np.interp(p, a, s))
            if not (d.get('falta') and d['falta'][0] == cor and d['falta'][1] <= sc <= d['falta'][2]):
                cones.append((cor, float(np.interp(p, a, fx) + rng.normal(0, 0.02)), float(np.interp(p, a, fy) + rng.normal(0, 0.02))))
            adiante = curvas[curvas > sc + 0.05]
            if np.any(np.abs(curvas - sc) <= 0.05) or (d.get('falta') and d['falta'][1] - 2.0 < sc < d['falta'][2] + 2.0):
                passo = rng.uniform(0.62, 0.76)
            elif sc < 3.0:
                passo = rng.uniform(0.6, 1.0)      # partida
            else:
                passo = rng.uniform(0.7, 2.45)
                if len(adiante):
                    passo = min(passo, max(float(np.interp(adiante[0], s, a)) - p, 0.7))
            p += passo
    y0, th0 = rng.uniform(-0.08, 0.08), np.deg2rad(rng.uniform(-4, 4))
    antes = np.arange(-50, 0) * 0.02
    return Pista(nome, np.concatenate([antes, X]), np.concatenate([0 * antes, Y]), cones, float(s[-1] - 3.0), (-L, y0, th0), e_fora=1.2, largura=(s, larg), s0=1.0)


def _suave(a, n):
    return np.convolve(np.pad(a, (n // 2, n - 1 - n // 2), mode='edge'), np.ones(n) / n, mode='valid')


@lru_cache(None)
def _reconstroi(run):
    g = gabarito(run)
    Q = g['Q']
    s = G.trajeto(Q)[0]
    s_fim = float(s[quadros_validos(g)[-1]])
    su, iu = np.unique(s, return_index=True)
    grade = np.arange(0.0, s_fim, 0.05)
    px, py = (_suave(np.interp(grade, su, Q[iu, k]), 15) for k in (2, 3))
    px[0], py[0] = Q[0, 2], Q[0, 3]
    nx, ny = -np.gradient(py), np.gradient(px)
    n = np.maximum(np.hypot(nx, ny), 1e-9)
    nx, ny = nx / n, ny / n
    # centro = trajeto + desvio lateral ate o meio das fileiras (medido com 2 peso 1, suposto com 1 peso 0,3), suavizado; sem cones, o trajeto
    obs = []
    for chave, peso in (('centro', 1.0), ('cheio', 0.3)):
        for sk, c in zip(g['grade'], g[chave]):
            if sk >= s_fim or not np.isfinite(c[0]):
                continue
            j = np.flatnonzero(np.abs(grade - sk) < 1.0)
            j = j[np.argmin(np.hypot(px[j] - c[0], py[j] - c[1]))]
            o = (c[0] - px[j]) * nx[j] + (c[1] - py[j]) * ny[j]
            if abs(o) < 1.0:
                obs.append((grade[j], o, peso))
    obs = np.array(obs)
    K = np.exp(-0.5 * ((grade[:, None] - obs[None, :, 0]) / 0.5) ** 2) * obs[None, :, 2]
    desvio = (K @ obs[:, 1]) / (K.sum(1) + 0.2)
    X, Y = _suave(px + desvio * nx, 9), _suave(py + desvio * ny, 9)
    # estende 0,5 m antes e 3 m depois, e reamostra a cada 2 cm
    t0, t1 = np.arctan2(Y[8] - Y[0], X[8] - X[0]), np.arctan2(Y[-1] - Y[-12], X[-1] - X[-12])
    d0, d1 = np.arange(-0.5, 0, 0.05), np.arange(0.05, 3.0, 0.05)
    X = np.concatenate([X[0] + d0 * np.cos(t0), X, X[-1] + d1 * np.cos(t1)])
    Y = np.concatenate([Y[0] + d0 * np.sin(t0), Y, Y[-1] + d1 * np.sin(t1)])
    a = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    q = np.arange(0.0, a[-1], 0.02)
    X, Y = np.interp(q, a, X), np.interp(q, a, Y)
    # limpa: junta cones da mesma cor a menos de 25 cm; tira o que ficou dentro do caminho (< 25 cm do centro) ou a mais de 2 m dele
    cones, juntos = [], 0
    for c in sorted((c for c in g['cones'] if c['s'] <= s_fim + 1.5), key=lambda c: -c['n']):
        if any(k['verde'] == c['verde'] and np.hypot(k['x'] - c['x'], k['y'] - c['y']) < 0.25 for k in cones):
            juntos += 1
            continue
        cones.append(c)
    dist = np.array([np.hypot(X - c['x'], Y - c['y']).min() for c in cones])
    dentro, longe = int((dist < 0.25).sum()), int((dist > 2.0).sum())
    cones = [('verde' if c['verde'] else 'vermelho', c['x'], c['y']) for c, d in zip(cones, dist) if 0.25 <= d <= 2.0]
    s_cones = [q[np.argmin(np.hypot(X - c[1], Y - c[2]))] for c in cones]
    S_fim = float(min(max(s_cones) - 2.0, q[-1] - 3.2))
    duas = [float(q[np.argmin(np.hypot(X - c[0], Y - c[1]))]) for sk, c in zip(g['grade'], g['centro']) if sk < s_fim and np.isfinite(c[0])]
    largs = g['larg'][np.isfinite(g['centro'][:, 0])]
    info = dict(cones=len(cones), juntados=juntos, no_caminho=dentro, fora=longe, largura_med=float(np.median(largs)), sem_giro=g['sem_giro'])
    return (X, Y, cones, S_fim, np.array(duas)), info


def pista_gravada(run):
    (X, Y, cones, S_fim, duas), info = _reconstroi(run)
    p = Pista('rec_' + run[9:], X, Y, cones, S_fim - 0.5, (0.0, 0.0, 0.0), e_fora=1.5, fonte=run, duas=duas - 0.5, s0=0.5)
    p.info = info
    return p


MUNDOS = ['rec:' + r[9:] for r in CORRIDAS] + list(SINTETICOS)


def mundo(nome, semente=0):
    return pista_gravada('20261030_' + nome[4:]) if nome.startswith('rec:') else pista_sintetica(nome, semente)


# ---------------------------------------------------------------- uma corrida simulada
def dist_segmento(cones_xy, traseira, dianteira):
    # (passos, cones): distancia de cada cone ao segmento eixo traseiro -> dianteiro
    ab = dianteira - traseira
    ap = cones_xy[None] - traseira[:, None]
    t = np.clip((ap * ab[:, None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-12)[:, None], 0.0, 1.0)
    return np.linalg.norm(ap - t[..., None] * ab[:, None], axis=2)


def episodios(t, parado, minimo=0.3):
    d = np.diff(np.concatenate([[0], parado.astype(int), [0]]))
    return [(t[a], t[b - 1]) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if t[b - 1] - t[a] >= minimo]


def metricas(r, p):
    P = r['passo']
    t, x, y, th, v, st, e = P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4], P[:, 5], P[:, 11]
    tr = np.column_stack([x, y])
    d = dist_segmento(p.xy[:, :2], tr, tr + L * np.column_stack([np.cos(th), np.sin(th)]))
    por_cone = d.min(0)
    k = t > 2.0
    paradas = episodios(t[t > 3.0], v[t > 3.0] < 0.05)
    anda = v > 0.15
    ini = t[anda][0] if anda.any() else np.nan
    t05 = t[v >= 0.5][0] if np.any(v >= 0.5) else np.nan
    return dict(motivo=r['motivo'], s=float(P[-1, 13]), S_fim=p.S_fim, t_fim=float(r['t_fim'] if r['t_fim'] is not None else t[-1]), t_ini=float(ini), t05=float(t05),
                dmin=float(por_cone.min()), toques=int((por_cone < TOQUE).sum()), tocados=np.flatnonzero(por_cone < TOQUE).tolist(),
                s_toques=sorted(round(float(p.s_cone[j]), 1) for j in np.flatnonzero(por_cone < TOQUE)),
                e_max=float(np.abs(e[k]).max()) if k.any() else np.nan, e_p95=float(np.percentile(np.abs(e[k]), 95)) if k.any() else np.nan,
                n_paradas=len(paradas), t_parado=float(sum(b - a for a, b in paradas)),
                v_med=float(np.median(v[anda])) if anda.any() else 0.0, sat=float(np.mean(np.abs(st[anda]) >= np.deg2rad(19.5))) if anda.any() else np.nan,
                com_medida=float(r['com_medida']))


def tarefa(a):
    p = mundo(a['mundo'], a['semente'])
    p.prepara(a['semente'], video=a.get('video', False), sem_giro=a.get('sem_giro', False), vies=a.get('vies', False), variante=a.get('variante', 'base'))
    med = p.med
    m0 = disco()[0]
    rng = np.random.default_rng([5, a['semente']])
    vel = med['velocidade']
    planta = Planta(vel['K'] * rng.uniform(0.75, 1.15), vel['tau'], vel['zona'], vel['atraso'], S.DT)   # K varia com a bateria
    cfg = dict(mundo=p, semente=a['semente'], mapa=m0.MAPA_CONES, fuzzy=m0.SUPERVISOR == 'fuzzy', T_FIM=p.S_fim / 0.3 + 15.0,
               x0=p.partida[0], y0=p.partida[1], th0=p.partida[2], e_fora=p.e_fora, lat_img=LAT_IMG, jit_img=JIT_IMG, ganho_dir=a.get('ganho', GANHO_DIR),
               bias_gyro=np.deg2rad(rng.uniform(-0.6, 0.6)), ruido_gyro=np.deg2rad(med['giro']['ruido']), escala_gyro=rng.uniform(0.95, 1.05),
               escala_v=rng.uniform(0.92, 1.08), planta_v=planta, quadro=p.quadro, gancho_main=p.gancho_main, gancho_passo=p.gancho_passo,
               const_CAMINHO=a['metodo'], const_V_REF=a['v'], const_ANTECIPA_DIRECAO=a['antecipa'], **DIR[a['direcao']])
    try:
        r = S.roda(cfg)
    except Exception as ex:   # um metodo quebrado nao derruba a varredura
        import traceback
        return dict(a, erro=f'{type(ex).__name__}: {ex}', pilha=traceback.format_exc())
    P = r['passo']
    ok = [q for q in r['quadros'] if q['medida'] is not None]
    return dict(a, **metricas(r, p), traj=P[::4][:, [0, 1, 2, 3, 4, 5, 13, 11]], filme=p.filme,
                medidas=np.array([(q['t'], q['medida'][0]) for q in ok]).reshape(-1, 2))


# ---------------------------------------------------------------- figuras e video
CORES = dict(atual=(220, 0, 220), novo=(255, 140, 0))


def figura(nome, res):
    import matplotlib.pyplot as plt
    p = mundo(nome, 0)
    metodos = sorted({r['metodo'] for r in res})
    fig, axs = plt.subplots(len(metodos), 1, figsize=(14, 7 * len(metodos)), squeeze=False)
    for ax, met in zip(axs[:, 0], metodos):
        for cor, c in (('verde', 'green'), ('vermelho', 'red')):
            q = p.xy[(p.xy[:, 2] > 0.5) == (cor == 'verde')]
            ax.plot(q[:, 0], q[:, 1], 'o', color=c, ms=5)
        ax.plot(p.X, p.Y, '--', color='0.6', lw=1, label='centro')
        linhas = [r for r in res if r['metodo'] == met and r['semente'] == 0]   # os mundos sinteticos mudam com a semente: o desenho e o da 0
        for r in linhas:
            T = r['traj']
            ax.plot(T[:, 1] + L * np.cos(T[:, 3]), T[:, 2] + L * np.sin(T[:, 3]), lw=1.2,
                    label=f"v {r['v']} ant {r['antecipa']} {r['direcao']} {r.get('variante', '')}: {r['motivo']} ({r['s']:.0f}/{r['S_fim']:.0f} m), min {100 * r['dmin']:.0f} cm, {r['toques']} toques")
            for j in r['tocados']:
                ax.plot(*p.xy[j, :2], 'kx', ms=11, mew=2)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc='best')
        ax.set_title(f'{nome} -- {met} (eixo dianteiro, semente 0; x = cone tocado)')
    fig.tight_layout()
    fig.savefig(FIG / f"sim_{nome.replace(':', '_')}.png", dpi=90)
    plt.close(fig)


def _painel(p, r, k):
    f = r['filme'][min(k, len(r['filme']) - 1)]
    W, H, E = 480, 400, 70.0   # px, px, px por metro
    im = Image.new('RGB', (W, H + 360), (25, 25, 25))
    d = ImageDraw.Draw(im)

    def px(q):
        return [(float((a - f['x']) * E + W / 2), float(H / 2 - (b - f['y']) * E)) for a, b in np.atleast_2d(q)]
    d.line(px(np.column_stack([p.X, p.Y])[::5]), fill=(90, 90, 90), width=1)
    for j, ((u, v), c) in enumerate(zip(px(p.xy[:, :2]), p.xy[:, 2])):
        d.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(0, 190, 60) if c > 0.5 else (230, 40, 40))
    feitos = np.array([(g['x'], g['y']) for g in r['filme'][:k + 1]])
    tr = feitos
    th = np.array([g['th'] for g in r['filme'][:k + 1]])
    toc = dist_segmento(p.xy[:, :2], tr, tr + L * np.column_stack([np.cos(th), np.sin(th)])).min(0) < TOQUE
    for u, v in px(p.xy[toc, :2]) if toc.any() else []:
        d.ellipse([u - 11, v - 11, u + 11, v + 11], outline=(255, 255, 0), width=3)
    if len(feitos) > 1:
        d.line(px(feitos), fill=(120, 120, 220), width=1)
    if f['plano'] is not None and len(f['plano']) > 1:
        d.line(px(f['plano']), fill=CORES.get(r['metodo'], (255, 255, 255)), width=3)
    c, s = np.cos(f['th']), np.sin(f['th'])
    canto = [(f['x'] + a * c - b * s, f['y'] + a * s + b * c) for a, b in ((-0.05, 0.125), (L + 0.08, 0.125), (L + 0.08, -0.125), (-0.05, -0.125))]
    d.polygon(px(canto), outline=(255, 255, 255), width=2)
    fim = f"   FIM: {r['motivo']}" if k >= len(r['filme']) - 1 else ''
    d.text((8, 6), f"{r['metodo'].upper()}  {p.nome}  V_REF {r['v']}  antecipa {r['antecipa']}  direcao {r['direcao']}", fill=CORES.get(r['metodo'], (255, 255, 255)))
    d.text((8, 20), f"t {f['t']:5.1f} s  v {f['v']:.2f} (ref {f['vref']:.2f})  esterco {np.degrees(f['st']):+5.1f}  toques {int(toc.sum())}{fim}", fill=(255, 255, 255))
    if f['cam'] is not None:
        im.paste(Image.open(io.BytesIO(f['cam'])), (0, H))
    return im


def video(a):
    nome, res = a
    import av
    p = mundo(nome, 0)
    n = max(len(r['filme']) for r in res)
    arq = FIG / f"sim_{nome.replace(':', '_')}.mp4"
    with av.open(str(arq), 'w') as saida:
        try:
            fluxo = saida.add_stream('libx264', rate=10)
        except Exception:
            fluxo = saida.add_stream('mpeg4', rate=10)
        fluxo.width, fluxo.height, fluxo.pix_fmt = 480 * len(res), 760, 'yuv420p'
        fluxo.options = {'crf': '28'}
        for k in range(n):
            quadro = Image.new('RGB', (480 * len(res), 760))
            for i, r in enumerate(res):
                quadro.paste(_painel(p, r, k), (480 * i, 0))
                if i:
                    ImageDraw.Draw(quadro).line([(480 * i, 0), (480 * i, 760)], fill=(255, 255, 255), width=3)
            saida.mux(fluxo.encode(av.VideoFrame.from_image(quadro)))
        saida.mux(fluxo.encode())
    return arq.name


# ---------------------------------------------------------------- medidas
def _mede_corrida(run):
    # do video real: observacoes contra o gabarito, fundos limpos e cones recortados
    import av
    m, cam = disco()
    rid = CORRIDAS.index(run)
    g = gabarito(run)
    Q, D = g['Q'], g['D']
    s = G.trajeto(Q)[0]
    ts = _csv(run, 'video_timestamps.csv')['t']
    quadros = [f.to_ndarray(format='bgr24') for f in av.open(str(ROXO / run / 'camera.mp4')).decode(video=0)]
    obs, falsos, fundos, sprites, s_ult = [], [], [], [], -1.0
    validos = quadros_validos(g)
    for i in validos:
        o, f = observa(cam, g, i, D[D[:, 0] == i, 1:4], rid)
        obs += o
        falsos += f
        if s[i] - s_ult >= 0.4:
            s_ult = s[i]
            img = quadros[min(int(np.argmin(np.abs(ts - Q[i, 0]))), len(quadros) - 1)]
            cones = m.detecta_cones(img)
            fundos.append((float(s[i]), _jpeg(limpa_fundo(m, img, cones))))
            for c in cones:
                x, _ = m.no_chao(c['u'], c['v_pe'])
                if 0.8 < x < 1.8 and c['altura'] >= 40 and c['v_pe'] < m.CONE_LINHAS[1] - 3:
                    sp = recorta_cone(m, cam, img, c)
                    if sp:
                        sprites.append(dict(sp, corrida=run))
    escolha = []
    for cor in ('verde', 'vermelho'):
        op = [sp for sp in sprites if sp['cor'] == cor]
        escolha += [op[int(k)] for k in np.unique(np.linspace(0, len(op) - 1, 12).astype(int))] if op else []
    piso = np.median(np.concatenate([_abre(j)[300:470:4, 100:540:4].reshape(-1, 3) for _, j in fundos]), axis=0)
    dist = float(s[validos[-1]] - s[validos[0]])
    return dict(obs=obs, falsos=falsos, fundos=fundos, sprites=escolha, piso=piso.tolist(), n=len(validos), metros=dist, dt=float(np.median(np.diff(Q[:, 0]))))


def _mede_render(run):
    # as mesmas poses das corridas reais, na imagem desenhada, com o detector do main.py
    m, cam = disco()
    g = gabarito(run)
    Q = g['Q']
    s = G.trajeto(Q)[0]
    rng = np.random.default_rng([3, CORRIDAS.index(run)])
    ap = aparencia()
    banco = ap['fundos'][run]
    bs = np.array([b[0] for b in banco])
    sprite = []
    for c in g['cones']:
        cor = 'verde' if c['verde'] else 'vermelho'
        op = [x for x in ap['atlas'][cor] if x['corrida'] == run]
        op = op if len(op) >= 3 else ap['atlas'][cor]
        sprite.append(op[int(rng.integers(len(op)))])
    lut = tabela_luz(rng, 0.5)
    saida = {}
    for i in quadros_validos(g):
        x, y = G.no_carro(Q[i, 1:4], np.array([c['x'] for c in g['cones']]), np.array([c['y'] for c in g['cones']]))
        itens = [(x[j], y[j], sprite[j], 1 + 0.03 * np.sin(7.0 * j)) for j, c in enumerate(g['cones'])
                 if 0.35 < x[j] < 8.0 and abs(y[j]) < x[j] + 0.5 and s[i] - 0.5 <= c['s'] <= s[i] + 6.0]
        j0 = max(i - 1, 0)
        img = desenha(cam, _abre(banco[int(np.argmin(np.abs(bs - s[i])))][1]), itens, rng, borrao_de(cam, Q[i, 1] - Q[j0, 1], Q[i, 0] - Q[j0, 0]), lut)
        saida[int(i)] = m.detecta_cones(img)
    return saida


def _mad(a):
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if len(a) else 0.0


def resume(obs, falsos, n_quadros):
    # obs/falsos de observa(). Posicao: so corridas com giroscopio (0 e 1), onde o erro do gabarito e pequeno
    O, F = np.array(obs, float).reshape(-1, 9), np.array(falsos, float).reshape(-1, 7)
    bx = np.clip(np.searchsorted(BX, O[:, 3]) - 1, 0, len(BX) - 2)
    ba = np.clip(np.searchsorted(BA, O[:, 4]) - 1, 0, len(BA) - 2)
    visto = O[:, 5] > 0.5
    nb, na = len(BX) - 1, len(BA) - 1
    n2 = np.array([[np.sum((bx == i) & (ba == j)) for j in range(na)] for i in range(nb)])
    p2 = np.array([[visto[(bx == i) & (ba == j)].mean() if n2[i, j] else np.nan for j in range(na)] for i in range(nb)])
    r = dict(n_quadros=int(n_quadros), n=[int(np.sum(bx == i)) for i in range(nb)], P=[float(visto[bx == i].mean()) if np.any(bx == i) else np.nan for i in range(nb)],
             P2=p2.tolist(), n2=n2.tolist(), troca=[float(O[(bx == i) & visto, 8].mean()) if np.any((bx == i) & visto) else 0.0 for i in range(nb)])
    pos = visto & (O[:, 0] < 2)
    for eixo, col in (('x', 6), ('y', 7)):
        r['vies_' + eixo] = [float(np.median(O[pos & (bx == i), col])) if np.any(pos & (bx == i)) else 0.0 for i in range(nb)]
        r['desvio_' + eixo] = [_mad(O[pos & (bx == i), col]) for i in range(nb)]
    grupos = defaultdict(list)
    for k in np.flatnonzero(pos):
        grupos[(int(O[k, 0]), int(O[k, 2]), int(bx[k]))].append(O[k, 6:8])
    dentro = total = 0.0
    for chave, g in grupos.items():
        if len(g) >= 3:
            g = np.clip(np.array(g), -0.5, 0.5)
            ref = np.array([np.median(np.clip(O[pos & (bx == chave[2]), c], -0.5, 0.5)) for c in (6, 7)])
            dentro += np.sum((g - g.mean(0)) ** 2)
            total += np.sum((g - ref) ** 2)
    r['rho_pos'] = float(np.clip(1 - dentro / max(total, 1e-9), 0, 0.95))
    por = {(int(a), int(b), int(c)): v for a, b, c, v in O[:, [0, 1, 2, 5]]}
    seg = [(v, por[(a, b + 1, c)]) for (a, b, c), v in por.items() if (a, b + 1, c) in por]
    seg = np.array(seg)
    mm, md = (1 - seg[seg[:, 0] == 0, 1]).mean(), (1 - seg[seg[:, 0] == 1, 1]).mean()
    r['rho_perda'], r['p_perde_apos_perda'], r['p_perde_apos_visto'] = float(np.clip(mm - md, 0, 0.95)), float(mm), float(md)
    fb = np.clip(np.searchsorted(BX, F[:, 2]) - 1, 0, nb - 1)
    r['falsos'] = [float(np.sum(fb == i) / n_quadros) for i in range(nb)]
    r['falsos_total'] = float(len(F) / n_quadros)
    r['falsos_lado'] = [float(v) for v in np.histogram(np.abs(F[:, 3]), [0, 0.5, 1.0, 1.5, 2.5, 10])[0] / n_quadros]
    r['falsos_pool'] = [F[fb == i][:, [2, 3, 4]].round(3).tolist() for i in range(nb)]
    abertos, tam = [], []
    for linha in sorted(F.tolist()):   # quantos quadros seguidos o mesmo falso (preso ao chao) aparece
        a, q, _, _, v, X, Y = linha
        for g in abertos:
            if g[0] == a and 0 < q - g[1] <= 2 and g[2] == v and np.hypot(X - g[3], Y - g[4]) < 0.4:
                g[1], g[3], g[4], g[5] = q, X, Y, g[5] + 1
                break
        else:
            abertos.append([a, q, v, X, Y, 1])
        abertos = [g for g in abertos if g[0] == a]
        tam.append(0)
    r['n_fantasma'] = float(len(F) / max(_n_grupos(F), 1))
    return r


def _n_grupos(F):
    n, vivos = 0, []
    for a, q, _, _, v, X, Y in sorted(F.tolist()):
        vivos = [g for g in vivos if g[0] == a and q - g[1] <= 2]
        for g in vivos:
            if g[2] == v and g[1] < q and np.hypot(X - g[3], Y - g[4]) < 0.4:
                g[1], g[3], g[4] = q, X, Y
                break
        else:
            vivos.append([a, q, v, X, Y])
            n += 1
    return n


def sem_vies(par):
    # padrao: so o espalhamento. O vies que cresce com a distancia some com 1-2 graus/s de correcao no rumo da referencia (--mede mostra): e erro do gabarito
    zero = [0.0] * (len(BX) - 1)
    return dict(par, vies_mais_x=zero, vies_mais_y=zero, vies_real_x=zero, vies_real_y=zero)


def parametros_injecao(real, ren, dt_video):
    P2r, P2n = np.array(real['P2']), np.array(ren['P2'])
    for P2, r in ((P2r, real), (P2n, ren)):   # celula com pouca amostra usa a media da faixa de distancia
        raso = np.array(r['n2']) < 40
        P2[raso] = np.repeat(np.array(r['P'])[:, None], P2.shape[1], axis=1)[raso]
    P2r, P2n = np.nan_to_num(P2r), np.nan_to_num(P2n)
    mais = lambda k: np.sqrt(np.maximum(np.square(real[k]) - np.square(ren[k]), 0)).tolist()
    return dict(perde=np.clip(1 - P2r / np.maximum(P2n, 1e-6), 0, 1).tolist(), ganha=np.clip((P2r - P2n) / np.maximum(1 - P2n, 1e-6), 0, 1).tolist(),
                troca=np.clip(np.subtract(real['troca'], ren['troca']), 0, 1).tolist(),
                vies_mais_x=np.subtract(real['vies_x'], ren['vies_x']).tolist(), vies_mais_y=np.subtract(real['vies_y'], ren['vies_y']).tolist(),
                desvio_mais_x=mais('desvio_x'), desvio_mais_y=mais('desvio_y'), vies_real_x=real['vies_x'], vies_real_y=real['vies_y'],
                desvio_real_x=real['desvio_x'], desvio_real_y=real['desvio_y'], rho_pos=real['rho_pos'], rho_perda=real['rho_perda'], dt_video=dt_video,
                falso=np.maximum(np.subtract(real['falsos'], ren['falsos']), 0).tolist(), falsos_pool=real['falsos_pool'], n_fantasma=real['n_fantasma'])


def mede_tempos():
    # quadro processado = troca de proc_ms/idade_ms no lateral.csv (resolucao: o ciclo de controle, 20-30 ms)
    pares, vaos, proc = [], [], []
    for run in CORRIDAS:
        lat, car = _csv(run, 'lateral.csv'), _csv(run, 'car.csv')
        k = np.flatnonzero((np.diff(lat['proc_ms']) != 0) | (np.diff(lat['idade_ms']) != 0)) + 1
        k = k[np.isfinite(lat['idade_ms'][k])]
        dt, idade = np.diff(lat['t'][k]), lat['idade_ms'][k][1:] / 1000
        ok = (dt > 0) & (dt < 1.0)
        pares += np.column_stack([dt[ok], idade[ok]]).tolist()
        proc += (lat['proc_ms'][k] / 1000).tolist()
        tq, i = np.unique(lat['t_quadro'], return_index=True)
        v = np.interp(lat['t'][i], car['t'], car['v'])
        vaos += np.diff(tq)[v[1:] > 0.15].tolist()
    P = np.array(pares)
    pct = lambda a: [float(np.percentile(a, q)) for q in (50, 90, 99, 100)]
    return dict(quadros_por_s=float(1 / P[:, 0].mean()), intervalo=pct(P[:, 0]), idade=pct(P[:, 1]), proc=pct(proc), vao_medida=pct(vaos),
                vao_acima_05=float(np.mean(np.array(vaos) > 0.5)), pares=P[np.linspace(0, len(P) - 1, min(len(P), 3000)).astype(int)].round(4).tolist())


def mede_veiculo(ex):
    # velocidade: lei do main.py + Planta, ajustada ao v gravado. Direcao e giroscopio: corridas com giroscopio, 1a perna
    dire, parado = [], []
    for run in CORRIDAS:
        car, lat = _csv(run, 'car.csv'), _csv(run, 'lateral.csv')
        g = gabarito(run)
        t = np.arange(0.1, g['Q'][-1, 0], 0.03)
        if not g['sem_giro']:
            v, w = np.interp(t, car['t'], car['v']), np.interp(t, car['t'], car['w_imu'])
            dire.append((t, v, w, lat))
            parado += car['w_imu'][(car['v'] < 0.02) & (car['t'] < t[-1])].tolist()
    grade = list(itertools.product((0.8, 1.1, 1.5, 2.0), (0.3, 0.6, 1.0, 1.5), (0.2, 0.5, 0.9), (0.0, 0.1, 0.25)))   # K, tau, zona, atraso
    rms, (K, tau, zona, atraso) = min(ex.map(_erro_velocidade, grade, chunksize=3))
    medianas = []
    for run in CORRIDAS:
        t, vs, v = simula_velocidade((K, tau, zona, atraso), run)
        medianas.append((float(np.median(vs[vs > 0.15])), float(np.median(v[v > 0.15]))))
    velocidade = dict(rms=rms, K=K, tau=tau, zona=zona, atraso=atraso, medianas=medianas)
    ajustes = {'puro': (np.inf,), 'misto': (np.inf,)}
    for atraso in np.arange(0.0, 0.61, 0.03):
        for tau in np.arange(0.0, 0.46, 0.03):
            A_, b_ = [], []
            for t, v, w, lat in dire:
                st = np.interp(t - atraso, lat['t'], lat['st'])
                if tau > 0:
                    acc, f = st[0], np.empty_like(st)
                    for k, x in enumerate(st):
                        acc += 0.03 / (tau + 0.03) * (x - acc)
                        f[k] = acc
                    st = f
                k = (v > 0.2) & (t > 3.0)
                col = np.zeros((k.sum(), 1 + len(dire)))
                col[:, 0] = (v / L * np.tan(st))[k]
                col[:, 1 + len(b_)] = 1.0
                A_.append(col)
                b_.append(w[k])
            M, b = np.vstack(A_), np.concatenate(b_)
            sol = np.linalg.lstsq(M, b, rcond=None)[0]
            rms = float(np.sqrt(np.mean((M @ sol - b) ** 2)))
            for nome in ('puro', 'misto'):
                if (nome == 'misto' or tau == 0) and rms < ajustes[nome][0]:
                    ajustes[nome] = (rms, float(atraso), float(tau), float(sol[0]))
    parado = np.degrees(parado)
    return (velocidade,
            {k: dict(rms=a[0], atraso=a[1], tau=a[2], ganho=a[3]) for k, a in ajustes.items()},
            dict(bias=float(parado.mean()), ruido=float(parado.std()), n=len(parado), corridas_sem_giro=[r[9:] for r in CORRIDAS if np.isnan(_csv(r, 'car.csv')['w_imu']).all()]))


def mede(refaz=False):
    if ARQ_MEDIDAS.exists() and ARQ_APARENCIA.exists() and not refaz:
        imprime_medidas(json.loads(ARQ_MEDIDAS.read_text(encoding='utf-8')))
        return
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        reais = list(ex.map(_mede_corrida, CORRIDAS))
        with open(ARQ_APARENCIA, 'wb') as f:
            pickle.dump(dict(fundos={r: d['fundos'] for r, d in zip(CORRIDAS, reais)}, sprites=[s for d in reais for s in d['sprites']],
                             piso={r: d['piso'] for r, d in zip(CORRIDAS, reais)}), f)
        aparencia.cache_clear()
        rend = list(ex.map(_mede_render, CORRIDAS))
        vel, dire, giro = mede_veiculo(ex)
    m, cam = disco()
    n = sum(d['n'] for d in reais)
    real = resume([o for d in reais for o in d['obs']], [f for d in reais for f in d['falsos']], n)
    dt_video = float(np.median([d['dt'] for d in reais]))

    def do_desenho(injetor_par=None):
        obs, falsos = [], []
        for rid, (run, dets) in enumerate(zip(CORRIDAS, rend)):
            g = gabarito(run)
            xy = np.array([(c['x'], c['y'], c['verde']) for c in g['cones']], float)
            inj = Injetor(injetor_par, cam, len(xy), np.random.default_rng([9, rid])) if injetor_par else None
            for i in sorted(dets):
                det = dets[i]
                if inj:
                    chao = m.no_chao([c['u'] for c in det], [c['v_pe'] for c in det]) if det else (np.zeros(0), np.zeros(0))
                    det = inj(det, chao, xy, tuple(g['Q'][i, 1:4]))
                x, y, v = m._cones_no_chao(det)
                o, f = observa(cam, g, i, np.column_stack([x, y, v]), rid)
                obs += o
                falsos += f
        return resume(obs, falsos, n)
    ren = do_desenho()
    par = parametros_injecao(real, ren, dt_video)
    injetado = do_desenho(sem_vies(par))
    for r in (real, ren, injetado):
        r.pop('falsos_pool')
    deriva = {}
    for beta in (-1.0, -2.0):   # o vies com a distancia e do detector ou do rumo da referencia?
        obs, falsos = [], []
        for rid, run in enumerate(CORRIDAS):
            g = gabarito(run, beta)
            for i in quadros_validos(g):
                o, f = observa(cam, g, i, g['D'][g['D'][:, 0] == i, 1:4], rid)
                obs += o
                falsos += f
        r = resume(obs, falsos, n)
        deriva[str(beta)] = {k: r[k] for k in ('vies_x', 'vies_y', 'desvio_x', 'desvio_y')}
    ap = aparencia()
    cor = {c: [np.median([s['cor_med'] for s in ap['atlas'][c] if s['corrida'] == r] or [[np.nan] * 3], axis=0).round(0).tolist() for r in CORRIDAS] for c in ap['atlas']}
    med = dict(corridas=CORRIDAS, quadros=n, metros=sum(d['metros'] for d in reais), real=real, desenho=ren, desenho_injetado=injetado, injecao=par, deriva=deriva,
               quadro=mede_tempos(), velocidade=vel, direcao=dire, giro=giro,
               aparencia=dict(altura_cone=ap['altura_cone'], n_sprites={c: len(v) for c, v in ap['atlas'].items()}, n_fundos=sum(len(v) for v in ap['fundos'].values()),
                              piso_bgr=ap['piso'], cone_bgr=cor),
               gabarito={r[9:]: _reconstroi(r)[1] for r in CORRIDAS})
    ARQ_MEDIDAS.write_text(json.dumps(med), encoding='utf-8')
    imprime_medidas(med)


def imprime_medidas(med):
    R, D, I = med['real'], med['desenho'], med['desenho_injetado']
    print(f"\n{med['quadros']} quadros (carro andando, 1a perna), {med['metros']:.0f} m, 8 corridas. Gabarito = referencia aproximada, NAO e verdade de campo.")
    print('\nDETECCAO por distancia x          | ' + ' | '.join(f'{a:.1f}-{b:.1f}' for a, b in zip(BX[:-1], BX[1:])) + ' | total')
    linha = lambda nome, v, f='{:6.0f}', k=100: print(f'{nome:33s} | ' + ' | '.join(f.format(k * x).rjust(7) for x in v))
    linha('amostras reais (cone-quadro)', R['n'], '{:7.0f}', 1)
    for nome, chave, f, k in (('P(detectar) %', 'P', '{:.0f}', 100), ('cor errada %', 'troca', '{:.1f}', 100), ('vies x cm (+ = mais longe)', 'vies_x', '{:+.1f}', 100),
                              ('desvio x cm', 'desvio_x', '{:.1f}', 100), ('vies y cm (+ = esquerda)', 'vies_y', '{:+.1f}', 100), ('desvio y cm', 'desvio_y', '{:.1f}', 100),
                              ('falsos por quadro', 'falsos', '{:.3f}', 1)):
        for rot, r in (('real', R), ('desenho', D), ('desenho+injecao', I)):
            linha(f'{nome} [{rot}]', r[chave], f, k)
        print()
    print('VIES com o rumo da REFERENCIA corrigido (se some, e erro do gabarito e NAO e injetado; --vies injeta o medido sem correcao):')
    for beta, r in med['deriva'].items():
        for eixo in ('x', 'y'):
            linha(f'vies {eixo} cm [rumo {beta} graus/s]', r['vies_' + eixo], '{:+.1f}')
    print()
    print('P(detectar) real por angulo ate o eixo da camera (linhas = distancia; colunas 0-10, 10-20, 20-40 graus):')
    for (a, b), p, nn in zip(zip(BX[:-1], BX[1:]), R['P2'], R['n2']):
        print(f'  {a:.1f}-{b:.1f} m: ' + '  '.join(f'{100 * x:3.0f}% (n {k:4d})' for x, k in zip(p, nn)))
    for rot, r in (('real', R), ('desenho', D), ('desenho+injecao', I)):
        print(f"[{rot:15s}] falsos/quadro {r['falsos_total']:.3f} (por |y| 0-0,5/0,5-1/1-1,5/1,5-2,5/>2,5 m: {', '.join(f'{x:.3f}' for x in r['falsos_lado'])}), "
              f"cada um dura {r['n_fantasma']:.1f} quadros | perda apos perda {100 * r['p_perde_apos_perda']:.0f}%, apos visto {100 * r['p_perde_apos_visto']:.0f}% | erro preso ao cone {100 * r['rho_pos']:.0f}%")
    q = med['quadro']
    print(f"\nTEMPOS (p50/p90/p99/max, ms): intervalo entre quadros processados {'/'.join(f'{1000 * x:.0f}' for x in q['intervalo'])} ({q['quadros_por_s']:.1f} por s) | "
          f"processamento {'/'.join(f'{1000 * x:.0f}' for x in q['proc'])} | idade (carimbo -> medida) {'/'.join(f'{1000 * x:.0f}' for x in q['idade'])}")
    print(f"vao entre medidas validas andando (s): {'/'.join(f'{x:.2f}' for x in q['vao_medida'])}; acima de 0,5 s: {100 * q['vao_acima_05']:.1f}% | "
          f"imagem {LAT_IMG} s mais velha que o carimbo (testa_estacionaridade.py, nao remedido aqui)")
    v, d, g = med['velocidade'], med['direcao'], med['giro']
    print(f"VELOCIDADE (lei do main.py + acelerador integrador): K {v['K']:.2f} m/s^2 por u, zona morta {v['zona']:.2f} m/s, 1a ordem {v['tau']:.2f} s, atraso {v['atraso']:.2f} s; "
          f"rms {v['rms']:.3f} m/s em malha fechada com o vref gravado; sem freio {A_ATRITO} m/s^2 (suposto, parada.py)")
    print('  v mediana andando, sim/real por corrida: ' + ', '.join(f'{a:.2f}/{b:.2f}' for a, b in v['medianas']))
    for k, a in d.items():
        print(f"DIRECAO ({k}, 2 corridas com giroscopio): atraso {a['atraso']:.2f} s, 1a ordem {a['tau']:.2f} s, ganho {a['ganho']:.2f}, rms {a['rms']:.3f} rad/s")
    print(f"GIROSCOPIO parado: media {g['bias']:+.2f} graus/s, desvio {g['ruido']:.2f} graus/s (n {g['n']}). SEM GIROSCOPIO (w_imu todo nan): {', '.join(g['corridas_sem_giro'])}")
    ap = med['aparencia']
    piso = np.array(list(ap['piso_bgr'].values()))
    print(f"APARENCIA: {ap['n_fundos']} fundos, recortes {ap['n_sprites']}, altura de cone {100 * ap['altura_cone']:.1f} cm; piso (BGR) entre corridas {piso.min(0).astype(int)} a {piso.max(0).astype(int)}")
    print('GABARITO por corrida (cones usados | juntados | tirados do caminho | tirados longe | largura mediana):')
    for r, i in med['gabarito'].items():
        print(f"  {r}: {i['cones']:3d} | {i['juntados']} | {i['no_caminho']} | {i['fora']} | {i['largura_med']:.2f} m{'  (rumo pelo esterco: sem giroscopio)' if i['sem_giro'] else ''}")
    print('NAO MEDE: cone que o detector nunca viu, erro de calibracao da camera/horizonte, escala do encoder (a referencia usa o mesmo detector, homografia e odometria);\n'
          'falso persistente visto 3+ vezes de perto entra no gabarito como cone; erro de posicao so das 2 corridas com giroscopio.')


# ---------------------------------------------------------------- comparacao e validacao
COLUNAS = ('mundo', 'metodo', 'variante', 'v', 'antecipa', 'direcao', 'semente', 'motivo', 's', 'S_fim', 't_fim', 't_ini', 't05', 'dmin', 'toques', 's_toques',
           'e_max', 'e_p95', 'n_paradas', 't_parado', 'v_med', 'sat', 'com_medida', 'erro')


def le_corridas(arquivos):
    res = []
    for arq in arquivos:
        with open(arq, encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f, delimiter=';'):
                for k in COLUNAS[8:-1] + ('v', 'antecipa'):
                    if k != 's_toques':
                        r[k] = float(r[k]) if r[k] else np.nan
                res.append(r)
    return res


def _agrega(g):
    ok = [r for r in g if r['motivo'] == 'chegou']
    return (f"{len(ok):3d}/{len(g):<3d} {sum(r['toques'] == 0 for r in ok):3d}/{len(g):<3d} {sum(r['toques'] for r in g) / len(g):6.2f} "
            f"{100 * np.median([r['dmin'] for r in g]):5.0f} {100 * np.median([r['e_p95'] for r in g]):5.0f} {100 * max(r['e_max'] for r in g):5.0f} "
            f"{np.mean([r['n_paradas'] for r in g]):5.1f} {np.mean([r['t_parado'] for r in g]):6.1f} {np.median([r['v_med'] for r in g]):5.2f} {100 * np.mean([r['sat'] if np.isfinite(r['sat']) else 0 for r in g]):4.0f}")


CAB = 'chegou  limpa    toq/c  dmin   e95  emax paradas parado v med  sat'


def imprime_resultados(res):
    erros = [r for r in res if r.get('erro')]
    if erros:
        print(f"{len(erros)} CORRIDAS COM ERRO (fora das tabelas): {erros[0]['mundo']} {erros[0]['metodo']}: {erros[0]['erro']}")
    res = [r for r in res if not r.get('erro')]
    pistas = [r for r in res if not r['mundo'].startswith('partida')]
    chave = lambda r: (r['metodo'], r['variante'])
    if pistas:
        print(f"\nRESUMO por configuracao (pistas; limpa = chegou sem cone a menos de 20 cm; dmin e e95 medianos em cm; paradas e parado[s] por corrida)\n{'metodo':6s} {'variante':16s} {'v':>4s} {'ant':>4s} {'direcao':7s} {CAB}")
        for dirs in (True, False):
            grupos = defaultdict(list)
            for r in pistas:
                grupos[(*chave(r), r['v'], r['antecipa'], 'todas' if dirs else r['direcao'])].append(r)
            if not dirs:
                print('  por direcao:')
            for k, g in sorted(grupos.items()):
                print(f'{k[0]:6s} {k[1]:16s} {k[2]:4} {k[3]:4} {k[4]:7s} {_agrega(g)}')
        print(f"\nPOR MUNDO (todas as configuracoes juntas)\n{'mundo':16s} {'metodo':6s} {'variante':16s} {CAB}  falhas (motivo@s) | cones tocados em s")
        grupos = defaultdict(list)
        for r in pistas:
            grupos[(r['mundo'], *chave(r))].append(r)
        for k, g in sorted(grupos.items()):
            falhas = ' '.join(sorted({f"{r['motivo'].split()[0]}@{r['s']:.0f}" for r in g if r['motivo'] != 'chegou'}))
            toc = sorted({round(float(x)) for r in g for x in re.findall(r'\d+\.\d+', str(r['s_toques']))})
            print(f'{k[0]:16s} {k[1]:6s} {k[2]:16s} {_agrega(g)}  {falhas} | {toc if toc else ""}')
    partidas = [r for r in res if r['mundo'].startswith('partida')]
    if partidas:
        print(f"\nPARTIDA do repouso (t anda = v > 0,15; t 0,5 = v >= 0,5; medianas em s)\n{'mundo':16s} {'metodo':6s} {'variante':16s} andou   t anda t 0,5  chegou limpa  motivos")
        grupos = defaultdict(list)
        for r in partidas:
            grupos[(r['mundo'], *chave(r))].append(r)
        for k, g in sorted(grupos.items()):
            andou = [r for r in g if np.isfinite(r['t_ini'])]
            t05 = [r['t05'] for r in g if np.isfinite(r['t05'])]
            ok = [r for r in g if r['motivo'] == 'chegou']
            print(f"{k[0]:16s} {k[1]:6s} {k[2]:16s} {len(andou):2d}/{len(g):<3d} {np.median([r['t_ini'] for r in andou]) if andou else np.nan:6.1f} {np.median(t05) if t05 else np.nan:5.1f}  "
                  f"{len(ok):2d}/{len(g):<3d} {sum(r['toques'] == 0 for r in ok):2d}/{len(g):<3d} {'; '.join(sorted({r['motivo'] + '@' + format(r['s'], '.0f') for r in g if r['motivo'] != 'chegou'}))}")


def _metricas_serie(t, v, st, med_t, med_e, e_verdade, s, duas):
    anda = v > 0.15
    r = dict(v=np.median(v[anda]), v_p90=np.percentile(v[anda], 90), sat=np.mean(np.abs(st[anda]) >= np.deg2rad(19.5)), st=np.degrees(np.median(np.abs(st[anda]))))
    sinal = np.sign(st[anda][np.abs(st[anda]) > np.deg2rad(3)])
    r['inv'] = np.sum(np.diff(sinal) != 0) / max(anda.sum() * np.median(np.diff(t)), 1e-9)
    ae = np.abs(med_e)
    salto = np.abs(np.diff(med_e))[np.diff(med_t) < 0.3]
    r.update(e50=np.median(ae), e90=np.percentile(ae, 90), e30=np.mean(ae > 0.3), vies=np.median(med_e), salto=np.mean(salto > 0.3))
    perto = anda & np.any(np.abs(s[:, None] - duas[None]) < 0.1, axis=1)
    r.update(ev50=np.median(np.abs(e_verdade[perto])), ev95=np.percentile(np.abs(e_verdade[perto]), 95))
    return r


def real_da_corrida(run, p):
    car, lat = _csv(run, 'car.csv'), _csv(run, 'lateral.csv')
    g = gabarito(run)
    Q = g['Q']
    pr = pista_gravada(run)
    se = []
    for th, xf, yf in Q[:, 1:4]:
        e, _, s = pr.verdade(xf, yf, th)
        pr.i = pr.indice(xf, yf)
        se.append((s, e))
    se = np.array(se)
    anda = np.flatnonzero(Q[:, 7] > 0.15)
    chega = np.flatnonzero(se[:, 0] > p.S_fim)
    t0, t1 = Q[anda[0], 0], Q[chega[0], 0] if len(chega) else Q[-1, 0]
    t = lat['t'][(lat['t'] >= t0) & (lat['t'] <= t1)]
    v = np.interp(t, car['t'], car['v'])
    tq, i = np.unique(lat['t_quadro'], return_index=True)
    k = (lat['t'][i] >= t0) & (lat['t'][i] <= t1)
    n_proc = np.sum((np.diff(lat['proc_ms']) != 0) & (lat['t'][1:] >= t0) & (lat['t'][1:] <= t1))
    s = np.interp(t, Q[:, 0], se[:, 0])
    r = _metricas_serie(t, v, np.interp(t, lat['t'], lat['st']), tq[k], lat['e_med'][i][k], np.interp(t, Q[:, 0], se[:, 1]), s, p.duas)
    paradas = episodios(t, v < 0.05)
    r.update(medida=min(k.sum() / max(n_proc, 1), 1.0), tempo=t1 - t0, paradas=len(paradas), onde=[round(float(np.interp(a, t, s)), 1) for a, _ in paradas], chegou=len(chega) > 0)
    kk = (Q[:, 0] >= t0) & (Q[:, 0] <= t1)
    eixo = np.column_stack([np.cos(Q[kk, 1]), np.sin(Q[kk, 1])])
    dmin = dist_segmento(p.xy[:, :2], Q[kk, 2:4] - L * eixo, Q[kk, 2:4]).min(0)
    r['toques'] = int((dmin < TOQUE).sum())
    return r


def valida(sementes=5):
    tarefas = []
    for run in CORRIDAS:
        car = _csv(run, 'car.csv')
        v_ref = 1.5 if car['vref'].max() > 1.4 else 1.3
        sem_giro = bool(np.isnan(car['w_imu']).all())
        tarefas += [dict(mundo='rec:' + run[9:], metodo='atual', v=v_ref, antecipa=0.0, direcao=d, semente=k, sem_giro=sem_giro) for d in DIR for k in range(sementes)]
    with ProcessPoolExecutor(max_workers=max((os.cpu_count() or 2) - 1, 1)) as ex:
        res = list(ex.map(tarefa, tarefas))
    erros = [r for r in res if 'erro' in r]
    assert not erros, erros[0]['pilha'] if erros else ''
    chaves = [('v', 'v mediana [m/s]', 1, '{:.2f}'), ('v_p90', 'v p90', 1, '{:.2f}'), ('sat', 'direcao no batente %', 100, '{:.0f}'), ('st', '|esterco| mediano [graus]', 1, '{:.1f}'),
              ('inv', 'inversoes do esterco /s', 1, '{:.2f}'), ('e50', '|e medido| mediano cm', 100, '{:.0f}'), ('e90', '|e medido| p90 cm', 100, '{:.0f}'),
              ('e30', 'medidas com |e| > 30 cm %', 100, '{:.0f}'), ('vies', 'e medido mediano (sinal) cm', 100, '{:+.0f}'), ('salto', 'saltos > 30 cm %', 100, '{:.1f}'),
              ('medida', 'quadros com medida %', 100, '{:.0f}'), ('ev50', '|desvio do centro| mediano cm*', 100, '{:.0f}'), ('ev95', '|desvio do centro| p95 cm*', 100, '{:.0f}'),
              ('tempo', 'tempo ate o fim da pista s', 1, '{:.1f}'), ('paradas', 'paradas', 1, '{:.1f}'), ('toques', 'cones tocados', 1, '{:.1f}')]
    tudo = defaultdict(list)
    detalhe = {}
    for run in CORRIDAS:
        nome = 'rec:' + run[9:]
        p = pista_gravada(run)
        real = real_da_corrida(run, p)
        sims = {}
        for d in DIR:
            linhas = []
            for r in (r for r in res if r['mundo'] == nome and r['direcao'] == d):
                T = r['traj']
                k = T[:, 0] >= r['t_ini']
                s = _metricas_serie(T[k, 0], T[k, 4], T[k, 5], r['medidas'][:, 0], r['medidas'][:, 1], T[k, 7], T[k, 6], p.duas)
                s.update(medida=r['com_medida'], tempo=r['t_fim'] - r['t_ini'], paradas=r['n_paradas'], toques=r['toques'], chegou=r['motivo'] == 'chegou', motivo=r['motivo'], s=r['s'], s_toques=r['s_toques'])
                linhas.append(s)
            sims[d] = linhas
        detalhe[nome] = (real, sims, p.S_fim)
        for fonte, linhas in (('real', [real]), *sims.items()):
            tudo[fonte].append({c: np.mean([l[c] for l in linhas]) for c, *_ in chaves} | {'chegou': np.mean([l['chegou'] for l in linhas])})
    fontes = ['real', *DIR]
    print(f"\nVALIDACAO: metodo 'atual', {sementes} sementes por direcao, V_REF e giroscopio como em cada corrida. Coluna = real | " + ' | '.join(DIR))
    print(f"{'medida':32s} " + ' '.join(f'{r[9:]:>17s}' for r in CORRIDAS) + f" {'MEDIA':>17s}")
    for c, rotulo, k, f in chaves:
        celulas = [' '.join(f.format(k * tudo[fn][i][c]).rjust(5) for fn in fontes) for i in range(len(CORRIDAS))]
        media = ' '.join(f.format(k * np.mean([x[c] for x in tudo[fn]])).rjust(5) for fn in fontes)
        print(f'{rotulo:32s} ' + ' '.join(f'{x:>17s}' for x in celulas) + f' {media:>17s}')
    print('* so nos trechos em que o gabarito tem as duas fileiras; o centro foi tirado do proprio trajeto + cones: o desvio REAL sai menor do que foi')
    print('\nONDE FALHA (s em metros):')
    for nome, (real, sims, S_fim) in detalhe.items():
        txt = f"{nome} (fim {S_fim:.0f} m): real {'chegou' if real['chegou'] else 'nao chegou'}, paradas em s={real['onde']}"
        for d, ls in sims.items():
            falhas = [f"{l['motivo']} s={l['s']:.0f}" for l in ls if not l['chegou']]
            toc = sorted({x for l in ls for x in l['s_toques']})
            txt += f"\n    sim {d}: chegou {sum(l['chegou'] for l in ls)}/{len(ls)} {falhas if falhas else ''}; cones tocados em s={toc}"
        print(txt)
    (AQUI / 'rotulos' / 'sim_validacao.json').write_text(json.dumps({f: tudo[f] for f in fontes}, default=float), encoding='utf-8')


# ---------------------------------------------------------------- teste
def teste():
    # 1. distancia ao segmento eixo traseiro -> dianteiro
    tr = np.zeros((1, 2))
    d = dist_segmento(np.array([[0.18, 0.1], [-0.1, 0.0], [L + 0.1, 0.0], [L, -0.5]]), tr, tr + [L, 0.0])[0]
    assert np.allclose(d, [0.1, 0.1, 0.1, 0.5]), d
    assert episodios(np.arange(10) * 0.1, np.array([0, 1, 1, 1, 1, 1, 0, 1, 0, 0], bool)) == [(0.1, 0.5)]
    # 2. injecao: com deteccoes perfeitas, as taxas e os erros pedidos saem
    m, cam = disco()
    n = len(BX) - 1
    cel = lambda v: [[v] * (len(BA) - 1)] * n
    par = dict(perde=cel(0.3), ganha=cel(0.0), troca=[0.1] * n, vies_mais_x=[0.05] * n, vies_mais_y=[0.0] * n, desvio_mais_x=[0.04] * n, desvio_mais_y=[0.02] * n,
               vies_real_x=[0.0] * n, vies_real_y=[0.0] * n, desvio_real_x=[0.0] * n, desvio_real_y=[0.0] * n, rho_pos=0.5, rho_perda=0.5, dt_video=0.12,
               falso=[0.0, 0.0, 0.2, 0.0, 0.0, 0.0], falsos_pool=[[], [], [[1.7, 0.2, 1.0]], [], [], []], n_fantasma=3.0)
    mundo_xy = np.array([(1.2, 0.5, 1), (1.6, -0.5, 0), (2.2, 0.6, 1), (2.8, -0.6, 0)], float)
    pose = (0.0, 0.0, 0.0)
    assert cam.esperado(mundo_xy[:, 0], mundo_xy[:, 1]).all()
    perfeito = [dict(cor='verde' if v else 'vermelho', u=float(cam.pixel(x, y)[0][0]), v_pe=float(cam.pixel(x, y)[1][0]), u0=100, v0=150, largura=20, altura=30) for x, y, v in mundo_xy]
    inj = Injetor(par, cam, 4, np.random.default_rng(0))
    vistos = trocas = falsos = 0
    erros, perdas = [], []
    N = 6000
    for k in range(N):
        if k % 20 == 0:
            inj.z = inj.rng.normal(size=(4, 2))   # varias "montagens" para o desvio total aparecer
        saida = inj(list(perfeito), (mundo_xy[:, 0], mundo_xy[:, 1]), mundo_xy, pose)
        x, y = m.no_chao([c['u'] for c in saida], [c['v_pe'] for c in saida]) if saida else (np.zeros(0), np.zeros(0))
        v = np.array([c['cor'] == 'verde' for c in saida], bool)
        pares = [(i, j) for i, j in casa(x, y, v, mundo_xy[:, 0], mundo_xy[:, 1], mundo_xy[:, 2] > 0.5)]
        reais = [(i, j) for i, j in pares if np.hypot(x[i] - 1.7, y[i] - 0.2) > 1e-6]
        vistos += len(reais)
        trocas += sum(v[i] != (mundo_xy[j, 2] > 0.5) for i, j in reais)
        erros += [(x[i] - mundo_xy[j, 0], y[i] - mundo_xy[j, 1]) for i, j in reais]
        falsos += int(np.sum(np.hypot(x - 1.7, y - 0.2) < 1e-6))
        perdas.append(0 not in [j for _, j in reais])
    E, p = np.array(erros), np.array(perdas)
    assert abs(vistos / (4 * N) - 0.7) < 0.02, vistos / (4 * N)
    assert abs(p[1:][p[:-1]].mean() - 0.65) < 0.03, p[1:][p[:-1]].mean()   # q + rho (1 - q)
    assert abs(trocas / vistos - 0.1) < 0.012, trocas / vistos
    assert abs(np.median(E[:, 0]) - 0.05) < 0.006 and abs(E[:, 0].std() - 0.04) < 0.006 and abs(E[:, 1].std() - 0.02) < 0.004, (np.median(E[:, 0]), E.std(0))
    assert abs(falsos / N - 0.2) < 0.03, falsos / N
    # 3. mundos sinteticos: largura, espacamento, estreitamento, cores de um lado so, raio, sinal de e, retorno sem pular de perna
    for nome in SINTETICOS:
        for sem in range(3):
            q = pista_sintetica(nome, sem)
            s, larg = q.largura
            assert np.max(np.abs(np.diff(larg) / np.diff(s))) <= 0.3 + 1e-9, nome
            assert abs(larg.min() - {'estreito_1.0': 1.0, 'estreito_0.8': 0.8, 'partida_2.0': 2.0, 'partida_2.5': 2.5}.get(nome, 1.2)) < 1e-6, (nome, larg.min())
            K = np.gradient(q.TH) / 0.02
            for verde in (True, False):
                c = q.xy[(q.xy[:, 2] > 0.5) == verde]
                lado, passo = [], []
                for X, Y in c[:, :2]:
                    j = int(np.argmin(np.hypot(q.X - X, q.Y - Y)))
                    lado.append(-np.sin(q.TH[j]) * (X - q.X[j]) + np.cos(q.TH[j]) * (Y - q.Y[j]))
                    s_c = q.S[j]
                    assert abs(abs(lado[-1]) - np.interp(s_c, s, larg) / 2) < 0.12, (nome, X, Y, lado[-1])
                assert np.all(np.sign(lado) == (1 if verde else -1)), nome
                passo = np.hypot(*np.diff(c[:, :2], axis=0).T)
                falta = SINTETICOS[nome].get('falta')
                if falta and (falta[0] == 'verde') == verde:
                    assert 2.0 <= passo.max() <= 3.0, (nome, passo.max())   # o buraco de 2 m
                else:
                    assert passo.max() <= 2.6, (nome, passo.max())
                curvo = [passo[i] for i in range(len(passo)) if abs(np.interp(q.s_cone[(q.xy[:, 2] > 0.5) == verde][i], q.S, K)) > 0.3
                         and abs(np.interp(q.s_cone[(q.xy[:, 2] > 0.5) == verde][i] + 0.8, q.S, K)) > 0.3]
                assert not curvo or max(curvo) < 0.85, (nome, max(curvo))
    q = pista_sintetica('retorno', 0)
    assert abs(1 / np.max(np.abs(np.gradient(q.TH) / 0.02)) + 0.6 - 2.2) < 0.05
    e, psi, s = q.verdade(2.0, -0.1, 0.0)
    assert abs(e - 0.1) < 1e-6 and abs(psi) < 1e-6 and abs(s - 2.0) < 0.03, (e, psi, s)   # 10 cm a direita do centro: e = +10 cm
    q.i = 0
    s_ant = q.S[0]
    for j in range(0, len(q.S), 10):   # anda pela pista deslocado 30 cm: o progresso so cresce
        s = q.verdade(q.X[j] - 0.3 * np.sin(q.TH[j]), q.Y[j] + 0.3 * np.cos(q.TH[j]), q.TH[j])[2]
        assert s_ant - 0.05 < s < s_ant + 0.5, (j, s, s_ant)
        s_ant = s
    # 4. pistas reconstruidas
    for run in CORRIDAS:
        if not (AQUI / 'rotulos' / f'det_{run}.npz').exists():
            print('  pista gravada pulada (sem cache):', run)
            continue
        q = pista_gravada(run)
        dist = np.array([np.hypot(q.X - c[1], q.Y - c[2]).min() for c in q.cones])
        assert dist.min() >= 0.24 and q.S_fim > 12 and (q.xy[:, 2] > 0.5).any() and (q.xy[:, 2] < 0.5).any(), (run, dist.min(), q.S_fim)
    # 5. desenho + detector do main.py (precisa de --mede): acha os cones perto, no lugar certo
    if ARQ_APARENCIA.exists():
        ap = aparencia()
        rng = np.random.default_rng(1)
        banco = ap['fundos'][CORRIDAS[0]]
        achou, err = 0, []
        for k in range(30):
            sp = [ap['atlas'][c][int(rng.integers(len(ap['atlas'][c])))] for c in ('verde', 'vermelho')]
            pos = [(rng.uniform(1.0, 2.0), rng.uniform(0.3, 0.55)), (rng.uniform(1.0, 2.0), -rng.uniform(0.3, 0.55))]
            img = desenha(cam, _abre(banco[int(rng.integers(len(banco)))][1]), [(*pos[0], sp[0], 1.0), (*pos[1], sp[1], 1.0)], rng)
            x, y, v = m._cones_no_chao(m.detecta_cones(img))
            for (cx, cy), verde in zip(pos, (True, False)):
                d = np.hypot(x - cx, y - cy)
                d[v != verde] = 9
                if len(d) and d.min() < 0.25:
                    achou += 1
                    err.append(d.min())
        assert achou >= 48 and np.median(err) < 0.08, (achou, np.median(err))
        print(f'  desenho + detector: {achou}/60 cones achados, erro mediano {100 * np.median(err):.1f} cm')
    print('teste ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mede', action='store_true')
    ap.add_argument('--refaz', action='store_true')
    ap.add_argument('--teste', action='store_true')
    ap.add_argument('--valida', action='store_true')
    ap.add_argument('--metodo', help="atual,novo (padrao: os que o main.py tiver)")
    ap.add_argument('--v', default='1.0')
    ap.add_argument('--antecipa', default='0')
    ap.add_argument('--direcao', default='atraso,misto')
    ap.add_argument('--ganho', type=float, default=GANHO_DIR)
    ap.add_argument('--sementes', type=int)
    ap.add_argument('--mundos', default='todos', help='todos, pistas, partidas, ou nomes separados por virgula')
    ap.add_argument('--sem-giro', action='store_true')
    ap.add_argument('--vies', action='store_true', help='injeta tambem o vies de posicao medido (pessimista)')
    ap.add_argument('--sem-video', action='store_true')
    ap.add_argument('--saida', default='resultados')
    ap.add_argument('--variantes', default='base', help="trocas em fva_car.caminho.P para o 'novo': base,VAO_MAX=3.0,L_MIN_RAIO=0.6 (juntar com +)")
    ap.add_argument('--primeira', type=int, default=0, help='primeira semente (para somar rodadas)')
    ap.add_argument('--main', help='outra copia do main.py')
    ap.add_argument('--sem-figura', action='store_true')
    ap.add_argument('--resume', help='so imprime as tabelas destes CSVs (separados por virgula)')
    a = ap.parse_args()
    if a.resume:
        imprime_resultados(le_corridas([FIG / x for x in a.resume.split(',')]))
        return
    if a.main:
        global MAIN
        MAIN = Path(a.main).resolve()
        os.environ['SIM_MAIN'] = str(MAIN)
    if a.teste:
        teste()
        return
    if a.mede:
        mede(a.refaz)
        return
    if not (ARQ_MEDIDAS.exists() and ARQ_APARENCIA.exists()):
        sys.exit('rode antes: python sim_caminho.py --mede')
    if a.valida:
        valida(a.sementes or 5)
        return
    marca = lambda: ' '.join(hashlib.sha1(f.read_bytes()).hexdigest()[:10] for f in (MAIN, REAL / 'fva_car' / 'caminho.py') if f.exists())
    versao = marca()
    tem_novo = re.search(rb'^CAMINHO\s*=', MAIN.read_bytes(), re.M) is not None
    metodos = a.metodo.split(',') if a.metodo else (['atual', 'novo'] if tem_novo else ['atual'])
    if 'novo' in metodos and not tem_novo:
        sys.exit(f"{MAIN} nao tem a chave CAMINHO: 'novo' ficaria igual ao 'atual'")
    vs, ants, dirs, mundos = [float(x) for x in a.v.split(',')], [float(x) for x in a.antecipa.split(',')], a.direcao.split(','), a.mundos.split(',')
    variantes = a.variantes.split(',')
    mundos = [w for nome in mundos for w in {'todos': MUNDOS, 'pistas': [x for x in MUNDOS if not x.startswith('partida')], 'partidas': [x for x in MUNDOS if x.startswith('partida')]}.get(nome, [nome])]
    sementes = range(a.primeira, a.primeira + (a.sementes or 3))
    tarefas = [dict(mundo=w, metodo=mt, variante=var, v=v, antecipa=an, direcao=d, semente=k, ganho=a.ganho, sem_giro=a.sem_giro, vies=a.vies,
                    video=not a.sem_video and k == sementes[0] and v == vs[0] and an == ants[0] and d == dirs[-1] and var == variantes[0])
               for k in sementes for w in mundos for mt in metodos for var in (variantes if mt == 'novo' else ['base']) for v in vs for an in ants for d in dirs]
    print(f"{len(tarefas)} corridas simuladas ({len(mundos)} mundos, {metodos}, variantes {variantes}, v {vs}, antecipa {ants}, direcao {dirs}, sementes {list(sementes)}"
          f"{', SEM giroscopio' if a.sem_giro else ''}) | {MAIN.name} caminho.py {versao}", flush=True)
    FIG.mkdir(exist_ok=True)
    t0, res, arquivo = time.time(), [], FIG / f'sim_{a.saida}.csv'
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
        with open(arquivo, 'w', encoding='utf-8', newline='') as f:   # uma linha por corrida, gravada assim que sai
            saida = csv.DictWriter(f, COLUNAS, delimiter=';', extrasaction='ignore')
            saida.writeheader()
            for r in ex.map(tarefa, tarefas):
                saida.writerow(r)
                f.flush()
                res.append(r)
        videos = []
        for w in mundos:
            g = [r for r in res if r['mundo'] == w and 'erro' not in r]
            if not g:
                continue
            if not a.sem_figura:
                figura(w, g)
            filmes = sorted((r for r in g if r['filme']), key=lambda r: r['metodo'])
            if filmes:
                videos.append((w, filmes))
        nomes = list(ex.map(video, videos))
    imprime_resultados(res)
    erros = [r for r in res if 'erro' in r]
    if erros:
        print(erros[0]['pilha'])
    print(f"\nfiguras_chaves/{arquivo.name}{'' if a.sem_figura else ', sim_<mundo>.png'}{', videos: ' + ', '.join(nomes) if nomes else ''} | {time.time() - t0:.0f} s")
    if marca() != versao:
        print('AVISO: o main.py ou o caminho.py MUDOU durante a rodada; os resultados misturam versoes. Rode de novo.')


if __name__ == '__main__':
    main()
