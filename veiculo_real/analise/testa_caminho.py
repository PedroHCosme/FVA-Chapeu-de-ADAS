# -*- coding: utf-8 -*-
"""Testes do caminho novo. Rodar de veiculo_real/analise:  python testa_caminho.py [nome ...]"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('caminho', AQUI.parent / 'fva_car' / 'caminho.py')   # sem importar o pacote (hardware)
C = importlib.util.module_from_spec(_s)
_s.loader.exec_module(C)


def reta(y=0.0, x0=-0.5, x1=3.0, passo=0.1):
    return np.array([[x, y] for x in np.arange(x0, x1 + 1e-9, passo)])


def circulo(R, ate=2.0):
    th = np.arange(0.0, ate, 0.1 / R)
    return np.column_stack([R * np.sin(th), R - R * np.cos(th)])


def teste_geometria():
    r = reta(0.3, -0.5, 2.0)
    s, e = C.projeta(r)
    assert abs(e - 0.3) < 1e-9 and abs(s - 0.5) < 1e-9
    assert abs(C.rumo(r, s)) < 1e-9 and abs(C.curvatura(r, s)) < 1e-9
    c = circulo(1.5)
    assert abs(C.curvatura(c, 1.0) - 1 / 1.5) < 0.01
    assert abs(C.rumo(c, 1.0) - 1.0 / 1.5) < 0.02
    q = C.reamostra(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert len(q) == 11 and np.allclose(np.diff(q[:, 0]), 0.1)
    xy = C.para_carro((0.3, 1.0, 2.0), C.para_mundo((0.3, 1.0, 2.0), np.array([1.0]), np.array([0.5])))
    assert np.allclose(xy, [[1.0, 0.5]])


def teste_regras():
    perto = lambda a, b: abs(a - b) < 1e-3
    for w, s, d in ((1.17, 0, 0.585), (1.17, 2, 0.525), (2.5, 3, 1.25), (2.5, 5, 0.725), (0.8, 0, 0.4), (None, 3, 0.525)):
        assert perto(C.dist_uma(w, s), d), (w, s, C.dist_uma(w, s))
    for w, s, d in ((1.17, 0, 0.645), (1.17, 2, 0.525), (0.8, 0, 0.4)):
        assert perto(C.teto_dentro(w, s), d), (w, s, C.teto_dentro(w, s))
    for d, raio, r in ((0.76, 1.8, 0.61), (0.525, 1.6, 0.41), (0.5, 1.3, 0.275)):
        assert perto(C.ajuste_fora(d, raio), r), (d, raio)
    assert abs(C.v_comprimento(0.5) - 0.531) < 0.002 and abs(C.v_comprimento(2.06) - 1.30) < 0.002
    assert abs(C.v_curva(circulo(1.5), 0.0, 0.0) - 0.704) < 0.01
    assert C.v_curva(reta(), 0.0, 0.0) > 3.0

def teste_mapa():
    pose = (0.0, 0.0, 0.0)
    x, y, v = np.array([1.5, 1.5]), np.array([0.4, -0.4]), np.array([True, False])   # os dois dentro dos 24 graus
    m = C.integra(np.zeros((0, 8)), x, y, v, pose)
    m = C.integra(m, x, y, v, pose)
    assert len(m) == 2 and np.all(m[:, C.VISTAS] == 2)
    vazio = C.integra(m, x[:0], y[:0], v[:0], pose)          # detector mudo: ninguem leva falta
    assert np.all(vazio[:, C.FALTAS] == 0)
    um = C.integra(m, x[:1], y[:1], v[:1], pose)             # casou um confirmado: o outro, visivel, leva falta
    assert sorted(um[:, C.FALTAS]) == [0, 1]
    for _ in range(6):
        um = C.integra(um, x[:1], y[:1], v[:1], pose)
    assert len(um) == 1
    assert len(C.integra(um, x[:0], y[:0], v[:0], (0.0, 2.4, 0.0))) == 1     # 0,9 m atras: fica
    assert len(C.integra(um, x[:0], y[:0], v[:0], (0.0, 2.6, 0.0))) == 0     # 1,1 m atras: sai
    perto = C.integra(np.zeros((0, 8)), np.array([0.6, 1.5]), np.array([0.2, -0.4]), np.array([True, False]), pose)
    perto = C.integra(perto, np.array([0.6, 1.5]), np.array([0.2, -0.4]), np.array([True, False]), pose)
    perto = C.integra(perto, np.array([1.5]), np.array([-0.4]), np.array([False]), pose)
    assert np.all(perto[:, C.FALTAS] == 0)                    # abaixo de 0,8 m a camera nao ve o pe
    assert len(C.destrava(np.array([[1, 0, 1, 1, 0, 1, 0, 0], [2, 0, 1, 1, 0, 2, 0, 0.0]]))) == 1

def retorno(rc=1.6, w=1.2, passo=0.7, lado=1):
    # fileira de um retorno a esquerda: reta de ida, meia volta, reta de volta. lado = +1 a de dentro (esquerda), -1 a de fora
    r = rc - lado * w / 2
    ida = [(x, rc - r) for x in np.arange(-0.5, 2.0, passo)]
    th = np.arange(0.0, np.pi, passo / r)
    volta = [(2.0 + r * np.sin(t), rc - r * np.cos(t)) for t in th]
    fim = [(x, rc + r) for x in np.arange(2.0, -0.6, -passo)]
    return np.array(ida + volta + fim)


def teste_fileiras():
    xs = np.arange(-0.5, 3.1, 0.7)
    xy = np.array([(x, 0.6) for x in xs] + [(x, -0.6) for x in xs])
    cor = np.array([True] * len(xs) + [False] * len(xs))
    assert C.cadeia(xy, cor, True) == list(range(len(xs)))
    assert C.cadeia(xy, cor, False) == list(range(len(xs), 2 * len(xs)))
    for lado in (1, -1):
        f = retorno(lado=lado)
        seq = C.cadeia(f, np.ones(len(f), bool), True)
        assert len(seq) >= 6 and np.all(np.diff(seq) == 1), (lado, seq)

def teste_lado():
    assert C.lado(np.array([(0.2, 0.6), (0.9, 0.6)])) == 1
    th = np.arange(0.75, 1.5, 0.35)                      # curva a esquerda, raio 1,5, largura 1: a de fora, so ao longe
    fora = np.column_stack([2.0 * np.sin(th), 1.5 - 2.0 * np.cos(th)])
    assert fora[0, 0] > 1.0 and fora[-1, 1] > 0 and C.lado(fora) == -1
    assert C.lado(fora[:2]) == 0                          # poucos cones, nenhum perto: duvida
    assert C.lado(np.array([(0.5, 0.05)])) == 0
    m = np.zeros((1, 8))
    C.marca_lado(m, [0], 1)
    C.marca_lado(m, [0], -1)
    assert m[0, C.LADO] == 1
    C.marca_lado(m, [0], -1)
    assert m[0, C.LADO] == -1


def teste_meio():
    esq = np.array([(x, 0.6) for x in np.arange(-0.5, 3.1, 0.7)])
    dir_ = esq * np.array([1, -1])
    pts, origem, d, anc = C.meio(esq, dir_, None)
    assert np.max(np.abs(pts[:, 1])) < 0.02 and np.mean(origem == 0) > 0.8
    assert anc is not None and abs(anc[0] - 1.2) < 0.02
    pts, origem, d, anc = C.meio(esq, None, (1.2, 0.0))
    assert np.all(origem == 1) and abs(pts[0, 1] - 0.0) < 0.02
    assert abs(pts[-1, 1] - (0.6 - 0.525)) < 0.02          # R3 apos alguns metros
    assert np.max(np.abs(np.diff(d))) <= 0.3 * 0.1 + 1e-9
    pts, origem, d, anc = C.meio(None, dir_, None)
    assert abs(pts[-1, 1] - (-0.6 + 0.525)) < 0.02 and anc is None
    longe = dir_ - np.array([0.0, 2.5])                    # fileira de outra pista: par recusado
    pts, origem, d, anc = C.meio(esq, longe, None)
    assert np.all(origem == 1) and anc is None
    th = np.arange(0.0, 1.7, 0.35)                          # curva a esquerda, centro (0, 1,5), raio do meio 1,5, largura 1,2
    arco_de = lambda r: np.column_stack([r * np.sin(th), 1.5 - r * np.cos(th)])
    for e_, d_, r in ((arco_de(0.9), None, 0.9), (None, arco_de(2.1), 2.1)):
        pts, origem, d, anc = C.meio(e_, d_, (1.2, 0.0))
        rp = np.hypot(pts[:, 0], pts[:, 1] - 1.5)
        assert np.all(rp > 0.9 + 0.2) and np.all(rp < 2.1 - 0.2), (r, rp.min(), rp.max())   # dentro do corredor, do lado certo
    assert len(C.meio(np.array([(1.0, 0.6)]), None, None)[0]) == 0           # 1 cone sem caminho anterior
    assert len(C.meio(np.array([(1.0, 0.6)]), None, None, ant=reta())[0]) > 0


def teste_corta():
    pts = reta(0.0, 0.0, 3.0)
    q, n = C.corta(pts, np.array([(2.0, 0.15)]), [], 0)
    assert 1.8 - 1e-9 < q[-1, 0] < 1.95 and n == 0         # a ultima amostra livre e a de x = 1,8 (18 * 0,1 == 1.8)
    q, n = C.corta(pts, np.array([(2.0, 0.25)]), [], 0)
    assert len(q) == len(pts)
    fila = np.array([(1.5, 0.35), (1.5, -0.35)])           # passa no meio de dois cones: so o cruzamento pega
    q, n = C.corta(pts, fila, [fila], 0)
    assert q[-1, 0] < 1.5
    c = circulo(0.9)
    q, n = C.corta(c, np.zeros((0, 2)), [], 0)
    assert len(q) == len(c) and n == 1
    q, n = C.corta(c, np.zeros((0, 2)), [], 2)
    assert len(q) < len(c) and n == 3


def _res(pts, t=0.0, n=1, cones=np.zeros((0, 2)), salto=0):
    return C.Resultado(n, t, pts, np.zeros(len(pts)), np.full((len(pts), 2), np.inf), cones, 1.2, salto)


def teste_planejador():
    pl, pose = C.Planejador(), (0.0, 0.0, 0.0)
    xs = np.arange(0.8, 3.1, 0.7)
    x, y = np.concatenate([xs, xs]), np.concatenate([0.6 + 0 * xs, -0.6 + 0 * xs])
    v = y > 0
    for k in range(3):
        r = pl.quadro(x, y, v, pose, 0.1 * k)
    assert r.n == 3 and np.max(np.abs(r.pts[:, 1])) < 0.05 and abs(r.largura - 1.2) < 0.05
    assert r.folga.shape == (len(r.pts), 2) and np.all(r.folga[np.isfinite(r.folga)] >= 0.5)
    assert pl.quadro(x, y, v, pose, 0.2) is r                                   # quadro repetido
    r = pl.quadro(x, y, ~v, pose, 0.3)                                          # 1 quadro com as cores trocadas: o rotulo confirmado manda
    assert len(r.pts) > 5 and np.max(np.abs(r.pts[:, 1])) < 0.1
    mesmo = C.Planejador()
    for k in range(3):                                                          # as duas fileiras a esquerda: contradicao, sem caminho
        rr = mesmo.quadro(x, np.concatenate([0.9 + 0 * xs, 0.35 + 0 * xs]), v, pose, 0.1 * k)
    assert len(rr.pts) < 2
    pl.reinicia()
    assert len(pl.quadro(x[:0], y[:0], v[:0], pose, 1.0).pts) < 2


def teste_condutor():
    pose = (0.0, 0.0, 0.0)
    c = C.Condutor()
    l = c.ciclo(_res(reta()), pose, 0.5, 0.05)
    assert l.estado == 1 and abs(l.e) < 1e-6 and 1.4 < l.v_max < 1.7
    assert C.Condutor().ciclo(_res(reta()), pose, 0.5, 1.0).v_max == 0          # quadro velho, nada guardado
    for ruim, t in ((None, 0.1), (_res(reta()), 1.0), (_res(reta(), t=0.1, n=2, salto=7), 0.15)):
        c = C.Condutor()
        c.ciclo(_res(reta()), pose, 1.0, 0.05)
        l = c.ciclo(ruim, pose, 1.0, t)
        assert l.v_max == 0 and l.estado == 0 and l.e is not None              # freia; o guardado so esterca
    cone = np.array([(0.4, 0.05)])
    assert C.Condutor().ciclo(_res(reta(x0=0.8), cones=cone), pose, 0.3, 0.05).estado == 0   # cone sobre o arco de ligacao
    l = C.Condutor().ciclo(_res(reta(x0=0.8)), pose, 0.3, 0.05)
    assert l.estado == 1 and l.v_max <= 0.6
    assert C.Condutor().ciclo(_res(reta(x0=3.5, x1=5.0)), pose, 0.3, 0.05).estado == 0
    c = C.Condutor()
    c.ciclo(_res(reta()), pose, 1.0, 0.05)
    l = c.ciclo(_res(reta(x1=0.3), t=0.1, n=2), pose, 1.0, 0.15)
    assert l.estado == 2 and l.v_max <= 1.0
    c = C.Condutor()
    ls = [c.ciclo(None, pose, 0.0, 0.05 * k) for k in range(30)]
    assert sum(l.destrava for l in ls) == 1 and ls[-1].e is None
    assert np.allclose(C.pose_prevista(pose, 1.0, 0.0, 0.33, 0.36), (0.0, 0.33, 0.0))
    th, xf, yf = C.pose_prevista((0.0, 0.36, 0.0), 1.0, 1.0, 0.5, 0.36)         # traseiro na origem
    assert np.allclose((th, xf, yf), (0.5, 0.5 * np.cos(0.25) + 0.36 * np.cos(0.5), 0.5 * np.sin(0.25) + 0.36 * np.sin(0.5)))


def _guardado(v=1.0):
    c = C.Condutor()
    assert c.ciclo(_res(reta()), (0.0, 0.0, 0.0), v, 0.05).estado == 1
    return c


def teste_seguranca_condutor():
    pose, vazio = (0.0, 0.0, 0.0), np.zeros((0, 2))
    curto = lambda cones=vazio, x1=0.3: _res(reta(x1=x1), t=0.1, n=2, cones=cones)
    # o caminho anterior que passa em um cone nao e reaproveitado
    l = _guardado().ciclo(curto(np.array([(1.5, 0.05)])), pose, 1.0, 0.15)
    assert l.estado == 1 and l.v_max <= C.v_comprimento(0.3) + 1e-9
    l = _guardado().ciclo(_res(vazio, t=0.1, n=2, cones=np.array([(0.05, 0.0)])), pose, 1.0, 0.15)
    assert l.estado == 0 and l.v_max == 0 and l.e is None                      # nem para o esterco
    l = _guardado().ciclo(_res(vazio, t=0.1, n=2, cones=np.array([(1.5, 0.05)])), pose, 1.0, 0.15)
    assert l.estado == 0 and l.v_max == 0 and l.e is not None                  # esterco pelo trecho antes do cone
    # estado 2 nunca acelera; parado, nao arranca
    l = _guardado().ciclo(curto(x1=0.2), pose, 0.4, 0.15)
    assert l.estado == 2 and l.v_max <= 0.4
    l = _guardado().ciclo(_res(vazio, t=0.1, n=2), pose, 0.0, 0.15)
    assert l.estado == 0 and l.v_max == 0
    # o guardado libera velocidade por no maximo VELHO_MAX andados
    for andou, estado in ((0.9, 2), (1.1, 1)):
        l = _guardado().ciclo(curto(x1=andou + 0.2), (0.0, andou, 0.0), 0.5, 0.15)
        assert l.estado == estado, (andou, l.estado)
    # vao maior que VAO_MAX: sem caminho, mesmo com um guardado bom
    l = _guardado().ciclo(_res(reta(x0=3.5, x1=5.0), t=0.1, n=2), pose, 1.0, 0.15)
    assert l.estado == 0 and l.v_max == 0
    # arco inventado: o limite de V_CURVA vale em todos os ciclos, e ele nao vira caminho guardado
    c = C.Condutor()
    for k, n in enumerate((1, 1, 1, 2, 2)):
        l = c.ciclo(_res(reta(x0=0.8), t=0.05 * k, n=n), pose, 0.3, 0.05 * k + 0.01)
        assert l.estado == 1 and l.v_max <= 0.6, (k, l.v_max)
    l = c.ciclo(_res(vazio, t=0.3, n=3), pose, 0.3, 0.31)
    assert l.estado == 0 and l.v_max == 0
    # o guardado real cobre o vao (sem o limite do arco); cone no trecho de ligacao recusa
    c = _guardado()
    for k in range(3):
        l = c.ciclo(_res(reta(x0=0.8), t=0.1, n=2), pose, 1.0, 0.15 + 0.05 * k)
        assert l.estado == 1 and l.v_max > 1.0
    l = _guardado().ciclo(_res(reta(x0=0.8), t=0.1, n=2, cones=np.array([(0.4, 0.05)])), pose, 1.0, 0.15)
    assert l.estado == 0 and l.v_max == 0
    # caminho todo atras do carro: sem caminho
    assert C.Condutor().ciclo(_res(reta(x0=-2.0, x1=-0.5)), pose, 0.0, 0.05).estado == 0
    # buraco no odometro descarta o guardado
    c = _guardado()
    assert c.ciclo(None, pose, 1.0, 0.1, salto=1).e is None


def teste_seguranca_planejador():
    def ve(cones, verde, x0):                      # cones do mundo vistos do carro em (x0, 0)
        xc = cones[:, 0] - x0
        m = (xc > 0.7) & (xc < 3.5)
        return xc[m], cones[m, 1], verde[m], (0.0, x0, 0.0)

    xs = np.arange(0.8, 7.0, 0.7)
    cones = np.array([(x, 0.75) for x in xs] + [(x, -0.75) for x in xs if x < 3.0])
    verde = cones[:, 1] > 0
    pl = C.Planejador()
    for k in range(3):
        r = pl.quadro(*ve(cones, verde, 0.0), 0.1 * k)
    assert abs(r.largura - 1.5) < 0.05
    # a ancora fica presa ao chao: com uma fileira so, a distancia vai a R3 conforme se anda
    for k, x0 in enumerate(np.arange(0.2, 4.01, 0.2)):
        antes = None if pl.ancora is None else pl.ancora[1].copy()
        r = pl.quadro(*ve(cones, verde, x0), 1.0 + 0.1 * k)
    assert np.allclose(pl.ancora[1], antes) and pl.ancora[1][0, 0] < 3.0
    assert len(r.pts) > 5 and np.all(r.origem[-5:] == 1)
    assert abs(r.pts[-1, 1] - (0.75 - 0.525)) < 0.05
    # um cone no meio do caminho (visto uma vez so) encurta o caminho; destravar tira so os vistos uma vez
    x, y, v, pose = ve(cones, verde, 4.0)
    r = pl.quadro(np.append(x, 2.0), np.append(y, r.pts[-1, 1]), np.append(v, False), pose, 9.0)
    assert len(r.pts) == 0 or r.pts[:, 0].max() < 6.0 - 0.13
    assert not r.pts.flags.writeable and not r.cones.flags.writeable
    n = len(pl.mapa)
    pl.destrava()
    assert len(pl.mapa) == n - 1
    # buraco no odometro descarta mapa, ancora e caminho
    r = pl.quadro(x[:0], y[:0], v[:0], pose, 9.1, salto=1)
    assert len(r.pts) == 0 and len(r.cones) == 0 and pl.ancora is None and r.salto == 1


def teste_seguranca_meio():
    esq = np.array([(x, 0.6) for x in np.arange(-0.5, 3.1, 0.7)])
    abre = np.array([(x, -0.6 - 0.45 * (x + 0.5)) for x in np.arange(-0.5, 3.1, 0.7)])   # larguras incoerentes: sem ancora
    assert C.meio(esq, abre, None)[3] is None
    # o par volta: a distancia anda no maximo TAXA_D por metro e nao passa de w - D_CORTE
    longa = np.array([(x, 1.0) for x in np.arange(-0.5, 5.1, 0.5)])
    tarde = np.array([(x, -1.0) for x in np.arange(1.5, 5.1, 0.5)])
    pts, origem, d, anc = C.meio(longa, tarde, None)
    i = int(np.argmax(origem == 0))
    assert i > 0 and np.all(np.diff(d[i - 1:-3]) <= 0.031) and 0.8 < d[-3] <= 1.0 and d.max() <= 2.0 - 0.2
    # um cone so: o caminho refeito sobre o anterior nao muda de raio
    ant = circulo(1.5)
    cone = np.array([(0.975 * np.sin(0.6), 1.5 - 0.975 * np.cos(0.6))])
    for _ in range(4):
        ant = C.meio(cone, None, None, ant=ant)[0]
        assert abs(C.curvatura(ant, 0.6) - 1 / 1.5) < 0.03
        assert abs(np.min(np.hypot(*(ant - cone[0]).T)) - 0.525) < 0.02


def teste_revisao():
    # achados da revisao de 30/11
    fila = np.array([(1.15, -0.4), (1.85, -0.4), (2.55, -0.39), (3.2, -0.19), (3.6, 0.35)])     # reta e depois curva a esquerda: e a fileira da DIREITA
    assert C.lado(fila) == -1
    th = np.arange(0.0, 2.4, 1.0)                                                                 # so a fileira de dentro, um cone por metro
    dentro = np.column_stack([np.sin(th), 1.5 - np.cos(th)])
    pts = C.meio(dentro, None, (1.0, 0.0))[0]
    d = np.hypot(*(pts[:, None, :] - dentro[None, :, :]).transpose(2, 0, 1))
    assert d.min() > 0.25, d.min()
    l = C.Condutor().ciclo(_res(reta(1.8)), (0.0, 0.0, 0.0), 0.5, 0.05)
    assert l.estado == 0 and l.v_max == 0                                                         # caminho 1,8 m ao lado
    assert C.Condutor().ciclo(_res(reta(0.8)), (0.0, 0.0, 0.0), 0.5, 0.05).v_max <= 0.6
    assert C.Condutor().ciclo(_res(reta(), t=100.0), (0.0, 0.0, 0.0), 0.5, 1.0).v_max == 0        # tempo do quadro no futuro
    c = circulo(0.9)
    q, n = C.corta(c, np.zeros((0, 2)), [], 2, dict(C.P, L_MIN_RAIO=0.6))
    assert len(q) == 7 and len(C.corta(c, np.zeros((0, 2)), [], 2, dict(C.P, L_MIN_RAIO=0.0))[0]) == 0
    pl, xs = C.Planejador(), np.arange(0.8, 3.1, 0.7)                 # um cone vermelho sozinho do lado da fileira verde nao para o carro
    for k in range(3):
        r = pl.quadro(np.append(xs, 0.9), np.append(0.6 + 0 * xs, 0.9), np.append(xs > 0, False), (0.0, 0.0, 0.0), 0.1 * k)
    assert len(r.pts) > 5


if __name__ == '__main__':
    nomes = sys.argv[1:]
    for n, f in list(globals().items()):
        if n.startswith('teste_') and (not nomes or n[6:] in nomes):
            f()
            print('ok', n)
