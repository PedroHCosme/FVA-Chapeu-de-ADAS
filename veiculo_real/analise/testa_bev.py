# -*- coding: utf-8 -*-
"""Valida a vista de cima (bird's eye) do main.py contra uma camera sintetica de geometria CONHECIDA.  Rodar de veiculo_real/analise:  python testa_bev.py
1. a homografia do main.py reproduz o chao exato da camera sintetica (erro em cm, 0,5 a 4 m)
2. chao com fita de 4 cm em y = +0,30 m e linhas transversais em x = 1, 2, 3 m: onde elas caem na vista de cima, a cada distancia (erro em cm)
3. o mesmo com o horizonte assumido errado (+-5, +-10 linhas): o erro que a vista de cima herda da calibracao
4. objeto em pe (porta de 2 m, 6 cm de largura, amarela): onde fica o pe, para onde o borrao aponta, e a fita no chao como contraste
5. leitura do corredor de cones (e, psi) contra o horizonte assumido: o que a calibracao faz com a medida; e se o HORIZONTE_AUTO conserta
6. o painel do video (painel_bev): tamanho e posicao dos cones desenhados
Tudo em numpy; imprime os numeros que a figura plota_bev.py usa."""
import numpy as np

import testa_cones as TC
import testa_stanley as T

T_LH = T.LH
FAIXAS = [(0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0)]


def modulo(desvio=0):
    m = TC.carrega()
    m.HORIZONTE_AUTO = False
    m.LINHA_HORIZONTE = T_LH + desvio   # horizonte ASSUMIDO pelo main.py; a camera sintetica continua em T_LH
    m.CONE_LINHAS = (int(min(m.LINHA_HORIZONTE, 300)), m.CONE_LINHAS[1])
    m.H_CHAO = m.homografia_pinhole()
    m._estado.clear()
    return m


def chao(u, v):
    # (x, y, e_chao) do chao visto em (u, v) (pode ser fracionario), no frame do eixo dianteiro, pela camera sintetica exata
    d = T.Z_C[:, None, None] + ((u - T.W / 2) / T.F) * T.X_C[:, None, None] + ((v - T.H / 2) / T.F) * T.Y_C[:, None, None]
    s = T.ALT / -np.minimum(d[2], -1e-9)
    return T.XC + s * d[0], s * d[1], d[2] < 0


def textura(x, y):
    t = np.full(x.shape, 128.0)
    t[np.abs(y - 0.30) < 0.02] = 250.0   # fita de 4 cm
    for xi in (1.0, 2.0, 3.0):
        t[(np.abs(x - xi) < 0.02) & (np.abs(y) < 0.9)] = 15.0   # linhas escuras de 4 cm atravessadas
    return t


def imagem_do_chao(sub=4):
    # supersampling sub x sub por pixel: uma linha de 4 cm a 4 m e menor que um pixel, e sem isto o erro seria de serrilhado, nao da vista de cima
    uu, vv = np.meshgrid(np.arange(T.W, dtype=float), np.arange(T.H, dtype=float))
    acc = np.zeros(uu.shape)
    for a in range(sub):
        for b in range(sub):
            x, y, ch = chao(uu + (a + 0.5) / sub - 0.5, vv + (b + 0.5) / sub - 0.5)
            acc += np.where(ch, textura(x, y), 200.0)
    return np.repeat((acc / sub ** 2).astype(np.uint8)[..., None], 3, axis=2)


def vista(m, img):
    # a vista de cima do main.py (a mesma grade de painel_bev) em cinza; NaN onde a celula nao cai na imagem. Linha i -> x = (i + 0.5) * RES, coluna j -> y = LARGURA - (j + 0.5) * RES
    v, u, valido = m._grade_bev(img.shape[:2])
    n_x, n_y = int(round(m.BEV_ALCANCE / m.BEV_RES)), int(round(2 * m.BEV_LARGURA / m.BEV_RES))
    b = np.where(valido, img[v, u][:, 0].astype(float), np.nan).reshape(n_x, n_y)
    xs = (np.arange(n_x) + 0.5) * m.BEV_RES
    ys = m.BEV_LARGURA - (np.arange(n_y) + 0.5) * m.BEV_RES
    return b, xs, ys


def medidas(b, xs, ys):
    # erro (cm) da fita (y real 0,30) e das linhas transversais (x real 1, 2, 3) na vista de cima
    saida = {}
    for lo, hi in FAIXAS:
        erros = []
        for i in np.flatnonzero((xs >= lo) & (xs < hi)):
            linha = b[i]
            forte = np.flatnonzero(linha > 190)   # fita
            if len(forte) >= 2:
                erros.append(ys[forte].mean() - 0.30)
        saida[('fita', lo, hi)] = 100 * np.mean(np.abs(erros)) if erros else np.nan
        saida[('fita_vies', lo, hi)] = 100 * np.mean(erros) if erros else np.nan
    for xi in (1.0, 2.0, 3.0):
        faixa = (xs > xi - 0.35) & (xs < xi + 0.35)
        perfil = np.nanmean(b[faixa][:, np.abs(ys) < 0.5], axis=1)
        peso = np.clip(128.0 - perfil, 0, None)
        saida[('linha', xi)] = 100 * ((peso * xs[faixa]).sum() / peso.sum() - xi) if peso.sum() > 0 else np.nan
    return saida


def teste_homografia_exata():
    m = modulo()
    uu, vv = np.meshgrid(np.arange(T.W), np.arange(T.H))
    x, y, ch = chao(uu.astype(float), vv.astype(float))
    xm, ym = m.no_chao(uu.ravel(), vv.ravel())
    sel = ch & (x > 0.5) & (x < 4.0) & (np.abs(y) < 1.6)
    erro = np.hypot(xm.reshape(x.shape) - x, ym.reshape(y.shape) - y)[sel]
    print(f'1. homografia do main.py x camera sintetica exata ({sel.sum()} pixels, 0,5 < x < 4 m): erro maximo {100 * erro.max():.4f} cm')
    assert erro.max() < 0.005, 'a homografia nao reproduz o pinhole'


def teste_vista_sintetica():
    img = imagem_do_chao()
    tabela = {}
    for desvio in (-10, -5, 0, 5, 10):
        m = modulo(desvio)
        tabela[desvio] = medidas(*vista(m, img))
    t0 = tabela[0]
    print('2. fita (y real +0,30 m) e linhas transversais (x real 1, 2, 3 m) na vista de cima, horizonte CERTO:')
    print('   faixa de x       | erro lateral da fita (cm, medio |.|) | viés')
    for lo, hi in FAIXAS:
        print(f'   {lo:3.1f}-{hi:3.1f} m        | {t0[("fita", lo, hi)]:5.2f}                              | {t0[("fita_vies", lo, hi)]:+5.2f}')
    print('   linhas transversais: erro em x (cm): ' + ', '.join(f'x={xi:.0f} m: {t0[("linha", xi)]:+5.2f}' for xi in (1.0, 2.0, 3.0)))
    print('3. o mesmo com o horizonte ASSUMIDO errado (linhas de erro; a camera real fica em ' + str(T_LH) + '):')
    print('   desvio | erro de x das linhas em 1 / 2 / 3 m (cm)      | erro lateral da fita em 1-1,5 / 2-3 / 3-4 m (cm, com sinal)')
    for desvio, t in tabela.items():
        print(f'   {desvio:+4d}   | {t[("linha", 1.0)]:+7.1f} {t[("linha", 2.0)]:+7.1f} {t[("linha", 3.0)]:+7.1f}               | '
              f'{t[("fita_vies", 1.0, 1.5)]:+6.1f} {t[("fita_vies", 2.0, 3.0)]:+6.1f} {t[("fita_vies", 3.0, 4.0)]:+6.1f}')
    assert all(abs(t0[('linha', xi)]) < 3.0 for xi in (1.0, 2.0, 3.0)), 'linhas transversais fora do lugar com o horizonte certo'
    assert all(t0[('fita', lo, hi)] < 2.0 for lo, hi in FAIXAS), 'fita fora do lugar com o horizonte certo'
    return tabela


def projeta3d(x, y, z):
    # pixel (u, v) de um ponto (x, y, z) com z = altura acima do chao, pela camera sintetica
    p = np.stack([x - T.XC, y, z - T.ALT])
    prof = p.T @ T.Z_C
    return T.W / 2 + T.F * (p.T @ T.X_C) / prof, T.H / 2 + T.F * (p.T @ T.Y_C) / prof


def eixo_principal(x, y):
    c = np.cov(np.vstack([x - x.mean(), y - y.mean()]))
    w, v = np.linalg.eigh(c)
    d = v[:, np.argmax(w)]
    return np.arctan2(d[1], d[0])


def teste_objeto_em_pe():
    m = modulo()
    base = np.repeat(imagem_do_chao()[..., :1] * 0 + 128, 3, axis=2)
    resultado = {}
    for nome, pontos in (
        ('porta (vertical, pe em x=2,0 y=-0,40)', [(2.0, -0.40 + dy, h) for dy in np.arange(-0.03, 0.031, 0.01) for h in np.arange(0.0, 2.0, 0.005)]),
        ('porta (vertical, pe em x=1,0 y=+0,25)', [(1.0, 0.25 + dy, h) for dy in np.arange(-0.03, 0.031, 0.01) for h in np.arange(0.0, 2.0, 0.005)]),
        # fita real: 2 cm de largura (a +-1 cm do eixo dela, em passos de 2 mm)
        ('fita no chao (2 cm), inclinada 20 graus (x=1,5 y=-0,2)', [(1.5 + s * np.cos(np.deg2rad(20)) - w * np.sin(np.deg2rad(20)), -0.2 + s * np.sin(np.deg2rad(20)) + w * np.cos(np.deg2rad(20)), 0.0)
                                                                    for s in np.arange(-0.6, 0.6, 0.002) for w in np.arange(-0.01, 0.0101, 0.002)]),
        ('fita no chao (2 cm), sob a camera e para frente (y=0)', [(s, w, 0.0) for s in np.arange(0.6, 3.5, 0.002) for w in np.arange(-0.01, 0.0101, 0.002)]),
        ('fita no chao (2 cm), paralela 0,35 m a esquerda (y=+0,35)', [(s, 0.35 + w, 0.0) for s in np.arange(0.6, 3.5, 0.002) for w in np.arange(-0.01, 0.0101, 0.002)]),
    ):
        img = base.copy()
        px = np.array(pontos)
        u, v = projeta3d(px[:, 0], px[:, 1], px[:, 2])
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu, vv = np.round(u + du).astype(int), np.round(v + dv).astype(int)
                ok = (uu >= 0) & (uu < T.W) & (vv >= 0) & (vv < T.H)
                img[vv[ok], uu[ok]] = (30, 230, 250)   # amarelo (BGR)
        b, xs, ys = vista(m, img)
        marca = np.nan_to_num(b[..., 0] if b.ndim == 3 else b, nan=0) > 200
        # a vista de cima e cinza: usa o canal G da imagem original para a mascara amarela
        v_, u_, val = m._grade_bev(img.shape[:2])
        n_x, n_y = int(round(m.BEV_ALCANCE / m.BEV_RES)), int(round(2 * m.BEV_LARGURA / m.BEV_RES))
        amarelo = (val & (img[v_, u_][:, 2] > 200) & (img[v_, u_][:, 0] < 100)).reshape(n_x, n_y)
        ii, jj = np.nonzero(amarelo)
        if len(ii) < 10:
            resultado[nome] = None
            continue
        x, y = xs[ii], ys[jj]
        ang = np.degrees(eixo_principal(x, y))
        cx, cy = x.mean(), y.mean()
        radial = np.degrees(np.arctan2(cy - 0.0, cx - T.XC))   # direcao do nadir da camera (x = XC, y = 0) ate o centro da mancha
        dif = abs((ang - radial + 90) % 180 - 90)
        resultado[nome] = dict(x_min=x.min(), x_max=x.max(), comprimento=x.max() - x.min(), ang_eixo=ang, ang_radial=radial, dif=dif, largura=100 * np.ptp(y), n=len(ii))
    print('4. objetos em pe e fita no chao na vista de cima (mascara amarela):')
    for nome, r in resultado.items():
        if r is None:
            print(f'   {nome}: nada na vista de cima')
        else:
            print(f'   {nome}: x de {r["x_min"]:.2f} a {r["x_max"]:.2f} m; eixo a {r["ang_eixo"]:+.0f} graus, direcao do nadir da camera {r["ang_radial"]:+.0f}, '
                  f'diferenca {r["dif"]:.0f} graus; largura lateral {r["largura"]:.0f} cm')
    return resultado


def teste_leitura_vs_horizonte():
    cones = TC.corredor_reto()
    casos = [(0.0, 0.0), (0.10, 0.0), (-0.12, 0.0), (0.0, 0.2), (0.06, -0.15), (-0.08, 0.25)]
    saida = {}
    for desvio in (-15, -10, -5, 0, 5, 10, 15):
        m = modulo(desvio)
        erros = []
        for y, th in casos:
            m._estado.clear()
            medida = m.mede_cones(TC.renderiza(cones, 0.0, y, th), None)
            if medida is None:
                erros.append((np.nan, np.nan, np.nan))
                continue
            e_real, psi_real = -y / np.cos(th), -th
            erros.append((100 * (medida[0] - e_real), np.degrees(medida[1] - psi_real), 100 * m._estado.get('largura', np.nan) if 'largura' in m._estado else np.nan))
        saida[desvio] = np.array(erros)
    print('5. leitura do corredor (6 poses) contra o horizonte ASSUMIDO (camera sintetica em ' + str(T_LH) + '); HORIZONTE_AUTO desligado:')
    print('   desvio | achou | |erro e| medio (cm) | |erro psi| medio (graus) | largura lida (cm; real 120)')
    for d, a in saida.items():
        ok = ~np.isnan(a[:, 0])
        print(f'   {d:+4d}   | {ok.sum()}/6   | {np.nanmean(np.abs(a[:, 0])) if ok.any() else np.nan:6.2f}            | {np.nanmean(np.abs(a[:, 1])) if ok.any() else np.nan:6.2f}                  | '
              f'{np.nanmean(a[:, 2]) if ok.any() else np.nan:6.1f}')
    # o horizonte automatico: parte de 20 linhas errado e anda numa reta (pose parada, ruido de imagem diferente a cada quadro)
    auto = {}
    for inicio in (-30, -20, 20, 30):
        m = modulo(inicio)
        m.HORIZONTE_AUTO = True
        m._estado.clear()
        rng = np.random.default_rng(1)
        hist = []
        for k in range(120):
            y, th = casos[k % len(casos)]
            m.processa_quadro(TC.renderiza(cones, 0.0, y, th, rng=rng), 0.03 * k)
            hist.append(m.LINHA_HORIZONTE)
        auto[inicio] = hist
    print('   HORIZONTE_AUTO ligado, comecando errado: ' + '; '.join(f'{T_LH + i} -> {h[-1]:.0f} (apos 20 quadros {h[19]:.0f}, apos 120 {h[-1]:.0f})' for i, h in auto.items()))
    return saida, auto


def teste_painel():
    m = modulo()
    m.GUIA, m.MAPA_CONES = 'cones', False
    cones = TC.corredor_reto()
    img = TC.renderiza(cones, 0.0, 0.0, 0.0)
    m._estado.clear()
    m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
    medida = m.processa_quadro(img, 0.0)
    assert medida is not None
    import types
    car = types.SimpleNamespace(t=0.0)
    painel = m.painel_bev(img, car, 480)
    n_y = int(round(2 * m.BEV_LARGURA / m.BEV_RES))
    f = 480 // int(round(m.BEV_ALCANCE / m.BEV_RES))
    assert painel.shape == (480, n_y * f, 3), painel.shape
    verde = ((painel == (0, 255, 0)).all(-1))
    vermelho = ((painel == (0, 0, 255)).all(-1))
    magenta = ((painel == (255, 0, 255)).all(-1))
    # cone verde real em (x = 1,5, y = +0,6): deve cair perto da coluna esperada e da linha esperada
    esperada_col = (m.BEV_LARGURA - 0.6) / m.BEV_RES * f
    esperada_lin = 480 - 1.5 / m.BEV_RES * f
    ii, jj = np.nonzero(verde)
    perto = np.hypot(ii - esperada_lin, jj - esperada_col) < 12
    print(f'6. painel do video: {painel.shape}, pixels verdes {verde.sum()}, vermelhos {vermelho.sum()}, magenta {magenta.sum()}; cone verde esperado em (linha {esperada_lin:.0f}, coluna {esperada_col:.0f}): '
          f'{"achado" if perto.any() else "NAO achado"}')
    assert verde.sum() > 50 and vermelho.sum() > 50 and magenta.sum() > 50 and perto.any()


if __name__ == '__main__':
    teste_homografia_exata()
    teste_vista_sintetica()
    teste_objeto_em_pe()
    teste_leitura_vs_horizonte()
    teste_painel()
    print('OK')
