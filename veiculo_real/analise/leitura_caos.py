# -*- coding: utf-8 -*-
"""O ajuste do corredor (main.py, _corredor_dos_cones) alimentado por um MAPA CAOTICO: os cones verdadeiros da cena (como leitura_local.mapa_ideal) degradados
pelos defeitos que o mapa real tem. Cada defeito liga e desliga sozinho, para ver QUAL quebra o ajuste:
  ruido    posicao do cone com erro que cresce com a distancia (1 px no pe vale x^2) e 10% de erros 4x maiores (cauda pesada medida nas corridas reais)
  deriva   cones guardados (x < 1.4 m, ja fora da vista) carregam o erro de pose: rotacao comum (graus) em torno do carro + deslocamento comum (m)
  faltas   cada cone some com probabilidade p, mais um buraco de 1.5 m de comprimento sem NENHUM cone
  fantasma cones falsos soltos (no corredor e fora dele), duplicatas de cone verdadeiro a 10-20 cm, cor trocada
Niveis (0 = ideal ... 3 = severo) escalam todos juntos. Metrica: leitura crua (e, psi) contra a verdade, RMS, p90, fracao com |e| > 15 cm ou nao lida.
Rodar de veiculo_real/analise:  python leitura_caos.py"""
import numpy as np

import leitura_estatica as L
import sim_curva_mapa as S

# (ruido_base_m, ruido_x2_m_por_m2, frac_cauda, deriva_graus, deriva_m, p_falta, buraco, n_fantasmas, n_duplicatas, p_cor)
NIVEIS = {
    0: dict(ruido=0.0, deriva=0.0, falta=0.0, buraco=False, fantasma=0, duplicata=0, cor=0.0),
    1: dict(ruido=1.0, deriva=1.0, falta=0.10, buraco=False, fantasma=1, duplicata=1, cor=0.02),
    2: dict(ruido=2.0, deriva=2.0, falta=0.25, buraco=True, fantasma=3, duplicata=2, cor=0.05),
    3: dict(ruido=3.0, deriva=4.0, falta=0.40, buraco=True, fantasma=6, duplicata=4, cor=0.10),
}
DEFEITOS = ('ruido', 'deriva', 'falta', 'fantasma')   # o 'fantasma' liga fantasmas, duplicatas e cor trocada juntos


def degrada(x, y, verde, nivel, rng, ligados):
    """x, y, verde: cones verdadeiros no eixo dianteiro (x > -0.6). Devolve os arrays degradados."""
    n = NIVEIS[nivel]
    x, y, verde = x.copy(), y.copy(), verde.copy()
    if 'deriva' in ligados and n['deriva'] > 0:   # erro de pose comum aos cones guardados: rotacao em torno de um ponto a ~1.4 m e deslocamento
        guardado = x < 1.4
        th = np.radians(rng.normal(0, 0.8 * n['deriva']))
        c, s = np.cos(th), np.sin(th)
        dx, dy = x[guardado] - 1.4, y[guardado]
        x[guardado] = 1.4 + c * dx - s * dy + rng.normal(0, 0.012 * n['deriva'])
        y[guardado] = s * dx + c * dy + rng.normal(0, 0.012 * n['deriva'])
    if 'ruido' in ligados and n['ruido'] > 0:
        sig = n['ruido'] * (0.01 + 0.0035 * x ** 2)
        sig = np.where(rng.random(len(x)) < 0.10, 4 * sig, sig)
        x, y = x + rng.normal(0, sig), y + rng.normal(0, sig)
    if 'falta' in ligados and n['falta'] > 0:
        fica = rng.random(len(x)) >= n['falta']
        if n['buraco']:
            a = rng.uniform(0.0, 3.5)
            fica &= ~((x > a) & (x < a + 1.5))
        x, y, verde = x[fica], y[fica], verde[fica]
    if 'fantasma' in ligados and n['fantasma'] > 0:
        k = n['fantasma']
        fx, fy, fv = rng.uniform(0.5, 5.0, k), rng.uniform(-1.8, 1.8, k), rng.random(k) < 0.5
        d = min(n['duplicata'], len(x))
        i = rng.choice(len(x), d, replace=False) if d else np.zeros(0, int)
        ang = rng.uniform(0, 2 * np.pi, d)
        r = rng.uniform(0.10, 0.20, d)
        x = np.concatenate([x, fx, x[i] + r * np.cos(ang)])
        y = np.concatenate([y, fy, y[i] + r * np.sin(ang)])
        verde = np.concatenate([verde, fv, verde[i]])
        troca = rng.random(len(x)) < n['cor']
        verde = np.where(troca, ~verde, verde)
    return x, y, verde


def mapa_caotico(nivel, ligados=DEFEITOS, semente=1, x_min=-0.6, x_corte=0.2):
    """x_corte: o limite inferior de x dos cones que entram no ajuste (main.py: `vistos = xm > 0.2`)"""
    rng = np.random.default_rng(semente)
    out = []
    for mundo in L.MUNDOS:
        for mu, s, xf, yf, th in L.amostras(mundo):
            c = np.array([[X, Y] for _, X, Y in mu.cones])
            verde = np.array([cor == 'verde' for cor, _, _ in mu.cones])
            dx, dy = np.cos(th) * (c[:, 0] - xf) + np.sin(th) * (c[:, 1] - yf), -np.sin(th) * (c[:, 0] - xf) + np.cos(th) * (c[:, 1] - yf)
            k = (dx > x_min) & (dx < 5.0)
            ev, pv, sv = mu.verdade(xf, yf, th)
            x, y, v = degrada(dx[k], dy[k], verde[k], nivel, rng, ligados)
            trans = min(abs(s - 4.0), abs(s - (4.0 + np.pi / 2 * L.MUNDOS[mundo]['R']))) < 2.0
            ao_alcance = (x > x_corte) & (x < 5.0)
            out.append(dict(mundo=mundo, s=s, trans=trans, x=x[ao_alcance], y=y[ao_alcance], verde=v[ao_alcance], ev=ev, pv=pv))
    return out


def le_tudo(amostras, patch=None, **consts):
    m = S.carrega_main({'mapa': False, 'fuzzy': False})
    for k, v in consts.items():
        setattr(m, k, v)
    if patch is not None:
        patch(m)
    e, p = [], []
    for a in amostras:
        m._estado.clear()
        m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
        z = m._corredor_dos_cones(a['x'], a['y'], a['verde'], None, [])
        e.append(np.nan if z is None else z[0] - a['ev'])
        p.append(np.nan if z is None else (z[1] - a['pv'] + np.pi) % (2 * np.pi) - np.pi)
    return np.array(e), np.array(p)


def resume(e, p):
    ok = np.isfinite(e)
    ae = np.abs(e[ok]) * 100
    return dict(lidos=100 * ok.mean(), rms=np.sqrt(np.mean(ae ** 2)), p90=np.percentile(ae, 90), psi=np.degrees(np.sqrt(np.mean(p[ok] ** 2))),
                ruim=100 * np.mean(~ok | (np.abs(np.nan_to_num(e, nan=9.9)) > 0.15)))


def linha(nome, r):
    print(f"{nome:44s} lidos {r['lidos']:3.0f}% | e RMS {r['rms']:5.1f} cm  p90 {r['p90']:5.1f} cm  psi RMS {r['psi']:5.1f} gr | ruins (nao lido ou |e|>15 cm) {r['ruim']:4.1f}%", flush=True)


if __name__ == '__main__':
    SEM = (1, 2, 3)
    print('== niveis, todos os defeitos juntos (3 sementes) ==')
    for nivel in NIVEIS:
        e, p = zip(*[le_tudo(mapa_caotico(nivel, semente=s)) for s in SEM])
        linha(f'nivel {nivel}', resume(np.concatenate(e), np.concatenate(p)))
    print('== nivel 2, um defeito por vez (qual quebra?) ==')
    for d in DEFEITOS:
        e, p = zip(*[le_tudo(mapa_caotico(2, ligados=(d,), semente=s)) for s in SEM])
        linha(f'nivel 2 so {d}', resume(np.concatenate(e), np.concatenate(p)))
