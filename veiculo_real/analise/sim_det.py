# -*- coding: utf-8 -*-
"""Malha fechada do main.py SEM imagem (SPEC_SIM.md): pistas sorteadas, sensor com as taxas medidas, modelo do carro ajustado nos logs.
Rodar de veiculo_real/analise:
  python sim_det.py --teste
  python sim_det.py --ajusta 20261030_04*            ajusta o carro e roda o portao P1
  python sim_det.py --roda --config atual:1.0:0:0.33 --config novo:1.0:0.33:0.33 --perfil provavel --n 20 --nivel medido
  python sim_det.py --portao rotulos/croqui.json     portao P2
config = metodo:V_REF:ANTECIPA_DIRECAO:A_LAT_CURVA"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import csv
import fnmatch
import itertools
import json
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import gabarito as G
import sim_caminho as C
import sim_curva_mapa as S

AQUI = Path(__file__).resolve().parent
ARQ_MODELO = AQUI / 'rotulos' / 'modelo_carro.json'
ARQ_MANUSEIO = AQUI / 'rotulos' / 'trechos_manuseio.json'
L, NB = C.L, len(C.BX) - 1


# ---------------------------------------------------------------- sensor
SO = dict(so_perda=('ganha', 'rho_perda'), so_posicao=('desvio_real_x', 'desvio_real_y', 'rho_pos'), so_falsos=('falso', 'falsos_pool', 'n_fantasma'), so_cor=('troca',))


FRACAO_FALSA = 10 / 96   # decisao do dono em 1/12, depois de visto o resultado: das deteccoes sem par na referencia, 96 olhadas a mao, 10 podem nao ser cone (1 certa, 9 duvidosas)


def parametros_sensor(nivel, med, cond=None):
    zero = np.zeros(NB)
    if nivel.startswith('so_'):   # diagnostico: o perfeito com UM tipo de erro medido
        p, m = parametros_sensor('perfeito', med), parametros_sensor('medido', med)
        return dict(p, **{k: m[k] for k in SO[nivel]})
    p = dict(dt_video=med['injecao']['dt_video'], perde=np.zeros((NB, len(C.BA) - 1)), vies_real_x=zero, vies_real_y=zero)
    if nivel == 'perfeito':
        return dict(p, ganha=np.ones_like(p['perde']), troca=zero, desvio_real_x=zero, desvio_real_y=zero, rho_pos=0.0, rho_perda=0.0,
                    falso=zero, falsos_pool=[[]] * NB, n_fantasma=1.0)
    R = med['real']
    P2, raso = np.array(R['P2'], float), np.array(R['n2']) < 40
    P2[raso] = np.repeat(np.array(R['P'])[:, None], P2.shape[1], axis=1)[raso]
    p.update(ganha=np.nan_to_num(P2), troca=np.array(R['troca']), desvio_real_x=np.array(R['desvio_x']), desvio_real_y=np.array(R['desvio_y']),
             rho_pos=R['rho_pos'], rho_perda=R['rho_perda'], falsos_pool=med['injecao']['falsos_pool'], n_fantasma=R['n_fantasma'],
             falso=np.array(R['falsos']) * (1.0 if nivel == 'medido_original' else FRACAO_FALSA))
    if nivel == 'condicao':
        p['ganha'] = np.clip(p['ganha'] * np.array(cond['fator_P'])[:, None], 0, 1)
        p['falso'] = p['falso'] + np.array(cond['falsos_extra'])
        p['troca'] = np.clip(p['troca'] + np.array(cond['troca_extra']), 0, 1)
    return p


class Sensor:
    # o Injetor sem deteccao nenhuma na entrada = sensor; a cor trocada entra virando a cor do cone no quadro
    def __init__(self, par, cam, n_cones, rng, dt):
        self.inj, self.troca, self.rng = C.Injetor(par, cam, n_cones, rng, dt), np.asarray(par['troca'], float), rng

    def __call__(self, det, chao, mundo, pose):
        x, _ = G.no_carro(pose, mundo[:, 0], mundo[:, 1])
        b = np.clip(np.searchsorted(C.BX, x) - 1, 0, NB - 1)
        m = mundo.copy()
        m[:, 2] = np.where(self.rng.random(len(m)) < self.troca[b], 1 - m[:, 2], m[:, 2])
        return self.inj(det, chao, m, pose)


# ---------------------------------------------------------------- pistas
PERFIS = dict(provavel=dict(larg=(1.05, 2.0), curva=(0.62, 0.76), reta=(0.7, 2.1), retorno=False, falha=False),
              projeto=dict(larg=(1.0, 2.5), curva=(0.45, 1.0), reta=(0.7, 2.5), retorno=True, falha=True))
PERFIS['pior_08'] = PERFIS['projeto']


class PistaDet(C.Pista):
    def prepara(self, semente, nivel, cond=None, video=False):
        self.troca_p, self.cam = {}, C.disco()[1]
        self.med = json.loads(C.ARQ_MEDIDAS.read_text(encoding='utf-8'))
        self.pares = np.array(self.med['quadro']['pares'])
        self.injetor = Sensor(parametros_sensor(nivel, self.med, cond), self.cam, len(self.cones), np.random.default_rng([semente, 21]), float(self.pares[:, 0].mean()))
        self.pose_de, self.ultimo, self.ant, self.sem_giro = {}, None, None, False
        self.video, self.filme, self.t_video, self.n = video, [], -1.0, 0

    def renderiza(self, cones, xf, yf, th, rng):
        self.n += 1   # imagem preta DIFERENTE a cada quadro: o metodo novo trata imagem repetida como camera congelada
        img = np.zeros((self.cam.H, self.cam.W, 3), np.uint8)
        img[0, :4, 0] = np.array([self.n], np.uint32).view(np.uint8)
        self.pose_de[id(img)] = (th, xf, yf)
        return img

    def gancho_main(self, m, car):
        m.detecta_cones = lambda img: []   # o gancho da Pista poe o sensor por cima disto
        super().gancho_main(m, car)
        sensor, self.vistos = m.detecta_cones, None

        def detecta(img):
            pose = self.pose_de.get(id(img))   # o gancho de baixo consome a pose
            det = sensor(img)
            if pose is not None:
                self.vistos = (np.array(pose), det)
            return det
        m.detecta_cones = detecta

    def gancho_passo(self, t, m, car, estado):
        n = len(self.filme)
        super().gancho_passo(t, m, car, estado)
        if len(self.filme) > n:
            self.filme[-1]['vistos'] = self.vistos


def sorteia_trechos(rng, perfil):
    P = PERFIS[perfil]
    tr = [dict(reta=rng.uniform(4, 6), largura=1.2)]
    comp, alvo = tr[0]['reta'], rng.uniform(15, 25)
    retorno = P['retorno'] and rng.random() < 0.5
    while comp < alvo - 3:
        w, lado = rng.uniform(*P['larg']), rng.choice([-1, 1])
        if retorno and comp > 7:
            R = max(rng.uniform(1.9, 2.5) - w / 2, 1.35)
            tr.append(dict(curva=180.0 * lado, raio=R, largura=min(w, 2 * R - 0.4)))
            retorno = False
        else:
            tr.append(dict(curva=lado * rng.uniform(45, 135), raio=rng.uniform(1.5, 3.0), largura=w))
        r = rng.uniform(2, 8)
        comp += np.deg2rad(abs(tr[-1]['curva'])) * tr[-1]['raio'] + r
        tr.append(dict(reta=r, largura=rng.uniform(*P['larg'])))
    if perfil == 'pior_08':
        tr.append(dict(reta=8.0, largura=0.8))   # estreitar de 2,5 m leva ate 5,7 m: sobram pelo menos 2 m em 0,8
    tr.append(dict(reta=3.0, largura=tr[-1]['largura']))
    return tr


def cruza(X, Y, w, s):
    X, Y, w, s = X[::10], Y[::10], w[::10], s[::10]
    d = np.hypot(X[:, None] - X[None], Y[:, None] - Y[None])
    return bool(np.any((np.abs(s[:, None] - s[None]) > 6.0) & (d < (w[:, None] + w[None]) / 2 + 0.3)))


def monta_pista(trechos, rng, perfil, nome):
    # None se a pista encosta em si mesma
    P = PERFIS[perfil]
    X, Y, TH, K, s = C._centro_de_segmentos([C._reto(t['reta']) if 'reta' in t else C._arco(t['curva'], t['raio']) for t in trechos])
    fim = np.cumsum([t['reta'] if 'reta' in t else np.deg2rad(abs(t['curva'])) * t['raio'] for t in trechos])
    alvo = np.array([t['largura'] for t in trechos])[np.clip(np.searchsorted(fim, s, 'right'), 0, len(trechos) - 1)]
    w = alvo.copy()
    for i in range(1, len(w)):   # 0,3 m de largura por metro, no maximo
        passo = 0.3 * (s[i] - s[i - 1])
        w[i] = np.clip(alvo[i], w[i - 1] - passo, w[i - 1] + passo)
    if cruza(X, Y, w, s):
        return None
    lado = float(rng.choice([-1.0, 1.0]))
    buraco = (int(rng.integers(2)), rng.uniform(5, max(s[-1] - 5, 5.1))) if P['falha'] else None
    curvas = s[np.abs(K) > 0.1]
    cones = []
    for k, (cor, l) in enumerate((('verde', lado), ('vermelho', -lado))):
        fx, fy = X - l * w / 2 * np.sin(TH), Y + l * w / 2 * np.cos(TH)
        a = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(fx), np.diff(fy)))])
        p = rng.uniform(0.0, 0.4)
        while p < a[-1]:
            sc = float(np.interp(p, a, s))
            na_curva = len(curvas) > 0 and np.min(np.abs(curvas - sc)) <= 0.05
            some = (sc > 3 and rng.random() < 0.03) or (buraco is not None and buraco[0] == k and buraco[1] <= sc <= buraco[1] + 2.0)
            x, y = np.interp(p, a, fx) + rng.normal(0, 0.02), np.interp(p, a, fy) + rng.normal(0, 0.02)
            if not some and not any(c[0] == cor and np.hypot(c[1] - x, c[2] - y) < 0.25 for c in cones):
                cones.append((cor, float(x), float(y)))
            passo = rng.uniform(*P['curva' if na_curva else 'reta'])
            adiante = curvas[curvas > sc + 0.05]
            if not na_curva and len(adiante):
                passo = min(passo, max(float(np.interp(adiante[0], s, a)) - p, P['curva'][0]))
            if sc < 3.0:
                passo = rng.uniform(0.6, 1.0)
            p += passo
    antes = np.arange(-50, 0) * 0.02
    return PistaDet(nome, np.concatenate([antes, X]), np.concatenate([0 * antes, Y]), cones, float(s[-1] - 3.0),
                    (-L, rng.uniform(-0.08, 0.08), np.deg2rad(rng.uniform(-4, 4))), e_fora=1.2, largura=(s, w), s0=1.0)


def pista_de(a):
    rng = np.random.default_rng([31, a['semente']])
    for _ in range(200):
        p = monta_pista(a.get('trechos') or sorteia_trechos(rng, a['perfil']), rng, a['perfil'], f"{a['perfil']}_{a['semente']}")
        if p is not None:
            return p
    raise ValueError('nenhuma pista sem se cruzar')


# ---------------------------------------------------------------- uma corrida
def sorteia_carro(modelo, med, rng):
    v = {k: float(rng.uniform(*r)) for k, r in modelo['velocidade'].items()}
    d = {k: float(rng.uniform(*r)) for k, r in modelo['direcao'].items()}
    return dict(planta_v=C.Planta(v['K'], v['tau'], v['zona'], v['atraso'], S.DT), atraso_dir=d['atraso'], tau_dir=max(d['tau'], S.DT), ganho_dir=d['ganho'],
                bias_gyro=np.deg2rad(rng.uniform(-0.6, 0.6)), ruido_gyro=np.deg2rad(med['giro']['ruido']), escala_gyro=float(rng.uniform(0.95, 1.05)),
                escala_v=float(rng.uniform(0.92, 1.08)))


def tarefa(a):
    try:
        p = pista_de(a)
        p.prepara(a['semente'], a['nivel'], a.get('cond'), a.get('video', False))
        p.troca_p = a.get('P', {})   # trocas em fva_car.caminho.P (so no simulador)
        m0 = C.disco()[0]
        modelo = json.loads(ARQ_MODELO.read_text(encoding='utf-8'))
        cfg = dict(mundo=p, semente=a['semente'], mapa=m0.MAPA_CONES, fuzzy=m0.SUPERVISOR == 'fuzzy', T_FIM=p.S_fim / 0.3 + 15.0,
                   x0=p.partida[0], y0=p.partida[1], th0=p.partida[2], e_fora=p.e_fora, lat_img=C.LAT_IMG, jit_img=C.JIT_IMG, parada_s=10.0,
                   quadro=p.quadro, gancho_main=p.gancho_main, gancho_passo=p.gancho_passo, const_CAMINHO=a['metodo'], const_V_REF=a['v'],
                   const_ANTECIPA_DIRECAO=a['antecipa'], const_A_LAT_CURVA=a['a_lat'], **{f'const_{k}': v for k, v in a.get('const', {}).items()}, **sorteia_carro(modelo, p.med, np.random.default_rng([5, a['semente']])))
        r = S.roda(cfg)
    except Exception:
        import traceback
        return dict(a, erro=traceback.format_exc())
    v = r['passo'][:, 4]
    return dict(a, **C.metricas(r, p), v_media=float(v[v > 0.15].mean()) if np.any(v > 0.15) else 0.0, filme=p.filme)


# ---------------------------------------------------------------- ajuste do carro e P1 (previsao em malha aberta, janelas de 3 s)
GRADE_V = list(itertools.product((0.5, 0.8, 1.1, 1.5, 2.0, 2.5, 3.0), (0.15, 0.3, 0.6, 1.0, 1.5), (0.0, 0.1, 0.2, 0.5, 0.9), (0.0, 0.1, 0.25, 0.4)))   # K, tau, zona, atraso
GRADE_D = [(a, t) for a in np.arange(0.0, 0.46, 0.03) for t in np.arange(0.0, 0.31, 0.03)]
DT_A, DUR, ATRASO_V = 0.025, 3.0, 0.25   # o car.v do log e media movel de 0,5 s: atrasa ~0,25 s


def dados(run):
    # dict do log, ou None se a corrida nao serve: nao andou, volante parado (chave em RC) ou giroscopio incompleto
    try:
        car, lat = C._csv(run, 'car.csv'), C._csv(run, 'lateral.csv')
    except OSError:
        return None
    anda = car['v'] > 0.15
    if anda.sum() < 100 or np.isfinite(car['w_imu']).mean() < 0.99 or np.nanmax(car['u']) < 0.05:
        return None
    if np.std(lat['st'][np.interp(lat['t'], car['t'], car['v']) > 0.15]) < np.deg2rad(1.0):
        return None
    w = np.nan_to_num(car['w_imu'])
    t0 = car['t'][anda]
    fora = json.loads(ARQ_MANUSEIO.read_text(encoding='utf-8')).get(run, []) if ARQ_MANUSEIO.exists() else []   # carro na mao: nao e dado do carro
    janelas = [t for t in np.arange(t0[0], t0[-1] - DUR, 1.0) if np.interp(t, car['t'], car['v']) > 0.15 and not any(t - 0.5 < b and t + DUR > a for a, b in fora)]
    if not janelas:
        return None
    parado = (car['v'] < 0.02) & ~_dentro(car['t'], fora)
    return dict(run=run, t=car['t'], v=car['v'], u=car['u'], w=w, lt=lat['t'], st=lat['st'], janelas=janelas, fora=fora,
                bias=float(np.median(w[parado])) if parado.sum() > 10 else 0.0)


def _dentro(t, trechos):
    m = np.zeros(len(t), bool)
    for a, b in trechos:
        m |= (t >= a) & (t <= b)
    return m


def preve_v(par, d, t0):
    # (tg, v filtrada como o log, v verdadeira) em [t0, t0 + DUR], so com u; aquece 0,5 s antes
    K, tau, zona, atraso = par
    tg = np.arange(t0 - 0.5, t0 + DUR, DT_A)
    P = C.Planta(K, tau, zona, atraso, DT_A)
    P.fila = list(np.interp(tg[0] - DT_A * np.arange(len(P.fila), 0, -1), d['t'], d['u']))
    vlog = lambda t: np.interp(t + ATRASO_V, d['t'], d['v'])
    v = float(vlog(tg[0]))
    P.q = float(np.clip(v + tau * (vlog(tg[0] + 0.25) - vlog(tg[0] - 0.25)) / 0.5, -zona, 1.8))
    carro, vs = types.SimpleNamespace(u=0.0), np.empty(len(tg))
    for k, u in enumerate(np.interp(tg, d['t'], d['u'])):
        carro.u = u
        v = vs[k] = P(carro, v)
    cheio = np.concatenate([vlog(tg[0] - DT_A * np.arange(19, 0, -1)), vs])
    filt = np.convolve(cheio, np.ones(20) / 20, 'valid')
    m = tg >= t0 - 1e-9
    return tg[m], filt[m], vs[m]


def _filtra(st, tau, dt):
    if tau <= 0:
        return st
    saida, x = np.empty_like(st), st[0]
    for k, y in enumerate(st):
        x += dt / (tau + dt) * (y - x)
        saida[k] = x
    return saida


def preve_rumo(par, lt, st, tg, v):
    # rumo [rad] ganho desde tg[0], com o esterco gravado atrasado e filtrado
    dt = tg[1] - tg[0]
    g = np.arange(tg[0] - 1.0, tg[-1] + dt / 2, dt)
    ef = _filtra(np.interp(g - par['atraso'], lt, st), par['tau'], dt)
    return np.cumsum(par['ganho'] * v / L * np.tan(np.interp(tg, g, ef))) * dt


def erro_velocidade(run):
    d = dados(run)
    saida = np.empty(len(GRADE_V))
    for i, par in enumerate(GRADE_V):
        e = [preve_v(par, d, t0) for t0 in d['janelas']]
        saida[i] = np.mean([np.mean((f - np.interp(tg, d['t'], d['v'])) ** 2) for tg, f, _ in e])
    return saida


def ajusta_direcao(ds):
    # minimos quadrados: w = ganho * v/L * tan(st atrasado e filtrado) + vies de cada corrida
    melhor = None
    for atraso, tau in GRADE_D:
        A_, b_ = [], []
        for i, d in enumerate(ds):
            g = np.arange(d['t'][0], d['t'][-1], 0.03)
            v = np.interp(g, d['t'], d['v'])
            ef = _filtra(np.interp(g - atraso, d['lt'], d['st']), tau, 0.03)
            k = (v > 0.2) & ~_dentro(g, d['fora'])
            col = np.zeros((k.sum(), 1 + len(ds)))
            col[:, 0], col[:, 1 + i] = (v / L * np.tan(ef))[k], 1.0
            A_.append(col)
            b_.append(np.interp(g, d['t'], d['w'])[k])
        M, b = np.vstack(A_), np.concatenate(b_)
        sol = np.linalg.lstsq(M, b, rcond=None)[0]
        rms = np.sqrt(np.mean((M @ sol - b) ** 2))
        if melhor is None or rms < melhor[0]:
            melhor = (rms, dict(atraso=float(atraso), tau=float(tau), ganho=float(sol[0])))
    return melhor[1]


def ajusta(padroes):
    runs = sorted(p.name for p in C.ROXO.iterdir() if any(fnmatch.fnmatch(p.name, x) for x in padroes))
    ds = [d for d in map(dados, runs) if d]
    print(f"servem {len(ds)} de {len(runs)} corridas: {' '.join(d['run'][9:] for d in ds)}")
    assert len(ds) >= 2, 'P1 precisa de pelo menos 2 corridas (uma fica fora do ajuste)'
    with ProcessPoolExecutor() as ex:
        E = np.array(list(ex.map(erro_velocidade, [d['run'] for d in ds])))
    dire = [ajusta_direcao([d]) for d in ds]
    ev, er = [], []
    for i, d in enumerate(ds):   # P1: ajuste sem a corrida i, previsao nela
        outras = [j for j in range(len(ds)) if j != i]
        pv = GRADE_V[int(np.argmin((E[outras] * np.array([len(ds[j]['janelas']) for j in outras])[:, None]).sum(0)))]
        pd = ajusta_direcao([ds[j] for j in outras])
        v_i, r_i = [], []
        for t0 in d['janelas']:
            tg, f, v = preve_v(pv, d, t0)
            v_i.append((f - np.interp(tg, d['t'], d['v'])) ** 2)
            real = np.sum(np.interp(tg, d['t'], d['w']) - d['bias']) * DT_A
            r_i.append(abs(preve_rumo(pd, d['lt'], d['st'], tg, v)[-1] - real))
        ev += v_i
        er += r_i
        print(f"  fora {d['run'][9:]}: rms v {np.sqrt(np.mean(v_i)):.3f} m/s, erro de rumo p90 {np.degrees(np.percentile(r_i, 90)):.1f} graus ({len(r_i)} janelas) "
              f"| ajuste K {pv[0]} tau {pv[1]} zona {pv[2]} atraso {pv[3]}; direcao atraso {pd['atraso']:.2f} tau {pd['tau']:.2f} ganho {pd['ganho']:.2f}")
    rms, dentro = float(np.sqrt(np.mean(ev))), float(np.mean(np.degrees(er) <= 10.0))
    passa = rms <= 0.10 and dentro >= 0.90
    print(f"P1: rms v {rms:.3f} m/s (<= 0,10) | rumo <= 10 graus em {100 * dentro:.0f}% das janelas (>= 90%) -> {'PASSA' if passa else 'REPROVA'}")
    melhores = [GRADE_V[int(np.argmin(e))] for e in E]
    for d, p, x in zip(ds, melhores, dire):
        print(f"  so {d['run'][9:]}: K {p[0]} tau {p[1]} zona {p[2]} atraso {p[3]} | direcao atraso {x['atraso']:.2f} tau {x['tau']:.2f} ganho {x['ganho']:.2f}")
    modelo = dict(corridas=[d['run'] for d in ds], P1=dict(rms_v=rms, dentro_10=dentro, passa=passa),
                  velocidade={n: [float(min(p[i] for p in melhores)), float(max(p[i] for p in melhores))] for i, n in enumerate(('K', 'tau', 'zona', 'atraso'))},
                  direcao={n: [min(x[n] for x in dire), max(x[n] for x in dire)] for n in ('atraso', 'tau', 'ganho')})
    ARQ_MODELO.write_text(json.dumps(modelo, indent=1), encoding='utf-8')
    for k in ('velocidade', 'direcao'):
        print(k, modelo[k])


# ---------------------------------------------------------------- varredura e P2
def le_config(texto):
    m, v, ant, a = texto.split(':')
    return dict(metodo=m, v=float(v), antecipa=float(ant), a_lat=float(a))


def roda_tarefas(tarefas):
    with ProcessPoolExecutor(max_workers=max((os.cpu_count() or 2) - 1, 1)) as ex:
        res = list(ex.map(tarefa, tarefas))
    erros = [r for r in res if 'erro' in r]
    assert not erros, erros[0]['erro']
    return res


def chave(r):
    return (r['metodo'], r['v'], r['antecipa'], r['a_lat'])


def resumo(res):
    grupos = defaultdict(list)
    for r in res:
        grupos[chave(r)].append(r)
    linhas = []
    for k, g in grupos.items():
        metros = sum(min(max(r['s'], 0.0), r['S_fim']) for r in g)
        t = [r['t_fim'] - r['t_ini'] for r in g if r['motivo'] == 'chegou']
        pct = np.percentile(t, (50, 10, 90)) if t else (np.inf, np.nan, np.nan)
        coberto = np.mean([min(max(r['s'], 0.0) / r['S_fim'], 1.0) for r in g])
        linhas.append((10 * sum(r['toques'] for r in g) / max(metros, 1e-9), pct[0], k, len(t), len(g), pct, coberto))
    print(f"{'metodo v antecipa a_lat':28s} toques/10m  completou  coberto  tempo mediano [10% 90%]  motivos")
    for toq, _, k, ok, n, p, cob in sorted(linhas, key=lambda x: x[:2]):
        motivos = defaultdict(int)
        for r in grupos[k]:
            if r['motivo'] != 'chegou':
                motivos[r['motivo']] += 1
        print(f"{k[0]:6s} {k[1]:.2f} {k[2]:.2f} {k[3]:.2f}{'':8s} {toq:8.2f}  {ok:3d}/{n:<3d}    {100 * cob:4.0f}%   {p[0]:6.1f} [{p[1]:.1f} {p[2]:.1f}]  "
              f"{', '.join(f'{m} x{c}' for m, c in sorted(motivos.items()))}")
    p1 = json.loads(ARQ_MODELO.read_text(encoding='utf-8'))['P1']
    if not p1['passa'] and p1.get('aceito'):
        print(f"AVISO: P1 reprovado no criterio (rms v {p1['rms_v']:.4f} > 0,10); {p1['aceito']}. P2 ainda nao avaliado.")
    elif not p1['passa']:
        print('AVISO: P1 reprovado. Nao use estes numeros como tempo de volta.')


def grava(res, nome):
    cols = [c for c in res[0] if c not in ('filme', 'cond', 'trechos', 'tocados', 's_toques')]
    with open(C.FIG / f'simdet_{nome}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, cols, delimiter=';', extrasaction='ignore')
        w.writeheader()
        w.writerows(res)


def portao(arquivo, n=20):
    q = json.loads(Path(arquivo).read_text(encoding='utf-8'))
    passou = []
    for c in q['configs']:
        base = {k: c[k] for k in ('metodo', 'v', 'antecipa', 'a_lat')}
        nome = ' '.join(str(x) for x in base.values())
        if not c['completou_todas']:
            print(f'{nome}: o real nao completou todas, nao avaliavel')
            continue
        res = roda_tarefas([dict(base, perfil='provavel', trechos=q['trechos'], semente=k, nivel='medido') for k in range(n)])
        grava(res, f"p2_{c['metodo']}_{c['v']}")
        frac = np.mean([r['motivo'] == 'chegou' for r in res])
        sim = np.median([r['v_media'] for r in res if r['motivo'] == 'chegou']) if frac > 0 else np.nan
        real = []
        for run in c['corridas']:
            v = C._csv(run, 'car.csv')['v']
            real.append(v[v > 0.15].mean())
        erro = sim / np.median(real) - 1
        ok = bool(frac >= 0.8 and abs(erro) <= 0.15)
        passou.append(ok)
        print(f"{nome}: completa {100 * frac:.0f}% (>= 80) | v media sim {sim:.2f} real {np.median(real):.2f} ({100 * erro:+.0f}%, <= 15) -> {'passa' if ok else 'reprova'}")
    print('P2:', 'PASSA' if passou and all(passou) else 'REPROVA' if passou else 'NAO AVALIAVEL')


# ---------------------------------------------------------------- ver: pistas sorteadas e videos
def galeria():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(18, 13))
    for ax, (perfil, k) in zip(axs.flat, [('provavel', k) for k in range(8)] + [('projeto', k) for k in range(4)]):
        p = pista_de(dict(perfil=perfil, semente=k))
        for sel, cor in ((p.xy[:, 2] > 0.5, 'green'), (p.xy[:, 2] < 0.5, 'red')):
            ax.plot(p.xy[sel, 0], p.xy[sel, 1], 'o', color=cor, ms=3.5)
        ax.plot(p.partida[0], p.partida[1], 'k>', ms=9)
        w = p.largura[1]
        ax.set_title(f'{perfil} {k}: {p.S_fim:.0f} m, largura {w.min():.2f} a {w.max():.2f} m, {len(p.cones)} cones', fontsize=10)
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(alpha=0.3)
    fig.suptitle('Pistas sorteadas (eixos em metros; triângulo preto = largada)')
    fig.tight_layout()
    fig.savefig(C.FIG / 'simdet_pistas.png', dpi=90)


def _quadro(p, r, k):
    # o painel do sim_caminho (vista de cima + caixas) com o que o sensor entregou x o que existe
    from PIL import ImageDraw
    im = C._painel(p, r, k)
    d = ImageDraw.Draw(im)
    f = r['filme'][min(k, len(r['filme']) - 1)]
    W, H, E, z = 480, 400, 70.0, 0.75   # os do C._painel; z = escala da imagem da camera
    d.line([(0, H + p.cam.const['LINHA_HORIZONTE'] * z), (W, H + p.cam.const['LINHA_HORIZONTE'] * z)], fill=(110, 110, 110))
    if f.get('vistos'):
        pose, det = f['vistos']
        cx, cy = G.no_carro(pose, p.xy[:, 0], p.xy[:, 1])
        e = p.cam.esperado(cx, cy)
        for x, y, u, v in zip(cx[e], cy[e], *p.cam.pixel(cx[e], cy[e])):
            h = p.cam.F * 0.17 / p.cam.prof(x, y)
            d.polygon([((u - 0.35 * h) * z, H + v * z), ((u + 0.35 * h) * z, H + v * z), (u * z, H + (v - h) * z)], outline=(190, 190, 190))
        for c in det:
            x, y = C.disco()[0].no_chao(c['u'], c['v_pe'])
            X, Y = (float(np.ravel(q)[0]) for q in G.mundo(pose, x, y))
            a, b = (X - f['x']) * E + W / 2, H / 2 - (Y - f['y']) * E
            na_vista = 0 <= a <= W and 34 <= b <= H - 40   # fora disso a marca cairia sobre o texto ou sobre a camera
            if c.get('fantasma'):
                d.rectangle([c['u0'] * z - 3, H + c['v0'] * z - 3, (c['u0'] + c['largura']) * z + 3, H + (c['v0'] + c['altura']) * z + 3], outline=(255, 220, 0), width=2)
                if na_vista:
                    d.line([a - 7, b - 7, a + 7, b + 7], fill=(255, 220, 0), width=3)
                    d.line([a - 7, b + 7, a + 7, b - 7], fill=(255, 220, 0), width=3)
            elif na_vista:
                d.ellipse([a - 8, b - 8, a + 8, b + 8], outline=(255, 255, 255), width=2)
    # mapa da pista inteira
    x0, y0, x1, y1 = *p.xy[:, :2].min(0), *p.xy[:, :2].max(0)
    s = min(150 / (x1 - x0), 110 / (y1 - y0))
    ox, oy = W - 160, H - 122
    d.rectangle([ox - 6, oy - 6, ox + 154, oy + 114], fill=(0, 0, 0), outline=(120, 120, 120))
    for X, Y, g in p.xy:
        d.point((ox + (X - x0) * s, oy + 110 - (Y - y0) * s), fill=(0, 220, 70) if g > 0.5 else (255, 60, 60))
    a, b = ox + (f['x'] - x0) * s, oy + 110 - (f['y'] - y0) * s
    d.ellipse([a - 3, b - 3, a + 3, b + 3], fill=(255, 255, 255))
    d.rectangle([0, H - 32, ox - 8, H - 1], fill=(0, 0, 0))
    d.text((8, H - 28), 'circulo branco = deteccao   X amarelo = deteccao FALSA', fill=(255, 255, 255))
    d.text((8, H - 14), 'embaixo: triangulo cinza = cone que existe', fill=(200, 200, 200))
    d.text((8, H + 346), 'camera simulada: caixas = o que o main.py recebe', fill=(200, 200, 200))
    return im


def filma(configs, perfil, sementes, nivel, sufixo=''):
    import av
    from PIL import Image, ImageDraw
    for k in sementes:
        res = roda_tarefas([dict(c, perfil=perfil, semente=k, nivel=nivel, video=True) for c in configs])
        p = pista_de(res[0])
        p.cam = C.disco()[1]
        for r in res:
            r['direcao'] = 'ajustada'
        arq = C.FIG / f'simdet_{perfil}_{k}{sufixo}.mp4'
        with av.open(str(arq), 'w') as saida:
            fluxo = saida.add_stream('libx264', rate=10)
            fluxo.width, fluxo.height, fluxo.pix_fmt = 480 * len(res), 760, 'yuv420p'
            fluxo.options = {'crf': '28'}
            for q in range(max(len(r['filme']) for r in res)):
                quadro = Image.new('RGB', (480 * len(res), 760))
                for i, r in enumerate(res):
                    quadro.paste(_quadro(p, r, q), (480 * i, 0))
                    if i:
                        ImageDraw.Draw(quadro).line([(480 * i, 0), (480 * i, 760)], fill=(255, 255, 255), width=3)
                saida.mux(fluxo.encode(av.VideoFrame.from_image(quadro)))
            saida.mux(fluxo.encode())
        print(arq.name, '|', ' | '.join(f"{r['metodo']}: {r['motivo']}, {r['s']:.0f}/{r['S_fim']:.0f} m, {r['toques']} toques" for r in res))


# ---------------------------------------------------------------- teste
def teste():
    med = json.loads(C.ARQ_MEDIDAS.read_text(encoding='utf-8'))
    m, cam = C.disco()
    cam.aplica(m)
    X = np.array([[x, y, g] for x in (0.8, 1.5, 2.5, 3.5, 4.5) for y, g in ((0.5, 1), (-0.5, 0))], float)
    vis = cam.esperado(X[:, 0], X[:, 1])
    assert vis.sum() >= 5
    pose = np.array([0.0, 0.0, 0.0])
    mundo = np.column_stack([*G.mundo(pose, X[:, 0], X[:, 1]), X[:, 2]])
    vazio = (np.zeros(0), np.zeros(0))
    det = Sensor(parametros_sensor('perfeito', med), cam, len(X), np.random.default_rng(1), 0.05)([], vazio, mundo, pose)
    x, y, verde = m._cones_no_chao(det)
    assert len(x) == vis.sum(), (len(x), vis.sum())
    for a, b, g in zip(x, y, verde):
        d = np.hypot(X[vis, 0] - a, X[vis, 1] - b)
        assert d.min() < 0.01 and bool(X[vis][d.argmin(), 2]) == bool(g), (a, b, g, d.min())
    print('sensor perfeito: ok')
    par = parametros_sensor('medido', med)
    par = dict(par, falso=np.zeros(NB), troca=np.zeros(NB), desvio_real_x=np.zeros(NB), desvio_real_y=np.zeros(NB))
    s, n = Sensor(par, cam, len(X), np.random.default_rng(2), 0.05), 20000
    vistos = sum(len(s([], vazio, mundo, pose)) for _ in range(n)) / n
    b = np.clip(np.searchsorted(C.BX, X[vis, 0]) - 1, 0, NB - 1)
    a = np.clip(np.searchsorted(C.BA, cam.angulo(X[vis, 0], X[vis, 1])) - 1, 0, len(C.BA) - 2)
    esperado = par['ganha'][b, a].sum()
    assert abs(vistos - esperado) < 0.05 * vis.sum(), (vistos, esperado)
    print(f'sensor medido: {vistos:.2f} cones por quadro, tabela {esperado:.2f}: ok')
    for perfil in PERFIS:
        for k in range(100):
            p = pista_de(dict(perfil=perfil, semente=k))
            s_, w = p.largura
            lo = 0.8 if perfil == 'pior_08' else PERFIS[perfil]['larg'][0]
            assert w.min() >= lo - 1e-9 and w.max() <= PERFIS[perfil]['larg'][1] + 1e-9, (perfil, k, w.min(), w.max())
            assert np.max(np.abs(np.diff(w)) / np.maximum(np.diff(s_), 1e-9)) <= 0.3 + 1e-6
            assert not cruza(p.X[50:], p.Y[50:], w, s_) and p.S_fim > 8
            if perfil == 'pior_08':
                assert w[s_ < p.S_fim].min() < 0.81, (k, w[s_ < p.S_fim].min())
    print('pistas: ok')
    r = preve_rumo(dict(atraso=0.2, tau=0.1, ganho=0.9), np.arange(300) * 0.02, np.full(300, 0.2), 2 + np.arange(120) * 0.025, np.full(120, 0.8))
    assert abs(r[-1] - 0.9 * 0.8 / L * np.tan(0.2) * 3.0) < 0.02, r[-1]
    print('circulo de esterco constante: ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teste', action='store_true')
    ap.add_argument('--ajusta', nargs='+')
    ap.add_argument('--roda', action='store_true')
    ap.add_argument('--portao')
    ap.add_argument('--galeria', action='store_true')
    ap.add_argument('--filma', type=int, nargs='+', metavar='SEMENTE')
    ap.add_argument('--config', action='append', type=le_config)
    ap.add_argument('--perfil', default='provavel', choices=PERFIS)
    ap.add_argument('--nivel', default='medido', choices=('perfeito', 'medido', 'medido_original', 'condicao', *SO))
    ap.add_argument('--condicao', help='nome de uma condicao de rotulos/bancada.json')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--saida', default='varredura')
    a = ap.parse_args()
    if a.teste:
        teste()
    if a.ajusta:
        ajusta(a.ajusta)
    if a.roda:
        cond = json.loads((AQUI / 'rotulos' / 'bancada.json').read_text(encoding='utf-8'))[a.condicao] if a.nivel == 'condicao' else None
        res = roda_tarefas([dict(c, perfil=a.perfil, semente=k, nivel=a.nivel, cond=cond) for c in a.config for k in range(a.n)])
        grava(res, a.saida)
        resumo(res)
    if a.portao:
        portao(a.portao, a.n)
    if a.galeria:
        galeria()
    if a.filma:
        filma(a.config, a.perfil, a.filma, a.nivel)


if __name__ == '__main__':
    main()
