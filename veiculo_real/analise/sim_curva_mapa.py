# -*- coding: utf-8 -*-
"""Malha FECHADA do main.py inteiro (cones + mapa + fuzzy + Stanley) numa curva em que a fileira de dentro sai do campo da camera.
Rodar de veiculo_real/analise:  python sim_curva_mapa.py [--rapido]   (grava rotulos/sim_curva.pkl; os graficos saem de plota_sim_curva.py)

O que e do main.py (nao reescrito aqui): processa_quadro (detecta cones, mapa, corredor), _atualiza_pose (giroscopio + odometro), direcao (Stanley +
previsao), control_func (rampa de velocidade, supervisor fuzzy ou nitido, freio). O que e do mundo simulado (hipoteses, nao medidas deste carro alem das
citadas): bicicleta cinematica, direcao com atraso puro + 1a ordem e ganho de guinada 0,85 (medidos nos logs reais: atraso 0,24-0,33 s, ganho 0,77-0,88),
giroscopio com bias e ruido, imagem 0,20 s mais velha que o carimbo (medido na estacionaridade dos cones), 12 quadros/s, 0,08 s de processamento,
velocidade que segue vref com atraso de 0,5 s e, freando (u = -1), desacelera 0,6 m/s^2 (sem freio no carro real: so atrito).
"""
import pickle
import sys
import types
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import analisa as A
import testa_cones as TC
import testa_stanley as T

AQUI = Path(__file__).resolve().parent
DT, FPS = 0.03, 12.0
BASE = dict(mapa=True, fuzzy=True, R=2.5, sentido=-1, T_FIM=45.0, y0=0.0, th0=0.0, lat_img=0.20, jit_img=0.0, lat_proc=0.08, atraso_dir=0.15, tau_dir=0.10,
            ganho_dir=0.85, bias_gyro=np.deg2rad(0.15), ruido_gyro=np.deg2rad(0.5), escala_gyro=1.0, apagao=None, semente=0, nome='',
            x0=0.0, escala_v=1.0, e_fora=0.9)
# ganchos opcionais (sim_caminho.py): cfg['mundo'] (objeto pronto, no lugar do Mundo; se tiver .renderiza, desenha ele), cfg['quadro'](t_c, rng) -> (t do proximo quadro,
# atraso ate a medida), cfg['gancho_main'](m, car) depois de carregar o main.py, cfg['planta_v'](car, v) -> v (planta longitudinal de fora),
# cfg['gancho_passo'](t, m, car, (x, y, th, v)) no fim de cada ciclo


class Mundo:
    """Centro do corredor (X, Y, TH, S a cada 1 cm) e os cones: verde sempre a ESQUERDA, vermelho a direita. sentido -1 = curva para a direita:
    a fileira de dentro e a vermelha e sai do campo da camera (o caso do carro real em 30/10)."""

    def __init__(self, R, sentido, reta0=4.0, arco=np.pi / 2, saida=8.0, x_ini=-1.0):
        ds = 0.01
        self.S = np.arange(int((reta0 + arco * R + saida) / ds) + 1) * ds
        self.S_fim = self.S[-1] - 4.0   # chegada: ainda ha 4 m de cones a frente (sem isso o carro para no fim do corredor, e isso e certo)
        self.TH = np.where(self.S < reta0, 0.0, sentido * np.minimum((self.S - reta0) / R, arco))
        self.X, self.Y = x_ini + np.cumsum(np.cos(self.TH)) * ds, np.cumsum(np.sin(self.TH)) * ds
        meia, i = TC.LARGURA_CORREDOR / 2, (np.arange(0.0, self.S[-1], TC.PASSO) / ds).astype(int)
        nx, ny = -np.sin(self.TH[i]), np.cos(self.TH[i])
        self.cones = [('verde', self.X[i][k] + meia * nx[k], self.Y[i][k] + meia * ny[k]) for k in range(len(i))] + \
                     [('vermelho', self.X[i][k] - meia * nx[k], self.Y[i][k] - meia * ny[k]) for k in range(len(i))]

    def verdade(self, xf, yf, th):
        # (e, psi, s): o centro no eixo lateral do eixo dianteiro, na convencao do main.py (e > 0 = centro a esquerda; psi = rumo do centro - rumo do carro)
        dx = np.cos(th) * (self.X - xf) + np.sin(th) * (self.Y - yf)
        dy = -np.sin(th) * (self.X - xf) + np.cos(th) * (self.Y - yf)
        cand = np.flatnonzero(dx ** 2 + dy ** 2 < 1.5 ** 2)
        if not len(cand):
            return np.nan, np.nan, np.nan
        i = cand[np.argmin(np.abs(dx[cand]))]
        return float(dy[i]), float((self.TH[i] - th + np.pi) % (2 * np.pi) - np.pi), float(self.S[i])

    def a_vista(self, xf, yf, th):
        # cones (verde, vermelho) dentro do quadro: a mesma projecao do renderiza
        n = [0, 0]
        for cor, X, Y in self.cones:
            dx, dy = np.cos(th) * (X - xf) + np.sin(th) * (Y - yf), -np.sin(th) * (X - xf) + np.cos(th) * (Y - yf)
            if dx < 0.3 or dx > 5.0:
                continue
            p = np.array([dx - T.XC, dy, -T.ALT])
            prof = p @ T.Z_C
            u = T.W / 2 + T.F * (p @ T.X_C) / prof
            if prof > 0 and 0 <= u < T.W:
                n[cor == 'vermelho'] += 1
        return tuple(n)


def carro_falso(m):
    car = types.SimpleNamespace(t=0.0, dt=DT, v=0.0, a=0.0, u=0.0, st=0.0, vref=0.0, w=0.0, w_imu=0.0, th=0.0, p=(0.0, 0.0), gear=None,
                                v_filt=types.SimpleNamespace(n=20), atuador=types.SimpleNamespace(max_throttle=0.3, th_pwm=0.0, trim_throttle=0.0))
    car.set_u = lambda u: setattr(car, 'u', float(np.clip(u, -1, 1)))
    car.set_steer = lambda s: setattr(car, 'st', float(np.clip(s, -m.BATENTE, m.BATENTE)))
    car.set_reverse = car.set_forward = lambda: None
    return car


def carrega_main(cfg):
    m = A.carrega_main()
    m.ALTURA_CAMERA, m.X_CAMERA, m.FOV_HORIZONTAL, m.LINHA_HORIZONTE, m.SINAL_DIRECAO = T.ALT, T.XC, 60.0, T.LH, 1.0
    m.GUINADA_CAMERA, m.MEDE_GUINADA = 0.0, False   # a camera sintetica e reta (a guinada do main.py e a do carro real); calibracao ligada no disco nao anda
    m.H_CHAO = m.homografia_pinhole()
    m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS, m.BUSCA_ARCO, m.BUSCA_RE = 'cones', False, False, False, False
    m.HORIZONTE_AUTO, m.FILTRO_EKF, m.CLASSIFICADOR_COR = False, False, False   # camera sintetica de geometria exata: o horizonte nao precisa ser aprendido
    m.MAPA_CONES, m.SUPERVISOR = bool(cfg['mapa']), 'fuzzy' if cfg['fuzzy'] else 'nitido'
    m.LARGADA_SONAR = False   # o mundo sintetico nao tem obstaculo: a trava nunca soltaria (o cenario da largada liga com const_LARGADA_SONAR=True)
    m.ARUCO = False           # o mundo sintetico nao desenha ArUco (o cenario do ArUco liga com const_ARUCO=True; analise/verifica_aruco.py)
    m.PROVA = 0               # sem Y nem ID 0 no mundo sintetico (o cenario da prova 1 liga com const_PROVA=1; analise/verifica_prova1.py)
    for k, v in cfg.items():   # const_NOME = valor troca uma constante do main.py; sem isso valem as do DISCO (as do carro), nao as dos testes
        if k.startswith('const_'):
            setattr(m, k[6:], v)
    m._estado.clear()
    m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
    return m


def roda(cfg):
    cfg = {**BASE, **cfg}
    rng = np.random.default_rng(cfg['semente'])
    m, mu = carrega_main(cfg), cfg.get('mundo') or Mundo(cfg['R'], cfg['sentido'])
    car = carro_falso(m)
    if cfg.get('gancho_main'):
        cfg['gancho_main'](m, car)
    renderiza = getattr(mu, 'renderiza', TC.renderiza)
    caos = cfg.get('caos')   # dict(falta, cor, extras): CAOS NA DETECCAO (leitura_caos.py faz o mesmo so no ajuste). falta/cor = prob. por cone e por quadro; extras = cones a mais, FIXOS no mundo
    if caos:                 # (como um cone de outro corredor ou um reflexo persistente), a 0,3-1,4 m do centro do caminho
        mu.cones = mu.cones + [(str(rng.choice(['verde', 'vermelho'])), float(mu.X[i] - lado * d * np.sin(mu.TH[i])), float(mu.Y[i] + lado * d * np.cos(mu.TH[i])))
                               for i, lado, d in ((int(rng.integers(len(mu.X))), rng.choice([-1, 1]), rng.uniform(0.3, 1.4)) for _ in range(caos['extras']))]
        det0 = m.detecta_cones

        def detecta(img):
            saida = []
            for c in det0(img):
                if rng.random() < caos['falta']:
                    continue
                saida.append({**c, 'cor': ('verde' if c['cor'] == 'vermelho' else 'vermelho')} if rng.random() < caos['cor'] else c)
            return saida
        m.detecta_cones = detecta
    if cfg.get('ruido_medida') is not None or cfg.get('perda'):
        # ruido de medida realista (ekf_sim.py): soma na medida (e, psi, c) um sorteio de amostras REAIS e/ou perde a medida em rajadas (cadeia de Markov: fracao f, comprimento medio L)
        ruido, (f, comp), orig = cfg.get('ruido_medida'), cfg.get('perda') or (0.0, 1.0), m.mede_guia
        perdendo = [False]

        def mede_guia(*a, **k):
            z = orig(*a, **k)
            perdendo[0] = rng.random() < (1 - 1.0 / comp if perdendo[0] else f / comp / max(1 - f, 1e-9))
            if z is None or perdendo[0]:
                return None
            if ruido is not None:
                d = ruido[rng.integers(len(ruido))]
                z = (z[0] + d[0], z[1] + d[1], z[2] + d[2])
            return z
        m.mede_guia = mede_guia
    L = T.L
    x, y, th, v, st_ef = cfg['x0'], cfg['y0'], cfg['th0'], 0.0, 0.0
    n_atraso = max(int(round(cfg['atraso_dir'] / DT)), 0)
    buf = deque([0.0] * (n_atraso + 1), maxlen=n_atraso + 1)
    hist = []          # (t, xf, yf, th) verdadeiros: a camera pede a pose de t - lat_img
    passo, quadros, pendentes, k_q, t_q = [], [], [], 0, 0.0
    parado_desde, fim, motivo = None, None, 'tempo'
    for k in range(int(cfg['T_FIM'] / DT)):
        t = k * DT
        car.t = t
        xf, yf = x + L * np.cos(th), y + L * np.sin(th)
        hist.append((t, xf, yf, th))
        h = np.array(hist)
        # camera: quadro k_q carimbado em k_q / FPS; a imagem e do instante carimbo - lat_img; entrega depois de lat_proc
        while t >= t_q:
            t_c = t_q
            k_q += 1
            t_q, lat_proc = cfg['quadro'](t_c, rng) if cfg.get('quadro') else (k_q / FPS, cfg['lat_proc'])
            if cfg['apagao'] and cfg['apagao'][0] <= t_c < cfg['apagao'][1]:
                continue
            ti = max(t_c - cfg['lat_img'] - (rng.uniform(-cfg['jit_img'], cfg['jit_img']) if cfg['jit_img'] else 0.0), 0.0)   # jit_img: a idade do quadro varia de um para outro (fila do V4L2)
            pose = tuple(float(np.interp(ti, h[:, 0], h[:, i])) for i in (1, 2, 3))
            pendentes.append((t_c + lat_proc, renderiza(mu.cones, *pose, rng=rng), t_c, pose))
        while pendentes and pendentes[0][0] <= t:
            _, img, t_c, pose = pendentes.pop(0)
            medida = m.processa_quadro(img, t_c)
            medida = medida if type(medida) is tuple and len(medida) == 3 else None   # so (e, psi, c); outro retorno (metodo de caminho) nao e medida da guia
            e_v, psi_v, s_v = mu.verdade(*pose)
            quadros.append(dict(t=t_c, medida=medida, fonte=m._estado.get('fonte_mapa', 0), n_quadro=len(m._estado.get('desenho_cones', ((),))[0]),
                                n_mapa=m._estado.get('n_mapa', np.nan), vistos=mu.a_vista(*pose), e_v=e_v, psi_v=psi_v,
                                nis=m._estado.get('nis', np.nan), n_rej=m._estado.get('n_rej', 0)))
        # ciclo de controle, como o _laco_de_controle do main.py
        m._atualiza_pose(car)
        car.set_steer(m.direcao(car))
        m.control_func(car)
        e_v, psi_v, s_v = mu.verdade(xf, yf, th)
        e_p, psi_p = m._estado['fita'][:2] if 'fita' in m._estado else (np.nan, np.nan)
        passo.append((t, x, y, th, v, car.st, st_ef, m._estado.get('fator', 1.0), e_p, psi_p, m._estado.get('sem_fita', 0.0), e_v, psi_v, s_v, car.vref))
        # fisica
        buf.append(car.st)
        st_ef += DT / cfg['tau_dir'] * (buf[0] - st_ef)
        w = cfg['ganho_dir'] * v / L * np.tan(st_ef)
        x, y, th = x + v * np.cos(th) * DT, y + v * np.sin(th) * DT, th + w * DT
        car.w_imu = cfg['escala_gyro'] * w + cfg['bias_gyro'] + cfg['ruido_gyro'] * rng.normal()
        car.w = car.v / L * np.tan(car.st)
        if cfg.get('planta_v'):
            v = cfg['planta_v'](car, v)
        else:
            a = (-0.6 if v > 0 else 0.0) if car.u <= -0.99 else float(np.clip((car.vref - car.v) / 0.5, -0.9, 0.9))
            v = max(v + a * DT, 0.0)
        car.v = cfg['escala_v'] * v   # o carro mede v pelo encoder
        if cfg.get('gancho_passo'):
            cfg['gancho_passo'](t, m, car, (x, y, th, v))
        if not np.isnan(s_v) and s_v > mu.S_fim:
            fim, motivo = t, 'chegou'
            break
        if not np.isnan(e_v) and abs(e_v) > cfg['e_fora']:
            fim, motivo = t, 'saiu do corredor'
            break
        if t > 3.0 and v < 0.03:
            parado_desde = parado_desde if parado_desde is not None else t
            if t - parado_desde > cfg.get('parada_s', 5.0):
                fim, motivo = t, f"parado ha {cfg.get('parada_s', 5.0):.0f} s"
                break
        else:
            parado_desde = None
    P = np.array(passo)
    ok = [q for q in quadros if q['medida'] is not None]
    erro = np.array([[q['medida'][0] - q['e_v'], q['medida'][1] - q['psi_v']] for q in ok]) if ok else np.zeros((0, 2))
    return dict(cfg=cfg, passo=P, quadros=quadros, motivo=motivo, t_fim=fim, mundo_cones=mu.cones, centro=(mu.X, mu.Y),
                parado_s=float(np.sum((P[:, 4] < 0.05) & (P[:, 0] > 3.0)) * DT), e_max=float(np.nanmax(np.abs(P[:, 11]))),
                com_medida=len(ok) / max(len(quadros), 1), via_mapa=sum(q['fonte'] == 1 for q in ok) / max(len(ok), 1),
                erro_medida=erro, **({'m': m, 'car': car, 'mu': mu, 'img': img, 'pose_img': pose} if cfg.get('devolve_m') else {}))


GRADE = [dict(nome=f"{'mapa' if mapa else 'sem mapa'} + {'fuzzy' if fuzzy else 'nitido'}", mapa=mapa, fuzzy=fuzzy)
         for mapa in (False, True) for fuzzy in (False, True)]

CENARIOS = {
    'curva dir R 2.5 (vermelha sai de vista)': dict(R=2.5, sentido=-1),
    'curva dir R 1.8 (fechada)': dict(R=1.8, sentido=-1),
    'curva esq R 2.5 (verde sai de vista)': dict(R=2.5, sentido=+1),
    'curva dir R 2.5, saida torta (-0.2 m, 10 graus)': dict(R=2.5, sentido=-1, y0=-0.20, th0=np.deg2rad(10)),
    'curva dir R 2.5, camera cega 1.5 s na curva': dict(R=2.5, sentido=-1, apagao=(14.0, 15.5)),
    'curva dir R 1.5 (a mais fechada que o carro faz)': dict(R=1.5, sentido=-1),
    'curva dir R 2.5, camera cega 3 s na curva': dict(R=2.5, sentido=-1, apagao=(14.0, 17.0)),
    'curva dir R 1.8, giroscopio com bias 1 grau/s': dict(R=1.8, sentido=-1, bias_gyro=np.deg2rad(1.0)),
}


# estresse do MAPA (so mapa + fuzzy, na curva mais fechada): o que o mapa assume (atraso de imagem 0,2 s, giroscopio exato) errado
ROBUSTEZ = {
    'R 1.5, imagem 0.35 s velha (o mapa assume 0.2)': dict(R=1.5, lat_img=0.35),
    'R 1.5, imagem 0.05 s velha (o mapa assume 0.2)': dict(R=1.5, lat_img=0.05),
    'R 1.5, giroscopio com escala 0.85': dict(R=1.5, escala_gyro=0.85),
    'R 1.5, giroscopio com escala 1.15': dict(R=1.5, escala_gyro=1.15),
    'R 1.5, giroscopio com ruido 2 graus/s': dict(R=1.5, ruido_gyro=np.deg2rad(2.0)),
    'R 1.5, direcao com atraso 0.3 s e ganho 0.7': dict(R=1.5, atraso_dir=0.30, ganho_dir=0.70),
    'R 1.5, camera cega 4 s na curva': dict(R=1.5, apagao=(12.0, 16.0)),
    'R 1.5, tudo junto (0.35 s, escala 0.85, ruido 2, direcao ruim)': dict(R=1.5, lat_img=0.35, escala_gyro=0.85, ruido_gyro=np.deg2rad(2.0), atraso_dir=0.30, ganho_dir=0.70),
}


CAOS = {0: None, 1: dict(falta=0.10, cor=0.02, extras=2), 2: dict(falta=0.25, cor=0.05, extras=5), 3: dict(falta=0.40, cor=0.10, extras=10)}


def _tarefa(args):
    cenario, cfg = args
    r = roda(cfg)
    r['cenario'] = cenario
    return r


if __name__ == '__main__':
    rapido = '--rapido' in sys.argv
    if '--robustez' in sys.argv:
        tarefas = [(c, {**cfg, **g}) for c, cfg in ROBUSTEZ.items() for g in GRADE[2:] if g['fuzzy']]
    else:
        cenarios = {k: v for k, v in CENARIOS.items() if not rapido or k.startswith('curva dir R 2.5 (')}
        tarefas = [(c, {**cfg, **g}) for c, cfg in cenarios.items() for g in GRADE]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_tarefa, tarefas))
    for r in res:
        print(f"{r['cenario']:50s} {r['cfg']['nome']:18s} {r['motivo']:18s} t_fim {r['t_fim'] or float('nan'):5.1f} s  |e|max {100 * r['e_max']:5.1f} cm  "
              f"parado {r['parado_s']:4.1f} s  v medio {r['passo'][r['passo'][:, 0] > 3, 4].mean():.2f}  fator mediano {np.median(r['passo'][r['passo'][:, 0] > 3, 7]):.2f}  "
              f"medida em {100 * r['com_medida']:3.0f}% dos quadros ({100 * r['via_mapa']:2.0f}% pelo mapa)")
    nome = next((a.split('=')[1] for a in sys.argv if a.startswith('--saida=')), 'sim_curva')   # --saida=antes grava rotulos/antes.pkl
    with open(AQUI / 'rotulos' / (nome + ('_rapido' if rapido else '') + '.pkl'), 'wb') as f:
        pickle.dump(res, f)
