# -*- coding: utf-8 -*-
"""Testes do EKF (FILTRO_EKF) e do supervisor fuzzy (SUPERVISOR) do main.py. Rodar de veiculo_real/analise:  python testa_filtro.py
1. chaves desligadas = o main.py de antes (commit dado, com as constantes do disco): mesmo esterco e mesmo acelerador, ciclo a ciclo, em quadros reais
2. EKF sintetico: medida com ruido -> erro menor que o da medida; NIS medio perto de 3 (filtro consistente); porta (outlier) ignorada; reinicia se o filtro estava errado
3. fuzzy: fator em [0, 1], 1 com tudo bom, 0 sem medida por 1 s, monotono; control_func freia
"""
import subprocess
import sys
import types

import numpy as np

import compara_controle as C

REAL = C.REAL


def carro(t=0.0, v=0.8, st=0.0):
    car = types.SimpleNamespace(t=t, dt=0.03, v=v, a=0.0, u=0.0, st=st, vref=0.0, w=0.0, th=0.0, p=(0.0, 0.0), gear=None,
                                v_filt=types.SimpleNamespace(n=20), atuador=types.SimpleNamespace(max_throttle=0.3, th_pwm=0.0, trim_throttle=0.0))
    car.set_u = lambda u: setattr(car, 'u', float(np.clip(u, -1, 1)))
    car.set_steer = lambda s: setattr(car, 'st', float(s))
    car.set_reverse = car.set_forward = lambda: None
    return car


def modulo(**chaves):
    m = C.carrega((REAL / 'main.py').read_text(encoding='utf-8'), 'main_disco')
    m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS = 'fita', False, False
    for k, v in chaves.items():
        setattr(m, k, v)
    m._estado.clear()
    m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
    return m


def testa_equivalencia(commit='b4c50a8'):
    antigo_src = subprocess.run(['git', 'show', f'{commit}:veiculo_real/main.py'], capture_output=True, cwd=REAL, check=True).stdout.decode('utf-8')
    disco_src = (REAL / 'main.py').read_text(encoding='utf-8')
    disco = C.carrega(disco_src, 'main_disco')
    for pasta in ('20261029_194358', '20261029_215235'):
        imagens = C.quadros(pasta, 40)
        saidas = []
        for src, nome in ((antigo_src, 'main_antigo'), (disco_src, 'main_disco')):
            m = C.carrega(src, nome)
            m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS = 'fita', False, False
            for c in C.CONSTANTES:   # as constantes do disco nos dois: so o CODIGO muda entre eles
                if hasattr(disco, c) and hasattr(m, c):
                    setattr(m, c, getattr(disco, c))
            m.FILTRO_EKF, m.SUPERVISOR, m.RMS_MAX_FITA, m.MAPA_CONES = False, 'nitido', 0.0, False
            m.CLASSIFICADOR_COR, m.HORIZONTE_AUTO, m.PAREDE_ON = False, False, False   # o antigo nao tem a rejeicao por RMS
            saidas.append(C.corrida(m, imagens))
        a, b = saidas
        d_st, d_u = np.abs(a[:, 0] - b[:, 0]).max(), np.abs(a[:, 1] - b[:, 1]).max()
        print(f"1. equivalencia ({pasta}, {len(a)} ciclos): maior diferenca esterco {np.degrees(d_st):.6f} graus, acelerador {d_u:.6f}")
        assert d_st < 1e-12 and d_u < 1e-12, 'com as chaves desligadas o main.py nao e mais o de antes'


def sequencia(m, n_ciclos=400, ruido=True, outliers=(), semente=0):
    # fita reta e paralela ao carro, 8 cm ao lado, o carro anda reto a 0,8 m/s; a visao mede a cada 0,12 s (ruido da R_FITA);
    # outliers = {indice_do_quadro: (de, dpsi)}: a medida desse quadro erra por este deslocamento (a "porta")
    rng = np.random.default_rng(semente)
    R = m.R_FITA
    car = carro(v=0.8)
    verdade, filtrado, nis = [], [], []
    e_v, psi_v = 0.08, 0.0
    for k in range(n_ciclos):
        car.t = k * 0.03
        if k % 4 == 0:   # um quadro a cada 0,12 s
            q = k // 4
            zm = np.array([e_v, psi_v, 0.0]) + (rng.normal(0, 1, 3) * R if ruido else 0.0)
            if q in outliers:
                zm = zm + np.array([outliers[q][0], outliers[q][1], 0.0])
            m._estado['linha'] = (car.t, *zm)
            m._estado['n_linha'] = m._estado.get('n_linha', 0) + 1
            m._estado['visto'] = True
        e, psi = m.fita_prevista(car)
        e_v, psi_v = m._anda_fita(e_v, psi_v, 0.0, 0.8 * 0.03, 0.0)
        verdade.append((e_v, psi_v))
        filtrado.append((e, psi))
    return np.array(verdade), np.array(filtrado), m


def testa_ekf():
    m = modulo(FILTRO_EKF=True)
    ve, fi, m = sequencia(m)
    erro_ekf = np.sqrt(np.mean((fi[40:, 0] - ve[40:, 0]) ** 2))
    m2 = modulo(FILTRO_EKF=False)
    ve2, fi2, _ = sequencia(m2)
    erro_bruto = np.sqrt(np.mean((fi2[40:, 0] - ve2[40:, 0]) ** 2))
    print(f"2a. EKF x medida crua (fita reta, ruido da R_FITA): erro de e RMS {100*erro_ekf:.2f} cm x {100*erro_bruto:.2f} cm; NIS final {m._estado['nis']:.2f} (esperado ~3)")
    assert erro_ekf < erro_bruto, 'o filtro nao reduziu o ruido'
    assert 1.0 < m._estado['nis'] < 6.0, 'filtro inconsistente: NIS longe de 3'
    # porta: 3 quadros (0,36 s) com e = +0,35 m
    m = modulo(FILTRO_EKF=True)
    ve, fi, m = sequencia(m, outliers={q: (0.35, -0.2) for q in (40, 41, 42)})
    m3 = modulo(FILTRO_EKF=False)
    ve3, fi3, _ = sequencia(m3, outliers={q: (0.35, -0.2) for q in (40, 41, 42)})
    pico_ekf, pico_bruto = np.abs(fi[:, 0] - ve[:, 0])[150:].max(), np.abs(fi3[:, 0] - ve3[:, 0])[150:].max()
    print(f"2b. 3 quadros de 'porta' (e +35 cm): maior erro de e durante e depois dela: EKF {100*pico_ekf:.1f} cm, sem filtro {100*pico_bruto:.1f} cm")
    assert pico_ekf < 0.06 and pico_bruto > 0.2
    # filtro errado: a fita na verdade esta 40 cm ao lado e o filtro aprendeu outra coisa -> reinicia
    m = modulo(FILTRO_EKF=True)
    ve, fi, m = sequencia(m, n_ciclos=240, ruido=False)   # estado bom
    for q in range(10):   # 10 medidas seguidas coerentes entre si em e = 0,45, psi = 0
        m._estado['linha'] = (7.2 + 0.12 * q, 0.45, 0.0, 0.0)
        m._estado['n_linha'] += 1
        for i in range(4):
            c = carro(t=7.2 + 0.12 * q + 0.03 * i)
            m.fita_prevista(c)
    e_final = m._estado['fita'][0]
    print(f"2c. 10 medidas coerentes em e = +45 cm contra um filtro em ~+8 cm: e final {100*e_final:.0f} cm (reinicia depois de {m.N_REINICIA})")
    assert abs(e_final - 0.45) < 0.05, 'o filtro ficou preso ao estado errado'


def testa_fuzzy():
    m = modulo(SUPERVISOR='fuzzy')
    f = m.fator_confianca
    ideal = f(0.02, 3.0, 1.0, 0.05, 0)
    print(f"3a. fator com tudo bom {ideal:.2f}; 1 s sem medida {f(0.02, 3.0, 1.0, 1.0, 0):.2f}; incerteza 12 cm {f(0.12, 3.0, 1.0, 0.05, 0):.2f}; "
          f"3 ignoradas seguidas {f(0.02, 3.0, 1.0, 0.05, 3):.2f}; poucos pontos {f(0.02, 3.0, 0.1, 0.05, 0):.2f}")
    assert ideal >= 0.95 and f(0.02, 3.0, 1.0, 1.0, 0) < m.F_PARE
    for nome, serie in (('sigma_e', [f(s, 3.0, 1.0, 0.05, 0) for s in np.linspace(0.01, 0.2, 40)]),
                        ('t_sem', [f(0.02, 3.0, 1.0, t, 0) for t in np.linspace(0.0, 1.2, 40)]),
                        ('n_rej', [f(0.02, 3.0, 1.0, 0.05, n) for n in range(6)])):
        assert all(0.0 <= x <= 1.0 for x in serie), f'{nome}: fator fora de [0, 1]'
        assert all(b <= a + 1e-9 for a, b in zip(serie[:-1], serie[1:])), f'{nome}: fator nao e monotono'
    # control_func: fita sumiu por 1 s -> freia (u = -1); com o supervisor 'nitido' a mesma situacao tambem freia
    for sup in ('fuzzy', 'nitido'):
        m = modulo(SUPERVISOR=sup)
        car = carro(t=0.0, v=0.8)
        m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
        m._estado['visto'] = True
        m._estado['vdes'], m._estado['t_vdes'] = 0.8, 0.0
        freou, original = [], m._zera_lei
        m._zera_lei = lambda: (freou.append(car.t), original())   # so a regra de parada (frear) chama isto no laco normal
        for k in range(1, 80):   # 2,4 s sem nenhuma medida nova
            car.t = k * 0.03
            m.control_func(car)
        primeira = freou[0] if freou else None
        print(f"3b. supervisor {sup}: fita some (nenhuma medida nova); fator em t = 0,5 s {m.fator_confianca(0.0, 0.0, 1.0, 0.5, 0):.2f}; primeira frenagem em t = {primeira} s")
        assert primeira is not None and 0.8 <= primeira <= 1.1, f'supervisor {sup}: frenagem fora do esperado ({primeira})'


if __name__ == '__main__':
    testa_equivalencia()
    testa_ekf()
    testa_fuzzy()
    print('OK')
