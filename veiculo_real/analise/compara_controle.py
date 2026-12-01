# -*- coding: utf-8 -*-
"""O controle da FITA mudou entre duas versoes do main.py?  Rodar de veiculo_real/analise:
    python compara_controle.py [commit_antigo]        (default c3c880f = ultimo commit antes dos cones)
    python compara_controle.py --cones                (CAMINHO = 'atual' nao mudou nada? analise/rotulos/main_base.py x ../main.py nos cones)
Com --cones: GUIA = 'cones', a corrida 20261030_044903 inteira (quadros do camera.mp4, v, w_imu e sonar gravados, instantes do lateral.csv),
_atualiza_pose -> direcao -> control_func -> _registra_ciclo, malha aberta. Compara esterco, acelerador, vref, medidas e linhas do lateral.csv.
Carrega o main.py do commit e o do disco (GUIA = 'fita') e passa pelos dois a MESMA sequencia: quadros reais de duas corridas,
visao -> previsao -> Stanley -> controle de velocidade, com um carro de mentira. Compara o esterco e o acelerador ciclo a ciclo.
1. com as chaves de busca iguais nos dois (desligadas, como no commit): diferenca = mudanca no controle em si
2. com as chaves como estao no arquivo do disco: diferenca = efeito das constantes que mudaram
"""
import glob
import importlib.util
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from cones_reais import carrega_bgr

REAL = Path(__file__).resolve().parents[1]
ROXO = REAL / 'tools' / 'experimentos' / 'roxo'
CONSTANTES = ('V_REF', 'V_CURVA', 'TAXA_RAMPA_V', 'K_STANLEY', 'K_SOFT', 'SINAL_DIRECAO', 'TRIM_DIRECAO', 'L_CARRO', 'ALTURA_CAMERA', 'X_CAMERA',
              'FOV_HORIZONTAL', 'LINHA_HORIZONTE', 'H_MIN', 'H_MAX', 'S_MIN', 'V_MIN', 'FILTRO_RELATIVO', 'AMARELO_REL_MIN', 'H_MAX_REL', 'FAIXA_VISAO', 'X_MAX_VISAO', 'JANELA_FITA',
              'JANELA_FINA', 'TRECHO_CURVA', 'C_MAX', 'MIN_PIXELS', 'MAX_PIXELS', 'D_SEM_FITA', 'T_SEM_FITA', 'E_MAX_FITA', 'V_GUARDA', 'ACELERADOR_MAX',
              'KP', 'TD', 'TAU_VDES', 'K_FF', 'TAU_FF', 'BUSCA_ARCO', 'BUSCA_RE', 'V_BUSCA', 'V_RETOMADA', 'D_PROGRESSO', 'ADAS_ON')


def carrega(src, nome):
	sys.path.insert(0, str(REAL))
	try:
		while True:
			for m in [m for m in sys.modules if m == 'fva_car' or m.startswith('fva_car.')]:
				del sys.modules[m]
			mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(nome, loader=None))
			try:
				exec(compile(src, nome, 'exec'), mod.__dict__)
				return mod
			except ModuleNotFoundError as e:
				if e.name.split('.')[0] == 'fva_car':
					raise
				sys.modules[e.name] = MagicMock()
	finally:
		sys.path.pop(0)


def quadros(pasta, n=60):
	arquivos = [f for f in sorted(glob.glob(str(ROXO / pasta / 'quadros' / '*.png'))) if os.path.getsize(f) > 0][:n]
	return [carrega_bgr(f) for f in arquivos]


def carro_falso(dt=0.03):
	car = types.SimpleNamespace(t=0.0, dt=dt, v=0.0, a=0.0, u=0.0, st=0.0, vref=0.0, w=0.0, th=0.0, p=(0.0, 0.0), gear=None,
	                            v_filt=types.SimpleNamespace(n=20), atuador=types.SimpleNamespace(max_throttle=0.3, th_pwm=0.0, trim_throttle=0.0))
	car.set_u = lambda u: setattr(car, 'u', float(np.clip(u, -1, 1)))
	car.set_steer = lambda st: setattr(car, 'st', float(np.clip(st, -0.349, 0.349)))
	car.set_reverse = car.set_forward = lambda: None
	return car


def corrida(m, imagens, ciclos_por_quadro=3, dt=0.03):
	# visao -> direcao -> control_func, como o _laco_de_controle do main.py, com um carro de mentira (integrador simples)
	m._estado.clear()
	car = carro_falso(dt)
	m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
	saida = []
	for img in imagens:
		m.processa_quadro(img, car.t)
		for _ in range(ciclos_por_quadro):
			car.t += dt
			car.v = float(np.clip(car.v + 1.6 * max(car.u, -0.5) * dt, 0.0, 1.5))
			car.set_steer(m.direcao(car))
			m.control_func(car)
			saida.append((car.st, car.u, car.vref, m._estado.get('sem_fita', 0.0), {None: 0}.get(m._estado.get('busca'), 1)))
	return np.array(saida)


def compara(nome, a, b):
	d_st, d_u = np.degrees(np.abs(a[:, 0] - b[:, 0])), np.abs(a[:, 1] - b[:, 1])
	print(f"   {nome:34s}: esterco: maior diferenca {d_st.max():6.3f} graus, ciclos diferentes {int((d_st > 1e-9).sum()):4d}/{len(a)} | "
	      f"acelerador u: maior diferenca {d_u.max():.4f}, ciclos diferentes {int((d_u > 1e-9).sum()):4d}/{len(a)} | ciclos em busca: {int(a[:, 4].sum())} x {int(b[:, 4].sum())}")
	return d_st.max(), d_u.max()


RUN_CONES = '20261030_044903'
LAT = 0.08   # s -- do quadro captado ate o processamento terminar, como no replay_mapa.py
_GRAVADAS = {}


def gravada(run=RUN_CONES):
	# quadros e sinais de uma corrida gravada (lidos uma vez)
	if run not in _GRAVADAS:
		import av
		pasta = ROXO / run
		le = lambda nome: np.genfromtxt(pasta / nome, delimiter=',', names=True)
		ts = le('video_timestamps.csv')['t']
		imagens = [f.to_ndarray(format='bgr24') for f in av.open(str(pasta / 'camera.mp4')).decode(video=0)]
		n = min(len(ts), len(imagens))
		_GRAVADAS[run] = types.SimpleNamespace(ts=ts[:n], quadros=imagens[:n], car=le('car.csv'), lat=le('lateral.csv'), sonar=le('sonar.csv'))
	return _GRAVADAS[run]


def roda_cones(m, run=RUN_CONES, t_fim=1e9, congela=None, sem_giro=None, buraco=None, gancho=None):
	# o _laco_de_controle do main.py com os quadros, v, w_imu e sonar gravados, nos instantes de controle do lateral.csv (malha aberta).
	# Falhas: congela = t a partir do qual a camera repete a ultima imagem; sem_giro = t a partir do qual w_imu e nan; buraco = (t0, t1) sem
	# ciclos de controle (a visao continua). gancho(m, car) depois de cada ciclo. Devolve (saida [t, st, u, vref], quadros [(t, medida, ms)], carro com os logs)
	d = gravada(run)
	m._estado.clear()
	m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
	car = carro_falso()
	sonar_log, lateral_log, saida, vistos = [], [], [], []
	prox, t_ant, parada = 0, 0.0, None
	for t in d.lat['t']:
		if t >= t_fim:
			break
		if buraco is not None and buraco[0] <= t < buraco[1]:
			continue
		car.t, car.dt, t_ant = float(t), float(t - t_ant), float(t)
		car.v = float(np.interp(t, d.car['t'], d.car['v']))
		car.w = float(np.interp(t, d.car['t'], d.car['w_model']))
		car.w_imu = np.nan if sem_giro is not None and t >= sem_giro else float(np.interp(t, d.car['t'], d.car['w_imu']))
		while prox < len(d.ts) and d.ts[prox] + LAT <= t:
			i, prox = prox, prox + 1
			img = d.quadros[i]
			if congela is not None and d.ts[i] >= congela:
				parada = d.quadros[i - 1] if parada is None else parada
				img = parada.copy()   # como a camera travada: um array novo com os mesmos pixels
			t0 = time.perf_counter()
			medida = m.processa_quadro(img, float(d.ts[i]))
			vistos.append((float(d.ts[i]), medida, 1e3 * (time.perf_counter() - t0)))
		m._atualiza_pose(car)
		car.set_steer(m.direcao(car))
		j = max(int(np.searchsorted(d.sonar['t'], t, side='right')) - 1, 0)
		dist, valido = float(d.sonar['d'][j]), bool(d.sonar['valid'][j])
		m._estado['sonar'] = (dist, valido)
		m.control_func(car)
		m._registra_ciclo(car, dist, valido, sonar_log, lateral_log)
		saida.append((car.t, car.st, car.u, car.vref))
		if gancho is not None:
			gancho(m, car)
	car.logs = (sonar_log, lateral_log)
	return np.array(saida), vistos, car


def identidade_cones():
	base_src = (REAL / 'analise' / 'rotulos' / 'main_base.py').read_text(encoding='utf-8')
	disco_src = (REAL / 'main.py').read_text(encoding='utf-8')
	d = carrega(disco_src, 'main_disco')
	assert d.CAMINHO == 'atual', f"o main.py do disco esta com CAMINHO = {d.CAMINHO!r}"
	print(f"disco: CAMINHO {d.CAMINHO!r}, GUIA {d.GUIA!r}, ADAS_ON {d.ADAS_ON}, V_REF {d.V_REF}, ANTECIPA_DIRECAO {d.ANTECIPA_DIRECAO}, "
	      f"VEL_POR_CURVATURA {d.VEL_POR_CURVATURA}, SUPERVISOR {d.SUPERVISOR!r}, MAPA_CONES {d.MAPA_CONES}")

	def roda(src, nome, chaves):
		m = carrega(src, nome)   # modulo NOVO a cada corrida
		m.GUIA = 'cones'
		for k, v in chaves.items():
			setattr(m, k, v)
		saida, vistos, car = roda_cones(m)
		return m, saida, vistos, [np.array(x, float) for x in car.logs]

	pior = 0.0
	for rotulo, chaves in (('chaves do disco', {}), ('ADAS ligado e ANTECIPA_DIRECAO 0,33 nos dois', {'ADAS_ON': True, 'ANTECIPA_DIRECAO': 0.33})):
		print(f"\n{RUN_CONES}, GUIA 'cones', {rotulo}:")
		_, a, qa, la = roda(base_src, 'main_base', chaves)
		for nome, src in (('0. base x base (repetibilidade)', base_src), ('1. base x disco', disco_src)):
			m, b, qb, lb = roda(src, nome, chaves)
			assert len(a) == len(b) and len(qa) == len(qb)
			d_st, d_u, d_v = np.degrees(np.abs(a[:, 1] - b[:, 1])), np.abs(a[:, 2] - b[:, 2]), np.abs(a[:, 3] - b[:, 3])
			n_dif = int(((d_st > 0) | (d_u > 0) | (d_v > 0)).sum())
			dif_log = sum(int((~((x == y) | (np.isnan(x) & np.isnan(y)))).any(1).sum()) for x, y in zip(la, lb))   # sonar.csv e lateral.csv
			dif_med = sum(x[1] != y[1] for x, y in zip(qa, qb))
			print(f"   {nome:32s}: {len(a)} ciclos, {len(qa)} quadros | esterco: maior diferenca {d_st.max():.3f} graus | acelerador u: {d_u.max():.3f} | "
			      f"vref: {d_v.max():.3f} | ciclos diferentes {n_dif} | linhas de log diferentes {dif_log} | medidas diferentes {dif_med}")
			pior = max(pior, d_st.max(), d_u.max(), d_v.max(), n_dif, dif_log, dif_med)
			assert 'novo' not in m._estado and 'fva_car.caminho' not in sys.modules, "CAMINHO 'atual' carregou o metodo novo"
		print(f"   (exercitado: {int((a[:, 2] > -1).sum())} ciclos com acelerador, {int((a[:, 2] <= -1).sum())} freando, {int((np.abs(a[:, 1]) > 0).sum())} com esterco, "
		      f"{sum(x[1] is not None for x in qa)} quadros com medida, {int((la[0][:, 4] > 0).sum())} ciclos com o ADAS agindo)")
	assert pior == 0, "CAMINHO 'atual' MUDOU o comportamento"
	print("\nIDENTICO: CAMINHO 'atual' = main_base.py; fva_car.caminho nao foi importado")


if __name__ == '__main__':
	if '--cones' in sys.argv:
		identidade_cones()
		sys.exit()
	commit =sys.argv[1] if len(sys.argv) > 1 else 'c3c880f'
	antigo_src = subprocess.run(['git', 'show', f'{commit}:veiculo_real/main.py'], capture_output=True, cwd=REAL, check=True).stdout.decode('utf-8')
	antigo, novo = carrega(antigo_src, 'main_antigo'), carrega((REAL / 'main.py').read_text(encoding='utf-8'), 'main_disco')
	print(f"constantes da fita e do controle que MUDARAM entre {commit} e o disco:")
	mudou = [(c, getattr(antigo, c), getattr(novo, c)) for c in CONSTANTES if hasattr(antigo, c) and getattr(antigo, c) != getattr(novo, c)]
	for c, x, y in mudou:
		print(f"   {c}: {x} -> {y}")
	if not mudou:
		print('   nenhuma')
	do_disco = {c: getattr(novo, c) for c in ('BUSCA_ARCO', 'BUSCA_RE')}
	novo_src = (REAL / 'main.py').read_text(encoding='utf-8')

	def roda(src, nome, imagens, busca):
		# modulo NOVO a cada corrida: os filtros da lei de velocidade guardam estado fora do _estado
		m = carrega(src, nome)
		m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS = 'fita', False, False
		m.BUSCA_ARCO, m.BUSCA_RE = busca
		return corrida(m, imagens)

	for pasta, rotulo in (('20261029_194358', 'quadros de 10/11 (fita boa)'), ('20261029_215235', 'quadros de 12/11 (fita, zig-zag)')):
		imagens = quadros(pasta)
		print(f"\n{rotulo}: {len(imagens)} quadros reais, {3 * len(imagens)} ciclos de controle")
		a = roda(antigo_src, 'main_antigo', imagens, (False, False))
		compara('0. antigo x antigo (repetibilidade)', a, roda(antigo_src, 'main_antigo', imagens, (False, False)))
		compara('1. mesmas chaves (busca desligada)', a, roda(novo_src, 'main_disco', imagens, (False, False)))
		compara(f"2. disco (busca arco {do_disco['BUSCA_ARCO']}, re {do_disco['BUSCA_RE']})", a,
		        roda(novo_src, 'main_disco', imagens, (do_disco['BUSCA_ARCO'], do_disco['BUSCA_RE'])))
