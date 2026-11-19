# -*- coding: utf-8 -*-
"""O controle da FITA mudou entre duas versoes do main.py?  Rodar de veiculo_real/analise:
    python compara_controle.py [commit_antigo]        (default c3c880f = ultimo commit antes dos cones)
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


def corrida(m, imagens, ciclos_por_quadro=3, dt=0.03):
	# visao -> direcao -> control_func, como o _laco_de_controle do main.py, com um carro de mentira (integrador simples)
	m._estado.clear()
	car = types.SimpleNamespace(t=0.0, dt=dt, v=0.0, a=0.0, u=0.0, st=0.0, vref=0.0, w=0.0, th=0.0, p=(0.0, 0.0), gear=None,
	                            v_filt=types.SimpleNamespace(n=20), atuador=types.SimpleNamespace(max_throttle=0.3, th_pwm=0.0, trim_throttle=0.0))
	car.set_u = lambda u: setattr(car, 'u', float(np.clip(u, -1, 1)))
	car.set_steer = lambda st: setattr(car, 'st', float(np.clip(st, -0.349, 0.349)))
	car.set_reverse = car.set_forward = lambda: None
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


if __name__ == '__main__':
	commit = sys.argv[1] if len(sys.argv) > 1 else 'c3c880f'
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
