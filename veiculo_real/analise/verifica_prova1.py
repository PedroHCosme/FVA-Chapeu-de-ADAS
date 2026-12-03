# Verificacao da prova 1 (SPEC_PROVA1.md) em tres camadas, no lugar de TDD (nao ha ensaio no carro):
#   --camada 1  formal: cenas abstratas do Y contra rotulos (P1-P4), decide por enumeracao, maquina da parada (S1-S4)
#   --camada 2  dados reais (gatilho falso nos quadros reais, paradas reais x lei, ID 0 lateral)
#   --camada 3  simulacao (mundo Y, Monte Carlo)
#   --plantado filtro|decide|pare  sabota o modulo para mostrar que a camada 1 pega
# Rodar de veiculo_real/:  python analise/verifica_prova1.py --camada 1
import argparse
import importlib.util
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np

REAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# o modulo direto do arquivo: a pasta fva_car no sys.path quebra o carregador do main (analisa.carrega_main)
_spec = importlib.util.spec_from_file_location('prova1', REAL / 'fva_car' / 'prova1.py')
P1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P1)

C45 = math.cos(math.radians(45))
MEIA = 0.6        # meia largura do corredor
PASSO = 0.5       # entre cones de uma fileira
FOV = math.radians(32)


def plantar(qual):
	# sabotagens: cada uma tem de ser pega pela camada 1
	if qual == 'filtro':   # tira tambem o vermelho do divisor no ramo 1 (o limite DIREITO do ramo esquerdo)
		orig = P1.filtra_ramo

		def filtra(x, y, verde, ramo, dx):
			usa = orig(x, y, verde, ramo, dx)
			if ramo == 1:
				usa &= ~P1.invertidos(x, y, verde, dx)[1]
			return usa
		P1.filtra_ramo = filtra
	elif qual == 'decide':   # ignora o confirmado
		orig_d = P1.decide
		P1.decide = lambda confirmados, quadros, padrao: orig_d(set(), quadros, padrao)
	elif qual == 'gatilho':  # a regra de antes de 03/12: so o par invertido, sem olhar o corredor
		P1.gatilho = lambda x, y, verde, dx, lat, meia: bool(any(a.any() for a in P1.invertidos(x, y, verde, dx)))
	elif qual == 'pare':     # arma sem a decisao
		orig_p = P1.passo_pare
		P1.passo_pare = lambda fase, decidido, *resto: orig_p(fase, True, *resto)


########################################
# cenas abstratas
########################################
def cena_y(x_y):
	# cones (x, y, verde, rotulo) do Y com a boca em x_y. Rotulos: reta_v / reta_r (comuns aos dois ramos), fora_esq e div_verm (par ESQUERDO),
	# ponta, div_verde e fora_dir (par DIREITO). Ramos a 45 graus; o divisor e o encontro das bordas de dentro (ponta em x_y + 2*0,6*cos45)
	c = []
	for x in np.arange(0.5, x_y + 1e-9, PASSO):
		c += [(x, MEIA, True, 'reta_v'), (x, -MEIA, False, 'reta_r')]
	for k in range(1, 7):   # a fileira de fora ANTES da ponta (boca do Y) e o limite dos dois ramos: comum
		t = k * PASSO
		boca = t * C45 <= 2 * MEIA * C45
		c += [(x_y + t * C45, MEIA + t * C45, True, 'boca_esq' if boca else 'fora_esq'), (x_y + t * C45, -MEIA - t * C45, False, 'boca_dir' if boca else 'fora_dir')]
	c.append((x_y + 2 * MEIA * C45, 0.0, True, 'ponta'))
	for k in range(1, 6):
		s = MEIA + k * PASSO
		c += [(x_y + (s + MEIA) * C45, (s - MEIA) * C45, False, 'div_verm'), (x_y + (s + MEIA) * C45, -(s - MEIA) * C45, True, 'div_verde')]
	return c


DX_MIN = 0.6   # dx 0,4 perde a ponta com ruido de 5 cm no Y completo (2 de 32 cenas): os candidatos validos comecam em 0,6
DX_ESCOLHIDO = 0.6   # o DX_INVERSAO do main.py: P4 e P5 sao exigidos nele; nos outros dx viram informacao (0,9 tem gatilho falso em curva com cone solto)
PAR_ESQ, PAR_DIR, COMUM ={'fora_esq', 'div_verm'}, {'ponta', 'div_verde', 'fora_dir'}, {'reta_v', 'reta_r', 'boca_esq', 'boca_dir'}
FILEIRAS_Y = ('fora_esq', 'div_verm', 'div_verde', 'fora_dir')


def no_campo(c, x_max=4.5, fov=True):
	return [k for k in c if 0.3 < k[0] < x_max and (not fov or abs(math.atan2(k[1], k[0])) < FOV)]


def arrays(c):
	return (np.array([k[0] for k in c], float), np.array([k[1] for k in c], float), np.array([k[2] for k in c], bool), [k[3] for k in c])


def confere_ramo(c, ramo, dx):
	# (contaminacao, perdidos): cones do OUTRO par que ficaram (depois da ponta), cones do par certo ou da fileira externa da reta do lado do ramo que sairam
	x, y, verde, rot = arrays(c)
	usa = P1.filtra_ramo(x, y, verde, ramo, dx)
	certo, outro = (PAR_ESQ, PAR_DIR) if ramo == 1 else (PAR_DIR, PAR_ESQ)
	externa = ('reta_v', 'boca_esq') if ramo == 1 else ('reta_r', 'boca_dir')
	contaminacao = [rot[i] for i in range(len(c)) if usa[i] and rot[i] in outro]
	perdidos = [rot[i] for i in range(len(c)) if not usa[i] and (rot[i] in certo or rot[i] in externa)]
	return contaminacao, perdidos


def espelha(c):
	troca = {'reta_v': 'reta_r', 'reta_r': 'reta_v', 'fora_esq': 'fora_dir', 'fora_dir': 'fora_esq', 'div_verm': 'div_verde', 'div_verde': 'div_verm', 'ponta': 'ponta',
	         'boca_esq': 'boca_dir', 'boca_dir': 'boca_esq'}
	return [(x, -y, not v, troca[r]) for x, y, v, r in c]


def arco(R, sentido, fov=True):
	# corredor em arco de raio R (sentido +1 esquerda), cones a cada PASSO em cada fileira, ate 180 graus
	c = []
	for raio, verde in ((R - sentido * MEIA, True), (R + sentido * MEIA, False)):
		for s in np.arange(PASSO, math.pi * raio, PASSO):
			a = s / raio
			c.append((raio * math.sin(a), sentido * (R - raio * math.cos(a)), verde, 'arco'))
	return no_campo(c, x_max=6.0, fov=fov)


def lateral(x, y, geo, rng, sorteio):
	# distancia [m, + = esquerda] de cada cone ao centro do corredor PREVISTO: o verdadeiro (reta: y = 0; arco (R, sentido): raio R) com o erro da previsao do
	# carro (sorteio > 0: deslocamento N(0; 8 cm) e rumo N(0; 3 graus), o mesmo para a cena toda)
	lat = y if geo is None else geo[1] * (geo[0] - np.hypot(x, y - geo[1] * geo[0]))
	if sorteio:
		lat = lat + rng.normal(0, 0.08) + math.tan(math.radians(rng.normal(0, 3))) * x
	return lat


def camada1_filtro():
	falhas, limites, n = [], {}, 0
	rng = np.random.default_rng(0)
	for dx in (0.4, 0.6, 0.9):
		for x_y in (1.0, 2.0, 3.0, 4.0):
			for fov in (False, True):
				base = no_campo(cena_y(x_y), fov=fov)
				for presentes in itertools.product((True, False), repeat=4):
					cena0 = [k for k in base if k[3] not in FILEIRAS_Y or presentes[FILEIRAS_Y.index(k[3])]]
					tem_div = any(k[3] in ('div_verm', 'div_verde', 'ponta') for k in cena0)
					falsos = [None, ('verde_solto', 0.0), ('verde_solto', 0.3), ('verde_solto', -0.3), ('cor_trocada', None)]
					for falso in falsos:
						for sorteio in range(5):
							cena = [(x + rng.normal(0, 0.03) * (sorteio > 0), y + rng.normal(0, 0.03) * (sorteio > 0), v, r) for x, y, v, r in cena0]
							if falso and falso[0] == 'verde_solto':
								cena.append((1.0 + 0.5 * sorteio, falso[1], True, 'falso'))
							elif falso:
								i = int(rng.integers(len(cena)))
								x_, y_, v_, r_ = cena[i]
								cena[i] = (x_, y_, not v_, 'falso')
							for ramo in (1, 2):
								n += 1
								x, y, verde, rot = arrays(cena)
								vd, rd = P1.invertidos(x, y, verde, dx)
								# P1: sem divisor nem falso, nada dispara e nada sai
								if not tem_div and falso is None:
									if vd.any() or rd.any() or not P1.filtra_ramo(x, y, verde, ramo, dx).all():
										falhas.append(('P1', dx, x_y, fov, presentes, ramo))
									continue
								cont, perd = confere_ramo(cena, ramo, dx)
								completa = all(presentes) and falso is None and not fov
								if completa and (cont or perd) and dx < DX_MIN:   # candidato reprovado: informacao, nao falha da regra
									limites[(dx, 'Y completo falha (dx curto)')] = limites.get((dx, 'Y completo falha (dx curto)'), 0) + 1
								elif completa and (cont or perd):
									falhas.append(('P2' if ramo == 1 else 'P3', dx, x_y, presentes, sorteio, cont, perd))
								elif cont or perd:
									chave = (dx, 'falso ' + falso[0] if falso else ('campo' if fov else 'oclusao'))
									limites[chave] = limites.get(chave, 0) + 1
								limites[(dx, 'total')] = limites.get((dx, 'total'), 0) + 1
	# P4: reta e arcos sem Y nunca disparam o gatilho, que olha SO os cones do quadro (campo de visao). Arcos R 1,0-5,0 limpos e com ruido de 5 cm e 20% dos
	# cones faltando (a bancada de 03/12 disparava em 13 de 18 corridas sem Y: fileira de longe da curva aparece do outro lado da de perto).
	# No mapa (sem campo) a perna de volta de uma curva de 180 graus tem as cores invertidas para o carro: conta como informacao (o gatilho nao usa o mapa)
	for dx in (0.4, 0.6, 0.9):
		for fov in (True, False):
			cenas = [(no_campo([k for k in cena_y(9.0) if k[3] in COMUM], fov=fov), None)] + [(arco(R, s, fov), (R, s)) for R in (1.0, 1.5, 2.0, 2.5, 5.0) for s in (1, -1)]
			for cena0, geo in cenas:
				for sorteio in range(30):
					cena = [(x + rng.normal(0, 0.05), y + rng.normal(0, 0.05), v, r) for x, y, v, r in cena0 if rng.random() > 0.2] if sorteio else cena0
					if sorteio >= 10 and len({k[2] for k in cena0}) == 2:   # um cone da OUTRA cor 0,1-1,5 m por fora de uma fileira (outro trecho da pista ou falso): o padrao dos disparos da bancada
						xc, yc, vc, _ = cena0[int(rng.integers(len(cena0)))]
						xo, yo = min(((x, y) for x, y, v, _ in cena0 if v != vc), key=lambda q: math.hypot(q[0] - xc, q[1] - yc))
						u = np.array([xc - xo, yc - yo]) / max(math.hypot(xc - xo, yc - yo), 1e-9)   # para fora do corredor, do outro lado da fileira
						ext = rng.uniform(0.1, 1.5)
						cena.append((xc + ext * u[0], yc + ext * u[1], not vc, 'solto'))
						cena = no_campo(cena, x_max=6.0, fov=fov)
					x, y, verde, _ = arrays(cena)
					for prev in ((geo, None) if geo else (None,)):   # arco: com a previsao certa e com a previsao RETA (entrada de curva: CURVA_PRIOR_ZERO)
						n += 1
						lat = lateral(x, y, prev, rng, sorteio)
						if P1.gatilho(x, y, verde, dx, lat, MEIA) and fov and dx != DX_ESCOLHIDO:   # candidato reprovado: informacao
							limites[(dx, 'gatilho falso na curva/solto')] = limites.get((dx, 'gatilho falso na curva/solto'), 0) + 1
						elif P1.gatilho(x, y, verde, dx, lat, MEIA) and fov and geo and prev is None:   # o main usa a curvatura medida (k_frente): reta so se ela falhar
							limites[(dx, 'curva com previsao reta e cone solto')] = limites.get((dx, 'curva com previsao reta e cone solto'), 0) + 1
						elif P1.gatilho(x, y, verde, dx, lat, MEIA) and fov:
							falhas.append(('P4', dx, len(cena), sorteio))
						elif P1.gatilho(x, y, verde, dx, lat, MEIA):
							limites[(dx, 'mapa: curva de 180 graus dispara')] = limites.get((dx, 'mapa: curva de 180 graus dispara'), 0) + 1
	return falhas, limites, n


def camada1_gatilho():
	# P5: no Y completo (as quatro fileiras do divisor, sem falso) com a boca a 1 m, o gatilho dispara com qualquer erro sorteado da previsao (a 2-4 m
	# um quadro pode nao disparar: o erro de rumo pesa x*tan; e informacao, o carro decide num quadro mais perto). Nas incompletas: informacao
	falhas, perde, n = [], {}, 0
	rng = np.random.default_rng(1)
	for dx in (DX_ESCOLHIDO,):
		for x_y in (1.0, 2.0, 3.0, 4.0):
			for fov in (False, True):
				base = no_campo(cena_y(x_y), fov=fov)
				for presentes in itertools.product((True, False), repeat=4):
					for sorteio in range(5):
						cena = [(x + rng.normal(0, 0.03) * (sorteio > 0), y + rng.normal(0, 0.03) * (sorteio > 0), v, r) for x, y, v, r in base
						        if r not in FILEIRAS_Y or presentes[FILEIRAS_Y.index(r)]]
						x, y, verde, _ = arrays(cena)
						vd, rd = P1.invertidos(x, y, verde, dx)
						if not (vd.any() or rd.any()):
							continue
						n += 1
						if P1.gatilho(x, y, verde, dx, lateral(x, y, None, rng, sorteio), MEIA):
							continue
						if all(presentes) and x_y == 1.0:
							falhas.append(('P5', dx, x_y, fov, sorteio))
						else:
							chave = f"{'completo' if all(presentes) else 'incompleto'} a {x_y:.0f} m"
							perde[chave] = perde.get(chave, 0) + 1
	return falhas, perde, n


def oraculo_decide(conf, quadros, padrao):
	c = sorted(i for i in (1, 2) if i in conf)
	if len(c) == 1:
		return c[0], 'confirmado'
	pool, origem = (c, 'confirmado') if len(c) == 2 else ([i for i in (1, 2) if quadros.get(i, 0) > 0], 'visto')
	if not pool:
		return padrao, 'padrao'
	q = {i: quadros.get(i, 0) for i in pool}
	melhor = max(q.values())
	quem = [i for i in pool if q[i] == melhor]
	return (quem[0] if len(quem) == 1 else padrao), origem


def camada1_decide():
	falhas, n = [], 0
	for conf in ({}, {1}, {2}, {1, 2}):
		for q1, q2 in itertools.product(range(4), repeat=2):
			for padrao in (1, 2):
				n += 1
				qd = {1: q1, 2: q2}
				if P1.decide(set(conf), qd, padrao) != oraculo_decide(set(conf), qd, padrao):
					falhas.append((conf, qd, padrao, P1.decide(set(conf), qd, padrao), oraculo_decide(set(conf), qd, padrao)))
	return falhas, n


EVENTOS = ('nada', 'decidiu', 'aceito_longe', 'aceito_perto', 'rejeitado')
D_EVENTO = {'aceito_longe': 2.0, 'aceito_perto': 0.3}
D_PARE = 0.45


def camada1_pare(prof=8):
	falhas, n = [], 0
	for N in (1, 2, 3):
		for seq in itertools.product(EVENTOS, repeat=prof):
			n += 1
			fase, decidido, aceitos, d, hist = P1.DESARMADA, False, 0, None, []
			for ev in seq:
				decidido |= ev == 'decidiu'
				if ev.startswith('aceito') and decidido:   # o main so alimenta o ID 0 depois da decisao
					aceitos += 1
					d = D_EVENTO[ev]
				ant = fase
				fase = P1.passo_pare(fase, decidido, aceitos >= N, d, D_PARE)
				hist.append(fase)
				if not decidido and fase != P1.DESARMADA:
					falhas.append(('S1', N, seq))
					break
				if ant == P1.PARADO and fase != P1.PARADO:
					falhas.append(('S2', N, seq))
					break
				if fase == P1.PARADO and ant not in (P1.PARANDO, P1.PARADO):
					falhas.append(('S3', N, seq))
					break
			if len(falhas) > 5:
				break
	# S4: v_limite nao cresce quando d diminui e e 0 ate d_pare
	ds = np.linspace(0.0, 5.0, 501)
	v = [P1.v_limite(d, D_PARE, 0.3) for d in ds]
	if any(b < a - 1e-12 for a, b in zip(v, v[1:])) or any(vi != 0.0 for d, vi in zip(ds, v) if d <= D_PARE):
		falhas.append(('S4',))
	return falhas, n


def camada1():
	t0 = time.time()
	ff, lim, nf = camada1_filtro()
	print(f'filtra_ramo: {nf} cenas (Y com 16 oclusoes x 4 distancias x campo/mapa x 5 falsos x 5 ruidos x dx 0,4/0,6/0,9 x 2 ramos; reta e arcos R 1,5-5): '
	      f'{len(ff)} contraexemplos')
	for f in ff[:6]:
		print('  ', f)
	print('  LIMITES DA REGRA (cenas incompletas em que o ramo fica contaminado ou perde cone do par certo), por dx:')
	for dx in (0.4, 0.6, 0.9):
		tot = lim.get((dx, 'total'), 1)
		print(f'    dx {dx}: ' + ', '.join(f'{k[1]} {v} ({100 * v / tot:.0f}%)' for k, v in sorted(lim.items()) if k[0] == dx and k[1] != 'total') + f'  de {tot}')
	fg, perde, ng = camada1_gatilho()
	print(f'gatilho (dx {DX_ESCOLHIDO}): {ng} cenas do Y com par invertido no quadro: {len(fg)} contraexemplos (Y completo com a boca a 1 m sem disparo)', fg[:3],
	      '| quadros sem disparo (decide num mais perto):', dict(sorted(perde.items())))
	fd, nd = camada1_decide()
	print(f'decide: {nd} combinacoes, {len(fd)} contraexemplos', fd[:3])
	fp, np_ = camada1_pare()
	print(f'parada: {np_} sequencias (5 eventos, 8 passos, N 1-3) + S4: {len(fp)} contraexemplos', fp[:3])
	total = len(ff) + len(fg) + len(fd) + len(fp)
	print(f'CAMADA 1: {"OK" if total == 0 else f"FALHOU ({total})"} em {time.time() - t0:.0f} s')
	return total


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--camada', type=int, required=True)
	ap.add_argument('--plantado', choices=('filtro', 'decide', 'pare', 'gatilho'))
	a = ap.parse_args()
	if a.plantado:
		plantar(a.plantado)
	if a.camada == 1:
		sys.exit(1 if camada1() else 0)
