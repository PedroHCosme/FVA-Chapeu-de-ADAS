# Prova 1 (SPEC_PROVA1.md): ramo do Y pela ordem das cores, decisao pelo ArUco e parada no ID 0. Logica pura (numpy).
# Cores: verde = limite esquerdo, vermelho = direito. O unico lugar com vermelho a ESQUERDA de verde e o divisor do Y.
# Verificacao: analise/verifica_prova1.py
import math

import numpy as np

DESARMADA, ARMADA, PARANDO, PARADO = 0, 1, 2, 3
NOMES = ('DESARMADA', 'ARMADA', 'PARANDO', 'PARADO')


def _perto(x, dx):
	# [i, j]: cones i e j a menos de dx na direcao da frente
	return np.abs(x[:, None] - x[None, :]) < dx


def invertidos(x, y, verde, dx):
	# (verde_div, verm_div): verde com vermelho a sua esquerda / vermelho com verde a sua direita, a menos de dx na frente
	x, y, verde = np.asarray(x, float), np.asarray(y, float), np.asarray(verde, bool)
	p = _perto(x, dx)
	esq = y[None, :] > y[:, None]   # [i, j]: j esta a esquerda de i
	dir_ = y[None, :] < y[:, None]
	verde_div = verde & (p & esq & ~verde[None, :]).any(axis=1)
	verm_div = ~verde & (p & dir_ & verde[None, :]).any(axis=1)
	return verde_div, verm_div


def gatilho(x, y, verde, dx, lat, meia):
	# o Y a frente (so cones do QUADRO): um par invertido (vermelho i a esquerda do verde j, a menos de dx na frente) DENTRO do corredor previsto:
	# lat = distancia de cada cone ao centro do corredor previsto [m]; os dois a menos de meia largura e um deles a menos de meia/2 (o divisor nasce no meio),
	# E com as fileiras de fora: um verde a esquerda do vermelho e um vermelho a direita do verde.
	# So o par invertido disparava em 13 de 18 corridas da bancada sem Y (03/12): um cone da outra cor por fora de uma fileira (outro trecho, falso) ou a
	# fileira de longe de uma curva fechada imitam o divisor. O corredor tira esses (ficam na borda ou fora) menos na ENTRADA de curva (a previsao e reta:
	# as fileiras da curva cruzam o centro previsto, 2 de 18); la falta a fileira de fora de um dos lados
	x, y, verde, lat = np.asarray(x, float), np.asarray(y, float), np.asarray(verde, bool), np.abs(np.asarray(lat, float))
	par = _perto(x, dx) & ~verde[:, None] & verde[None, :] & (y[:, None] > y[None, :])
	dentro = lat < meia
	par &= dentro[:, None] & dentro[None, :] & (np.minimum(lat[:, None], lat[None, :]) < meia / 2.0)
	if not par.any():
		return False
	verde_esq = (verde[None, :] & (y[None, :] > y[:, None])).any(axis=1)   # [i]: ha verde a esquerda de i
	verm_dir = (~verde[None, :] & (y[None, :] < y[:, None])).any(axis=1)   # [j]: ha vermelho a direita de j
	return bool((par & verde_esq[:, None] & verm_dir[None, :]).any())


def filtra_ramo(x, y, verde, ramo, dx):
	# mascara dos cones do ramo (1 esquerda, 2 direita). Sem par invertido: todos (reta e curvas ficam como estao)
	x, y, verde = np.asarray(x, float), np.asarray(y, float), np.asarray(verde, bool)
	vd, rd = invertidos(x, y, verde, dx)
	if not (vd.any() or rd.any()):
		return np.ones(len(x), bool)
	p = _perto(x, dx)
	if ramo == 1:   # sai o lado direito do divisor (verde com vermelho a esquerda) e a borda de fora do ramo direito (vermelho com um desses a esquerda)
		fora = ~verde & (p & (y[None, :] > y[:, None]) & vd[None, :]).any(axis=1)
		return ~vd & ~fora
	fora = verde & (p & (y[None, :] < y[:, None]) & rd[None, :]).any(axis=1)   # espelho
	return ~rd & ~fora


def decide(confirmados, quadros, padrao):
	# (ramo, origem): o confirmado; os dois confirmados -> o de mais quadros; nenhum -> o de mais quadros vistos; nada (ou empate) -> padrao
	c = [i for i in (1, 2) if i in confirmados]
	if len(c) == 1:
		return c[0], 'confirmado'
	pool, origem = (c, 'confirmado') if c else ([i for i in (1, 2) if quadros.get(i, 0) > 0], 'visto')
	if not pool:
		return padrao, 'padrao'
	q = {i: quadros.get(i, 0) for i in pool}
	melhor = [i for i in pool if q[i] == max(q.values())]
	return (melhor[0] if len(melhor) == 1 else padrao), origem


def passo_pare(fase, decidido, confirmado, d, d_pare, chegou=False):
	# DESARMADA -> ARMADA (ramo decidido) -> PARANDO (ID 0 do ramo confirmado) -> PARADO (d <= d_pare, ou chegou: imovel perto do ID 0).
	# Um passo por chamada; PARADO e absorvente
	if fase == DESARMADA:
		return ARMADA if decidido else DESARMADA
	if fase == ARMADA:
		return PARANDO if confirmado else ARMADA
	if fase == PARANDO and (chegou or (d is not None and d <= d_pare)):
		return PARADO
	return fase


def v_limite(d, d_pare, a_plan):
	# a camada suave do ADAS: a velocidade que para em d_pare desacelerando a_plan
	return math.sqrt(2.0 * a_plan * max(d - d_pare, 0.0))
