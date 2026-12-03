# -*- coding: utf-8 -*-
"""Largada pelo ultrassom (regulamento FVA 2026/2, secoes 3.4 e 4.4; SPEC_LARGADA.md). Logica pura, sem hardware:
classifica() = uma leitura do sonar -> OBSTACULO | LIVRE | DESCONHECIDO;  passo() = ESPERA -> ARMADO -> LARGOU, com cronometros em TEMPO.
Verificacao: analise/verifica_largada.py (camadas 1, 2 e 3)."""
from collections import namedtuple

OBSTACULO, LIVRE, DESCONHECIDO = 'obstaculo', 'livre', 'desconhecido'
ESPERA, ARMADO, LARGOU = 0, 1, 2
NOMES = ('ESPERA', 'ARMADO', 'LARGOU')
STATUS = ('DETECTED', 'OUT_OF_RANGE', 'NO_ECHO', 'INCOMPLETE_ECHO', 'ECHO_STUCK_HIGH', 'BELOW_MIN_RANGE', 'STALE')   # codigo no sonar.csv = indice; INIT/outro = 7
SEM_ECO = ('NO_ECHO', 'INCOMPLETE_ECHO')   # nada a menos de ~5 m: espaco aberto
CONFIAVEIS = ('DETECTED', 'OUT_OF_RANGE') + SEM_ECO

Estado = namedtuple('Estado', 'fase t0')   # t0 = instante da 1a leitura da condicao em curso (None = nenhuma)
INICIO = Estado(ESPERA, None)


def codigo_status(status):
	return STATUS.index(status) if status in STATUS else 7


def classifica(d, valido, status, idade, d_obstaculo, folga, d_livre, idade_max):
	# a ordem importa: d/valido e status vem de duas chamadas ao driver (podem ser de tentativas vizinhas); qualquer mistura cai no lado seguro
	if idade > idade_max or status not in CONFIAVEIS:
		return DESCONHECIDO
	if valido and d <= d_obstaculo + folga:
		return OBSTACULO
	if (valido and d > d_livre) or (not valido and status in SEM_ECO):
		return LIVRE
	return DESCONHECIDO   # histerese entre as duas distancias


def passo(e, classe, t, t_arma, t_confirma):
	if e.fase == LARGOU:
		return e
	alvo, duracao = (OBSTACULO, t_arma) if e.fase == ESPERA else (LIVRE, t_confirma)
	if classe != alvo:
		return Estado(e.fase, None)                 # a condicao quebrou: o cronometro recomeca (ARMADO nao desarma)
	t0 = t if e.t0 is None else e.t0
	if t - t0 >= duracao - 1e-9:
		return Estado(e.fase + 1, None)
	return Estado(e.fase, t0)
