# -*- coding: utf-8 -*-
"""Mundo sintetico de cones para os scripts de analise (cones_reais, figuras_cones, leitura_estatica, plota_cones, sim_curva_mapa, testa_bev).
Cones (triangulos verde a esquerda, vermelho a direita) de 17 cm, corredor de 1,2 m, um cone a cada 0,5 m, vistos pela camera pinhole
de geometria conhecida (a mesma do testa_stanley.py). Os testes (leitura estatica e malha fechada sinteticas) foram removidos em 03/12:
a validacao e a bancada (bancada_curvas) e o replay das corridas reais."""
import numpy as np
import testa_stanley as T

T.ALT, T.XC = 0.255, 0.175
T.GX, T.GY, T.CHAO = T.chao_dos_pixels()
ALTURA_CONE, LARGURA_CONE, LARGURA_CORREDOR, PASSO = 0.17, 0.12, 1.2, 0.5
BGR_VERDE, BGR_VERMELHO, BGR_PAREDE = (85, 105, 30), (45, 45, 140), (215, 215, 210)


def corredor_reto(comprimento=30.0, x0=-1.0):
	xs = np.arange(x0, comprimento, PASSO)
	return [('verde', x, LARGURA_CORREDOR / 2) for x in xs] + [('vermelho', x, -LARGURA_CORREDOR / 2) for x in xs]


def corredor_em_curva(R=4.0, x_reta=3.0, angulo_max=np.pi):
	# reta ate x = x_reta; depois arco para a esquerda, centro em (x_reta, R). Fileira esquerda no raio R - meia largura
	cones = [(c, x, y) for c, x, y in corredor_reto(x_reta, -1.0)]
	meia = LARGURA_CORREDOR / 2
	for cor, raio in (('verde', R - meia), ('vermelho', R + meia)):
		for s in np.arange(PASSO * np.sqrt(R / raio), angulo_max * raio, PASSO):
			ang = s / raio
			cones.append((cor, x_reta + raio * np.sin(ang), R - raio * np.cos(ang)))
	return cones


def renderiza(cones, xf, yf, th, rng=None):
	# imagem BGR do eixo dianteiro (xf, yf, th): parede acima do horizonte, piso com ruido, cones do longe para o perto
	img = np.repeat(T.PISO[..., :1], 3, axis=2).astype(float)   # piso neutro (o ruido do PISO e independente por canal: vira cor)
	img[:T.LH] = BGR_PAREDE
	vistos = []
	for cor, X, Y in cones:
		dx, dy = np.cos(th) * (X - xf) + np.sin(th) * (Y - yf), -np.sin(th) * (X - xf) + np.cos(th) * (Y - yf)
		if dx < 0.3 or dx > 12:
			continue
		p = np.array([dx - T.XC, dy, -T.ALT])
		profundidade = p @ T.Z_C
		u, v = T.W / 2 + T.F * (p @ T.X_C) / profundidade, T.H / 2 + T.F * (p @ T.Y_C) / profundidade
		vistos.append((profundidade, cor, u, v))
	for profundidade, cor, u, v in sorted(vistos, reverse=True):
		alt, larg = T.F * ALTURA_CONE / profundidade, T.F * LARGURA_CONE / profundidade
		for linha in range(int(max(v - alt, 0)), int(min(v, T.H - 1)) + 1):
			meia = larg / 2 * (linha - (v - alt)) / alt
			esq, dir = max(int(u - meia), 0), min(int(u + meia) + 1, T.W)   # sem isto um cone fora do campo a esquerda vira fatia negativa
			if dir > esq:
				img[linha, esq:dir] = BGR_VERDE if cor == 'verde' else BGR_VERMELHO
	ruido = (rng or np.random.default_rng(0)).normal(0, 2, img.shape[:2])
	return np.clip(img + ruido[..., None], 0, 255).astype(np.uint8)


def carrega():
	m = T.carrega()
	m.GUIA = 'cones'
	m.K_STANLEY, m.K_SOFT, m.TAXA_RAMPA_V, m.V_CURVA, m.V_GUARDA = 2.33, 0.2, 0.9, 1.0, 1.6
	m.ADAS_ON, m.GRAVA_QUADROS, m.BUSCA_ARCO, m.BUSCA_RE = False, False, False, False
	m.MAPA_CONES, m.SUPERVISOR, m.FILTRO_EKF = False, 'nitido', False   # estes testes sao do quadro sozinho com o supervisor nitido, qualquer que seja a chave no disco
	m._estado.clear()
	return m
