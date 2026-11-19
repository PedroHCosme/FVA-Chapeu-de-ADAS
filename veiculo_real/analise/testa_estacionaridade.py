# -*- coding: utf-8 -*-
"""Teste de estacionaridade: o cone e fixo no mundo. Leva os cones do quadro A para o quadro B com a pose integrada (odometro + uma fonte de rotacao)
e mede a distancia ate o cone mais proximo da mesma cor em B. A fonte de rotacao certa deixa os cones no mesmo lugar.
Fontes comparadas: sem rotacao (controle: mostra que o teste enxerga), giroscopio (viés tirado parado), modelo cinematico (st comandado),
modelo atrasado e com ganho. Varre tambem a ESCALA da rotacao (s = 1: giro certo; s ~ 0,85: o giro mede a mais e o modelo estava certo)
e o desvio de tempo entre o carimbo do quadro e o car.t.
Rodar de veiculo_real/analise:  python testa_estacionaridade.py 234708 234823 235020 235132 235321   (sufixos das pastas 20261029_AAAAAA)
Usa os quadros de 2 Hz (quadros/*.png); o cache dos cones fica em rotulos/estac_<corrida>.pkl."""
import os
import pickle
import sys

import numpy as np

import compara_controle as C

AQUI = os.path.dirname(os.path.abspath(__file__))
L_CARRO = 0.36
X_MIN, X_MAX = 0.4, 3.0      # m -- cone mais perto/longe que isto tem o pe cortado ou o erro de 1 px grande demais
ATRASO, GANHO = 0.27, 0.85   # do giro_vs_odo (modelo atrasado)
RAIO = 0.5                   # m -- casamento so se o cone mais proximo estiver a menos disto


def cones_da_corrida(m, pasta, lateral):
	cache = os.path.join(AQUI, 'rotulos', f'estac_{pasta.name}.pkl')
	if os.path.exists(cache):
		return pickle.load(open(cache, 'rb'))
	quadros = []
	for nome in sorted(os.listdir(pasta / 'quadros')):
		t = float(nome[7:-4])
		img = C.carrega_bgr(str(pasta / 'quadros' / nome))
		lh = float(lateral['horizonte'][int(np.argmin(np.abs(lateral['t'] - t)))])
		m.LINHA_HORIZONTE = lh
		m.H_CHAO = m.homografia_pinhole()
		cones = [c for c in m.detecta_cones(img) if c['u0'] > 1 and c['u0'] + c['largura'] < img.shape[1] - 1 and c['v_pe'] < m.CONE_LINHAS[1] - 5]
		x, y, verde = m._cones_no_chao(cones)
		bom = (x > X_MIN) & (x < X_MAX)
		quadros.append((t, x[bom], y[bom], verde[bom]))
	pickle.dump(quadros, open(cache, 'wb'))
	return quadros


def pose(t, v, w, escala, desvio=0.0):
	# theta(t), posicao do eixo dianteiro (x, y) integradas de w e v; desvio [s] desloca o instante dos quadros
	dt = np.diff(t, prepend=t[0])
	th = escala * np.cumsum(w * dt)
	xr, yr = np.cumsum(v * np.cos(th) * dt), np.cumsum(v * np.sin(th) * dt)
	xf, yf = xr + L_CARRO * np.cos(th), yr + L_CARRO * np.sin(th)
	return lambda tq: (np.interp(tq + desvio, t, th), np.interp(tq + desvio, t, xf), np.interp(tq + desvio, t, yf))


def residuos(quadros, passo, pose_de, rot_min=0.0):
	# distancias [m] dos cones de A levados a B ate o mais proximo da mesma cor em B, para quadros a `passo` indices
	res = []
	for a in range(len(quadros) - passo):
		ta, xa, ya, va = quadros[a]
		tb, xb, yb, vb = quadros[a + passo]
		if len(xa) < 2 or len(xb) < 2 or tb - ta > 1.6:
			continue
		tha, fxa, fya = pose_de(ta)
		thb, fxb, fyb = pose_de(tb)
		if abs(thb - tha) < rot_min:   # so pares em que o carro girou: sao os que testam a rotacao
			continue
		wx, wy = fxa + np.cos(tha) * xa - np.sin(tha) * ya, fya + np.sin(tha) * xa + np.cos(tha) * ya
		dx, dy = wx - fxb, wy - fyb
		px, py = np.cos(thb) * dx + np.sin(thb) * dy, -np.sin(thb) * dx + np.cos(thb) * dy
		for i in range(len(px)):
			mesma = vb == va[i]
			if not mesma.any():
				continue
			d = np.hypot(xb[mesma] - px[i], yb[mesma] - py[i]).min()
			if d < RAIO:
				res.append(d)
	return np.array(res)


def resume(res):
	return f'{len(res):4d} casados, mediana {100 * np.median(res):4.1f} cm, <15 cm: {100 * np.mean(res < 0.15):3.0f}%'


if __name__ == '__main__':
	m = C.carrega((C.REAL / 'main.py').read_text(encoding='utf-8'), 'm')
	m.GUIA = 'cones'
	tudo = {}
	for sufixo in sys.argv[1:]:
		pasta = C.ROXO / f'20261029_{sufixo}'
		lat = np.genfromtxt(pasta / 'lateral.csv', delimiter=',', names=True)
		car = np.genfromtxt(pasta / 'car.csv', delimiter=',', names=True)
		quadros = cones_da_corrida(m, pasta, lat)
		t, v = car['t'], np.maximum(car['v'], 0.0)
		par = (np.abs(car['v']) < 0.02) & np.isfinite(car['w_imu'])
		wg = car['w_imu'] - np.median(car['w_imu'][par])
		wm = car['w_model']
		k = int(round(ATRASO / np.median(np.diff(t))))
		wma = np.r_[np.zeros(k), wm[:len(wm) - k]] * GANHO
		fontes = {'sem rotacao': 0 * wg, 'giroscopio': wg, 'modelo (st)': wm, 'modelo atrasado x0,85': wma}
		print(f'\n{sufixo}: {len(quadros)} quadros, {np.mean([len(q[1]) for q in quadros]):.1f} cones por quadro (x entre {X_MIN} e {X_MAX} m)')
		for passo in (1, 2):
			for nome, w in fontes.items():
				r = residuos(quadros, passo, pose(t, v, w, 1.0))
				print(f'  quadros a {passo * 0.5:.1f} s | {nome:22s} | {resume(r)}')
				tudo.setdefault((passo, nome), []).append(r)
		for nome in ('giroscopio',):
			for s in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
				tudo.setdefault(('escala', s), []).append(residuos(quadros, 1, pose(t, v, wg, s)))
			for d in (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
				tudo.setdefault(('desvio', d), []).append(residuos(quadros, 1, pose(t, v, wg, 1.0, d)))
				tudo.setdefault(('desvio, so giro > 3 graus', d), []).append(residuos(quadros, 1, pose(t, v, wg, 1.0, d), np.radians(3.0)))
			for s in (0.7, 0.85, 1.0, 1.15):
				tudo.setdefault(('escala, so giro > 3 graus, desvio -0.3', s), []).append(residuos(quadros, 1, pose(t, v, wg, s, -0.3), np.radians(3.0)))
	print('\n=== TODAS AS CORRIDAS JUNTAS ===')
	for chave, lista in tudo.items():
		r = np.concatenate(lista)
		print(f'  {str(chave):42s} | {resume(r)}')
