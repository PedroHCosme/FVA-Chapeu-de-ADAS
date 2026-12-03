# ArUco das provas (DICT_5X5_100, IDs 0-4): deteccao (OpenCV, so em detector/detecta), medida (camera pinhole do main.py) e votacao (pura).
# SPEC_ARUCO.md; verificacao em analise/verifica_aruco.py
import math
from collections import deque

import numpy as np


def detector():
	import cv2
	dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
	if hasattr(cv2.aruco, 'ArucoDetector'):
		return cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters())
	return (dic, cv2.aruco.DetectorParameters_create())   # API antiga (OpenCV < 4.7), como no camera.py do professor


def detecta(det, img, ids_validos):
	# [(id, cantos 4x2 em pixels)] so dos IDs validos
	import cv2
	cinza = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	if isinstance(det, tuple):
		cantos, ids, _ = cv2.aruco.detectMarkers(cinza, det[0], parameters=det[1])
	else:
		cantos, ids, _ = det.detectMarkers(cinza)
	if ids is None:
		return []
	return [(int(i), c.reshape(4, 2)) for c, i in zip(cantos, ids.ravel()) if int(i) in ids_validos]


def camera(resolucao, fov_graus, linha_horizonte, guinada_graus):
	# os mesmos eixos do main.homografia_pinhole: inclinacao pela linha do horizonte, guinada + = esquerda.
	# (f, cx0, cy0, eixo optico, direita da imagem, baixo da imagem), vetores no referencial do carro (x frente, y esquerda, z cima)
	largura, altura = resolucao
	f = (largura / 2.0) / math.tan(math.radians(fov_graus) / 2.0)
	inc = math.atan((altura / 2.0 - linha_horizonte) / f)
	b = math.radians(guinada_graus)
	gira = np.array([[math.cos(b), -math.sin(b), 0.0], [math.sin(b), math.cos(b), 0.0], [0.0, 0.0, 1.0]])
	eixo = gira @ np.array([math.cos(inc), 0.0, -math.sin(inc)])
	direita = gira @ np.array([0.0, -1.0, 0.0])
	baixo = gira @ np.array([-math.sin(inc), 0.0, -math.cos(inc)])
	return f, largura / 2.0, altura / 2.0, eixo, direita, baixo


def raio(cam, u, v):
	# direcao (unitaria) do pixel (u, v) saindo da lente
	f, cx0, cy0, eixo, direita, baixo = cam
	r = eixo + (u - cx0) / f * direita + (v - cy0) / f * baixo
	return r / np.linalg.norm(r)


def mede(cantos, cam, lado_m, x_camera):
	# (d [m], rumo [rad, + = esquerda], lado_px) do centro do marcador no referencial do eixo dianteiro.
	# Distancia pelo ANGULO que cada lado ocupa visto da lente, nao pelos pixels (que esticam fora do centro e com a camera inclinada: ate 21% de erro).
	# Cada lado da a distancia ao seu meio, L/2 / tan(alfa/2); a media dos dois lados opostos cancela o marcador girado (um lado chega perto, o outro
	# afasta) e o par que fica e o MENOS encurtado (o de menor distancia: inclinar o marcador so encurta um eixo). Do meio dos lados ao centro: -(L/2)^2.
	# Sem a altura da camera: o raio basta
	r = [raio(cam, u, v) for u, v in cantos]
	meio = [lado_m / 2.0 / math.tan(math.acos(min(1.0, float(r[k] @ r[(k + 1) % 4]))) / 2.0) for k in range(4)]
	par = min((meio[0] + meio[2]) / 2.0, (meio[1] + meio[3]) / 2.0)
	rho = math.sqrt(max(par * par - (lado_m / 2.0) ** 2, 1e-6))   # da lente ao centro
	c = r[0] + r[1] + r[2] + r[3]
	c = c / np.linalg.norm(c)
	x, y = x_camera + rho * c[0], rho * c[1]
	lado_px = max(math.dist(cantos[k], cantos[(k + 1) % 4]) for k in range(4))
	return math.hypot(x, y), math.atan2(y, x), lado_px


class Votacao:
	# por ID: tempos dos quadros com ele na janela; confirmado (pegajoso) com >= n quadros em [t - janela, t]. IDs independentes
	def __init__(self, n, janela, ids_validos):
		self.n, self.janela, self.ids = n, janela, set(ids_validos)
		self.tempos, self.ultimo, self.total, self.t_conf = {}, {}, {}, {}

	def atualiza(self, t, deteccoes):
		# deteccoes = [(id, (d, rumo, lado_px))]; devolve os IDs confirmados NESTE quadro. Duas do mesmo ID no quadro contam uma (a de maior lado mede)
		melhor = {}
		for i, med in deteccoes:
			if i in self.ids and (i not in melhor or med[2] > melhor[i][2]):
				melhor[i] = med
		novos = []
		for i, med in melhor.items():
			q = self.tempos.setdefault(i, deque())
			q.append(t)
			while t - q[0] > self.janela + 1e-9:
				q.popleft()
			self.ultimo[i], self.total[i] = (t, *med), self.total.get(i, 0) + 1
			if i not in self.t_conf and len(q) >= self.n:
				self.t_conf[i] = t
				novos.append(i)
		return novos

	def confirmado(self, i):
		return i in self.t_conf

	@property
	def conflito(self):
		# dois IDs de direcao (1-4) confirmados
		return sum(1 for i in self.t_conf if 1 <= i <= 4) >= 2

	def resumo(self):
		# id -> (t, d, rumo, lado_px, quadros com ele, confirmado)
		return {i: (*u, self.total[i], i in self.t_conf) for i, u in self.ultimo.items()}
