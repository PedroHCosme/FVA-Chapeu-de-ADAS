# Verificacao da leitura do ArUco (SPEC_ARUCO.md) em tres camadas, no lugar de TDD (nao ha ensaio no carro):
#   --camada 1  formal: enumeracao da Votacao contra um oraculo pelo historico (V1-V5) + grade densa do mede contra a camera do main.py
#   --camada 2  videos reais (tamanho impresso, deteccao, IDs errados, latencia, custo)
#   --camada 3  simulacao (marcador sintetico, Monte Carlo da aproximacao, corrida integrada)
#   --plantado votacao|mede  sabota o modulo para mostrar que a camada 1 pega
# Rodar de veiculo_real/:  python analise/verifica_aruco.py --camada 1
import argparse
import copy
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

REAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# o modulo direto do arquivo: a pasta fva_car no sys.path quebra o carregador do main (analisa.carrega_main)
_spec = importlib.util.spec_from_file_location('aruco', REAL / 'fva_car' / 'aruco.py')
AR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AR)

PLANTADO = None


def votacao(n, janela, ids):
	if PLANTADO == 'votacao':   # sabotagem: confirma com um quadro a menos
		return AR.Votacao(max(n - 1, 1), janela, ids)
	return AR.Votacao(n, janela, ids)


def mede(cantos, cam, lado, xc):
	if PLANTADO == 'mede':   # sabotagem: lado angular MEDIO em vez do maior
		r = [AR.raio(cam, u, v) for u, v in cantos]
		alfa = np.mean([math.acos(min(1.0, float(r[k] @ r[(k + 1) % 4]))) for k in range(4)])
		c = sum(r)
		c = c / np.linalg.norm(c)
		rho = lado / (2 * math.tan(alfa / 2))
		x, y = xc + rho * c[0], rho * c[1]
		return math.hypot(x, y), math.atan2(y, x), 0.0
	return AR.mede(cantos, cam, lado, xc)


########################################
# camada 1a: Votacao por enumeracao
########################################
SIMB = [(), (0,), (1,), (2,), (1, 2), (7,)]
IDS = (0, 1, 2, 3, 4)
DT = 0.1


def oraculo_quadro(hist, n, janela, conf):
	# confirmados depois do ultimo quadro de hist, pelo historico (independente do codigo): ID valido com >= n quadros em [t - janela, t]
	t, ids = hist[-1]
	conf = set(conf)
	for i in set(ids) & set(IDS):
		if sum(1 for tj, idj in hist if t - tj <= janela + 1e-9 and i in idj) >= n:
			conf.add(i)
	return conf


def enumera(n, k, prof):
	janela = (k - 1) * DT   # k quadros dentro da janela
	falhas, nos = [], 0
	med = (1.0, 0.0, 10.0)

	def dfs(v, hist, conf):
		nonlocal nos
		if len(hist) == prof:
			return
		for s in SIMB:
			nos += 1
			t = len(hist) * DT
			v2 = copy.deepcopy(v)
			v2.atualiza(t, [(i, med) for i in s])
			h2 = hist + [(t, s)]
			c2 = oraculo_quadro(h2, n, janela, conf)
			est = {i for i in IDS + (7,) if v2.confirmado(i)}
			nomes = set(v2.resumo())
			erro = None
			if est != c2:
				erro = f'V1 confirmados {sorted(est)} != oraculo {sorted(c2)}'
			elif not conf <= est:
				erro = 'V2 confirmado voltou atras'
			elif 7 in nomes:
				erro = 'V3 id invalido no estado'
			elif v2.conflito != (len(est & {1, 2, 3, 4}) >= 2):
				erro = f'V4 conflito {v2.conflito} com {sorted(est)}'
			if erro:
				falhas.append((n, k, [x[1] for x in h2], erro))
				if len(falhas) > 3:
					return
				continue
			dfs(v2, h2, c2)

	dfs(votacao(n, janela, IDS), [], set())
	return falhas, nos


def independencia(prof):
	# V5 direto: a confirmacao de cada ID com a sequencia completa == com os outros IDs apagados
	import itertools
	falhas = 0
	med = (1.0, 0.0, 10.0)
	for n in (1, 2, 3):
		for seq in itertools.product(SIMB, repeat=prof):
			cheia = votacao(n, 2 * DT, IDS)
			for j, s in enumerate(seq):
				cheia.atualiza(j * DT, [(i, med) for i in s])
			for alvo in (0, 1, 2):
				so = votacao(n, 2 * DT, IDS)
				for j, s in enumerate(seq):
					so.atualiza(j * DT, [(i, med) for i in s if i == alvo])
				if cheia.confirmado(alvo) != so.confirmado(alvo) or cheia.t_conf.get(alvo) != so.t_conf.get(alvo):
					falhas += 1
	return falhas


def bordas_votacao():
	# duas deteccoes do mesmo ID no quadro contam UMA vez e a de maior lado manda na medida
	v = votacao(2, 1.0, IDS)
	v.atualiza(0.0, [(1, (2.0, 0.1, 10.0)), (1, (1.0, 0.2, 20.0))])
	ok = not v.confirmado(1) and v.total[1] == 1 and v.resumo()[1][1:4] == (1.0, 0.2, 20.0)
	return [] if ok else ['duas deteccoes do mesmo ID no quadro']


########################################
# camada 1b: mede contra a camera do main.py
########################################
def carrega_main():
	import analisa
	m = analisa.carrega_main()
	m.LARGADA_SONAR = m.ARUCO = False
	m.PROVA = 0
	return m


def projetor(m, guinada=None):
	# a MESMA conta do main.homografia_pinhole, para pontos 3D (x frente, y esquerda, z cima) no referencial do eixo dianteiro
	W, H = m.RESOLUCAO
	f = (W / 2.0) / np.tan(np.deg2rad(m.FOV_HORIZONTAL) / 2.0)
	inc = np.arctan((H / 2.0 - m.LINHA_HORIZONTE) / f)
	b = np.deg2rad(m.GUINADA_CAMERA if guinada is None else guinada)
	g = np.array([[np.cos(b), -np.sin(b), 0.0], [np.sin(b), np.cos(b), 0.0], [0.0, 0.0, 1.0]])
	eixo = g @ np.array([np.cos(inc), 0.0, -np.sin(inc)])
	dire = g @ np.array([0.0, -1.0, 0.0])
	baixo = g @ np.array([-np.sin(inc), 0.0, -np.cos(inc)])

	def proj(P):
		Q = np.asarray(P, float) - np.array([m.X_CAMERA, 0.0, m.ALTURA_CAMERA])
		z = Q @ eixo
		if z < 0.05:   # atras da lente
			return np.array([np.nan, np.nan])
		return np.array([W / 2.0 + f * (Q @ dire) / z, H / 2.0 + f * (Q @ baixo) / z])
	return proj


def quadrado(c, L, normal, giro=0.0):
	# 4 cantos 3D de um quadrado de lado L centrado em c, com a normal dada, girado `giro` rad no proprio plano
	n = np.asarray(normal, float)
	n = n / np.linalg.norm(n)
	a = np.cross([0.0, 0.0, 1.0], n)
	if np.linalg.norm(a) < 1e-9:
		a = np.array([0.0, 1.0, 0.0])
	a = a / np.linalg.norm(a)
	b = np.cross(n, a)
	a, b = a * np.cos(giro) + b * np.sin(giro), -a * np.sin(giro) + b * np.cos(giro)
	return [c + (s * a + t * b) * L / 2 for s, t in ((-1, 1), (1, 1), (1, -1), (-1, -1))]


def camada1_mede(m):
	L, falhas = 0.15, []
	W, H = m.RESOLUCAO
	cam = AR.camera(m.RESOLUCAO, m.FOV_HORIZONTAL, m.LINHA_HORIZONTE, m.GUINADA_CAMERA)
	proj = projetor(m)
	lente = np.array([m.X_CAMERA, 0.0, m.ALTURA_CAMERA])

	def dentro(q):
		q = np.array(q)
		return q[:, 0].min() >= 0 and q[:, 0].max() < W and q[:, 1].min() >= 0 and q[:, 1].max() < H

	def verdade(c):
		return math.hypot(c[0], c[1]), math.atan2(c[1], c[0])

	# 0. arbitro do sinal e dos eixos: o raio do aruco.camera cortado no chao == no_chao do main.py
	pior = 0.0
	for u in range(20, W, 60):
		for v in range(m.LINHA_HORIZONTE + 30, H, 40):
			r = AR.raio(cam, u, v)
			s = -lente[2] / r[2]
			x, y = lente[0] + s * r[0], s * r[1]
			xm, ym = m.no_chao(u, v)
			pior = max(pior, math.hypot(x - xm, y - ym) / math.hypot(xm, ym))
	print(f'  raio x no_chao do main.py: maior diferenca {100 * pior:.4f}% da distancia')
	if pior > 1e-6:
		falhas.append('eixos/sinal da camera diferentes do main.py')

	# 1. marcador de frente para a lente (normal no raio): erro de d < 1% e de rumo < 0,1 grau
	ed, er = [], []
	for d in np.linspace(0.5, 5.0, 46):
		for r in np.deg2rad(np.linspace(-28, 28, 57)):
			for h in (0.0, 0.15, 0.3):
				c = np.array([d * np.cos(r), d * np.sin(r), h])
				q = [proj(P) for P in quadrado(c, L, lente - c)]
				if not dentro(q):
					continue
				dm, rm, _ = mede(np.array(q), cam, L, m.X_CAMERA)
				dv, rv = verdade(c)
				ed.append(abs(dm / dv - 1))
				er.append(abs(math.degrees(rm - rv)))
	print(f'  de frente ({len(ed)} casos): erro d max {100 * max(ed):.3f}%, rumo max {max(er):.4f} graus')
	if max(ed) >= 0.01 or max(er) >= 0.1:
		falhas.append('mede de frente fora de 1% / 0,1 grau')

	# 2. marcador VERTICAL virado para o carro (o caso real: placa em pe): limite declarado, a inclinacao vertical em relacao ao raio encurta
	ed1, ed_todos = [], []
	for d in np.linspace(0.6, 5.0, 45):
		for r in np.deg2rad(np.linspace(-25, 25, 11)):
			for h in (0.05, 0.15, 0.25, 0.35):
				c = np.array([d * np.cos(r), d * np.sin(r), h])
				q = [proj(P) for P in quadrado(c, L, [lente[0] - c[0], -c[1], 0.0])]
				if not dentro(q):
					continue
				dm, _, _ = mede(np.array(q), cam, L, m.X_CAMERA)
				e = abs(dm / verdade(c)[0] - 1)
				ed_todos.append(e)
				if d >= 1.0:
					ed1.append(e)
	print(f'  vertical: erro d max {100 * max(ed1):.2f}% a partir de 1 m, {100 * max(ed_todos):.2f}% de 0,6 m')
	if max(ed_todos) >= 0.01:
		falhas.append('mede vertical fora de 1%')

	# 3. monotonia: no mesmo raio, mais longe = d maior e lado_px menor
	for r in np.deg2rad((-20, 0, 15)):
		ant = None
		for d in np.linspace(0.5, 5.0, 91):
			c = np.array([d * np.cos(r), d * np.sin(r), 0.15])
			dm, _, lado = mede(np.array([proj(P) for P in quadrado(c, L, lente - c)]), cam, L, m.X_CAMERA)
			if ant and not (dm > ant[0] and lado < ant[1]):
				falhas.append(f'monotonia quebrada em d {d:.2f}')
				break
			ant = (dm, lado)

	# 4. simetria do rumo com a camera reta
	cam0, proj0 = AR.camera(m.RESOLUCAO, m.FOV_HORIZONTAL, m.LINHA_HORIZONTE, 0.0), projetor(m, 0.0)
	pior = 0.0
	for d in (0.8, 2.0, 4.0):
		for a in np.deg2rad((5, 12, 20, 27)):
			rs = []
			for sa in (1, -1):
				c = np.array([d * np.cos(sa * a), d * np.sin(sa * a), 0.15])
				rs.append(mede(np.array([proj0(P) for P in quadrado(c, L, lente - c)]), cam0, L, m.X_CAMERA)[1])
			pior = max(pior, abs(rs[0] + rs[1]))
	print(f'  simetria do rumo: maior |rumo(+a) + rumo(-a)| {pior:.2e} rad')
	if pior > 1e-9:
		falhas.append('rumo assimetrico')

	# 5. giro no proprio plano (0-60 graus) e giro em torno da vertical (0-60 graus): d muda < 1% do de frente
	pior_plano, pior_vert = 0.0, 0.0
	for d in (1.0, 2.0, 3.5):
		for r in np.deg2rad((-15, 0, 15)):
			c = np.array([d * np.cos(r), d * np.sin(r), 0.2])
			n0 = lente - c
			d0 = mede(np.array([proj(P) for P in quadrado(c, L, n0)]), cam, L, m.X_CAMERA)[0]
			for g in np.deg2rad(range(0, 61, 5)):
				dg = mede(np.array([proj(P) for P in quadrado(c, L, n0, giro=g)]), cam, L, m.X_CAMERA)[0]
				pior_plano = max(pior_plano, abs(dg / d0 - 1))
				nv = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]]) @ n0
				dv = mede(np.array([proj(P) for P in quadrado(c, L, nv)]), cam, L, m.X_CAMERA)[0]
				pior_vert = max(pior_vert, abs(dv / d0 - 1))
	print(f'  giro no plano ate 60 graus: d muda ate {100 * pior_plano:.2f}%; giro em torno da vertical ate 60 graus: ate {100 * pior_vert:.2f}%')
	if pior_plano >= 0.01:
		falhas.append('giro no plano muda d >= 1%')
	if pior_vert >= 0.01:
		falhas.append('giro em torno da vertical muda d >= 1%')
	return falhas


def camada1(prof):
	t0 = time.time()
	falhas, nos = [], 0
	for n in (1, 2, 3):
		for k in (2, 3, 4):
			f, c = enumera(n, k, prof)
			falhas += f
			nos += c
	print(f'Votacao: {nos} nos (6 simbolos, {prof} quadros, N 1-3, janelas de 2-4 quadros) em {time.time() - t0:.0f} s: {len(falhas)} contraexemplos')
	for f in falhas[:4]:
		print('  ', f)
	ind = independencia(6)
	print(f'V5 independencia (6 quadros, N 1-3, ids 0-2): {ind} diferencas')
	bv = bordas_votacao()
	print(f'bordas da Votacao: {bv or "ok"}')
	fm = camada1_mede(carrega_main())
	print(f'mede: {fm or "ok"}')
	total = len(falhas) + ind + len(bv) + len(fm)
	print('CAMADA 1:', 'OK' if total == 0 else f'FALHOU ({total})')
	return total


########################################
# camada 2: videos reais
########################################
VIDEO_HZ = 10.0                        # os camera.mp4 sao gravados a GRAVA_VIDEO_HZ = 10 (o carro processa ~13 Hz)
PLACA = ('194358', '223131')           # 29/10: placa de calibracao com IDs 5-29 (fora das contas de ID errado)
_M = _DET = None


def _varre_um(p):
	# um video: todas as deteccoes de IDs 0-99 (cantos) + os cones dos quadros com ID 0-4 + custo do detecta
	import av
	global _M, _DET
	if _M is None:
		import warnings
		warnings.filterwarnings('ignore')
		_M, _DET = carrega_main(), AR.detector()
	nome, linhas, ms, n = p.parent.name, [], [], 0
	try:
		with av.open(str(p)) as c:
			for k, fr in enumerate(c.decode(video=0)):
				img = fr.to_ndarray(format='bgr24')
				n += 1
				t0 = time.perf_counter()
				ach = AR.detecta(_DET, img, range(100))
				ms.append(1e3 * (time.perf_counter() - t0))
				cones = None
				for i, q in ach:
					if i <= 4 and cones is None:
						cones = [(c_['u'], c_['v_pe'], c_['u0'], c_['v0'], c_['largura'], c_['altura'], c_['cor']) for c_ in _M.detecta_cones(img)]
					linhas.append((k, i, q.astype(float), cones if i <= 4 else None))
				if n == 1:
					forma = img.shape
	except Exception as e:
		return nome, str(p), n, linhas, ms, repr(e)
	return nome, str(p), n, linhas, ms, None if n == 0 or forma[:2] == (480, 640) else f'resolucao {forma}'


def varre(saida):
	import pickle
	from concurrent.futures import ProcessPoolExecutor
	arqs = sorted(REAL.rglob('camera.mp4'))
	res = []
	with ProcessPoolExecutor(7) as ex:
		for r in ex.map(_varre_um, arqs):
			if r[5]:
				print('  ', r[0], r[5])
			res.append(r)
	pickle.dump(res, open(saida, 'wb'))
	return res


def aparicoes(dets, buraco=1.0):
	# [(t, ...)] ordenado -> listas separadas por buracos > buraco s
	grupos, ant = [], None
	for x in dets:
		if ant is None or x[0] - ant > buraco:
			grupos.append([])
		grupos[-1].append(x)
		ant = x[0]
	return grupos


def _base_do_cone(img, q, m):
	# o marcador e uma folha branca enrolada na base do cone; abaixo dela a aba colorida da base fica no CHAO. Linha mais baixa da aba sob o marcador
	# -> ponto do chao (no_chao). None se nao ha aba logo abaixo (marcador em caixa, cone cortado pela borda da imagem)
	lado = max(np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4))
	x0, x1 = int(max(q[:, 0].min() - 0.3 * lado, 0)), int(min(q[:, 0].max() + 0.3 * lado, img.shape[1]))
	y0 = int(q[:, 1].max()) + 1
	y1 = int(min(y0 + 1.5 * lado, img.shape[0]))
	if y1 - y0 < 3 or x1 - x0 < 3:
		return None
	verm, verde = m.mascaras_cones(img[y0:y1, x0:x1])
	frac = (verm | verde).mean(axis=1)
	linhas = np.flatnonzero(frac >= 0.25)
	if not len(linhas) or linhas[0] > 0.8 * lado or y0 + linhas[-1] >= img.shape[0] - 2:
		return None
	fim = linhas[0]
	for r in linhas[1:]:     # a aba e continua (buracos de ate 2 linhas)
		if r - fim > 3:
			break
		fim = r
	return m.no_chao(float(q[:, 0].mean()), y0 + fim + 0.5)


def lado_pela_base(res, m, cam):
	import av
	saida = []
	for r in res:
		alvo = {}
		for k, i, q, _ in r[3]:
			if i <= 4:
				alvo.setdefault(k, []).append((i, q))
		if not alvo:
			continue
		with av.open(r[1]) as c:
			for k, fr in enumerate(c.decode(video=0)):
				if k > max(alvo):
					break
				if k not in alvo:
					continue
				img = fr.to_ndarray(format='bgr24')
				for i, q in alvo[k]:
					p = _base_do_cone(img, q, m)
					if p is None:
						continue
					d_chao = math.hypot(p[0] - m.X_CAMERA, p[1])
					if not 0.4 < d_chao < 4.0:
						continue
					d1 = AR.mede(q, cam, 1.0, 0.0)[0]
					saida.append((r[0], k, i, d_chao / d1, d_chao, AR.mede(q, cam, 1.0, 0.0)[2]))
	return saida


def camada2(cache, revarre):
	import pickle
	m = carrega_main()
	cam = AR.camera(m.RESOLUCAO, m.FOV_HORIZONTAL, m.LINHA_HORIZONTE, m.GUINADA_CAMERA)
	if revarre or not Path(cache).exists():
		t0 = time.time()
		res = varre(cache)
		print(f'varredura: {time.time() - t0:.0f} s')
	else:
		res = pickle.load(open(cache, 'rb'))
	quadros = sum(r[2] for r in res)
	todas = [(r[0], k, i, q, cones) for r in res for k, i, q, cones in r[3]]
	print(f'{len(res)} videos, {quadros} quadros, {len(todas)} deteccoes de IDs 0-99, {sum(1 for r in res if r[5])} videos com erro de leitura')

	# 1. tamanho impresso pelos marcadores colados em cone
	Ls = []
	for nome, k, i, q, cones in todas:
		if i > 4 or not cones:
			continue
		cx, cy = q.mean(0)
		dentro = [c for c in cones if c[2] <= cx <= c[2] + c[4] and c[3] <= cy <= c[3] + c[5]]
		if len(dentro) != 1:
			continue
		u, v_pe = dentro[0][:2]
		x, y = m.no_chao(u, v_pe)
		d_cone = math.hypot(x - m.X_CAMERA, y)        # horizontal, da lente ao pe do cone
		if not 0.3 < d_cone < 4.0:
			continue
		d1 = AR.mede(q, cam, 1.0, 0.0)[0]              # horizontal da lente ao marcador com L = 1 m (a distancia e proporcional a L)
		Ls.append((nome, k, i, d_cone / d1, d_cone, AR.mede(q, cam, 1.0, 0.0)[2], dentro[0][6]))
	print(f'\n1a. TAMANHO IMPRESSO pela caixa do cone: {len(Ls)} quadros com o marcador dentro da caixa de UM cone '
	      f'(o detecta_cones so ve a ponta colorida ACIMA da folha: o v_pe dele nao e o chao)')
	Ls = lado_pela_base(res, m, cam)
	print(f'1b. TAMANHO IMPRESSO pela aba da base do cone (no chao, logo abaixo da folha): {len(Ls)} quadros')
	if Ls:
		v = np.array([x[3] for x in Ls])
		print(f'   L = {100 * np.median(v):.1f} cm (mediana), P10-P90 {100 * np.percentile(v, 10):.1f}-{100 * np.percentile(v, 90):.1f} cm')
		for nome in sorted({x[0] for x in Ls}):
			s = [x for x in Ls if x[0] == nome]
			vv = np.array([x[3] for x in s])
			print(f'   {nome}: n {len(s):3d}, ids {sorted({x[2] for x in s})}, L {100 * np.median(vv):5.1f} cm (P10-P90 {100 * np.percentile(vv, 10):.1f}-{100 * np.percentile(vv, 90):.1f}), '
			      f'd_cone {min(x[4] for x in s):.2f}-{max(x[4] for x in s):.2f} m, lado {min(x[5] for x in s):.0f}-{max(x[5] for x in s):.0f} px')
	pickle.dump(Ls, open(Path(cache).with_name('lados.pkl'), 'wb'))

	# 2. deteccao x tamanho: dentro de cada aparicao (buracos < 1 s), quadro sem o ID = perda; tamanho = o da deteccao mais proxima
	print('\n2. DETECCAO x TAMANHO (perda = quadro sem o ID entre duas deteccoes da mesma aparicao)')
	faixas = [(0, 15), (15, 25), (25, 40), (40, 1e9)]
	cont = {f: [0, 0] for f in faixas}
	for r in res:
		por_id = {}
		for k, i, q, _ in r[3]:
			if i <= 4:
				por_id.setdefault(i, {})[k] = AR.mede(q, cam, 1.0, 0.0)[2]
		for i, kd in por_id.items():
			for ap_ in aparicoes([(k / VIDEO_HZ, k) for k in sorted(kd)]):
				ks = [x[1] for x in ap_]
				for k in range(ks[0], ks[-1] + 1):
					lado = kd[min(ks, key=lambda j: abs(j - k))]
					f = next(f for f in faixas if f[0] <= lado < f[1])
					cont[f][0] += 1
					cont[f][1] += k in kd
	for f, (tot, ok) in cont.items():
		print(f'   lado {f[0]:3.0f}-{f[1] if f[1] < 1e8 else "  +":>3} px: {ok}/{tot} quadros detectados ({100 * ok / max(tot, 1):.0f}%)')

	# 3. IDs por corrida (quem e "errado" se decide olhando: corridas reais tem ID 1 e ID 2 de verdade)
	print('\n3. IDS POR CORRIDA (quadros com cada ID)')
	ids_corrida = {}
	for nome, k, i, q, _ in todas:
		ids_corrida.setdefault(nome, {}).setdefault(i, set()).add(k)
	fora = {n: {i: len(s) for i, s in d.items() if i > 4} for n, d in ids_corrida.items()}
	for nome, d in sorted(ids_corrida.items()):
		print(f'   {nome}: ' + ', '.join(f'id {i}: {len(s)}' for i, s in sorted(d.items())) + ('   (placa de calibracao)' if nome.endswith(PLACA) else ''))
	n_fora = sum(v for n, d in fora.items() if not n.endswith(PLACA) for v in d.values())
	print(f'   IDs fora de 0-4 (sem a placa): {n_fora} deteccoes; o IDS_ARUCO os descarta antes da votacao')
	pickle.dump(ids_corrida, open(Path(cache).with_name('ids_corrida.pkl'), 'wb'))

	# 4. latencia de confirmacao (N, A_CADA) com a janela de 1 s, por aparicao de cada ID 0-4
	print('\n4. LATENCIA DE CONFIRMACAO por aparicao (buracos < 1 s), janela 1,0 s, videos a 10 Hz')
	for a_cada in (1, 2):
		for n in (1, 2, 3, 4):
			lat, nunca, aps, conf_ids = [], 0, 0, {}
			for r in res:
				dets = [(k / VIDEO_HZ, k, i, q) for k, i, q, _ in r[3] if i <= 4 and k % a_cada == 0]
				for i in sorted({x[2] for x in dets}):
					for ap_ in aparicoes([x for x in dets if x[2] == i]):
						aps += 1
						v = AR.Votacao(n, 1.0, IDS)
						t_conf = None
						for t, k, _, q in ap_:
							if v.atualiza(t, [(i, AR.mede(q, cam, m.LADO_ARUCO, m.X_CAMERA))]):
								t_conf, d_conf = t, v.ultimo[i][1]
								break
						if t_conf is None:
							nunca += 1
						else:
							lat.append((t_conf - ap_[0][0], d_conf, len(ap_)))
			ls = np.array(lat) if lat else np.zeros((0, 3))
			print(f'   A_CADA {a_cada} N {n}: {aps} aparicoes, {nunca} nunca confirmam ({100 * nunca / max(aps, 1):.0f}%), '
			      f'latencia mediana {np.median(ls[:, 0]) if len(ls) else float("nan"):.2f} s, p90 {np.percentile(ls[:, 0], 90) if len(ls) else float("nan"):.2f} s, '
			      f'd na confirmacao mediana {np.median(ls[:, 1]) if len(ls) else float("nan"):.2f} m (com LADO_ARUCO {m.LADO_ARUCO})')

	# 5. custo
	ms = np.concatenate([np.array(r[4]) for r in res if r[4]])
	print(f'\n5. CUSTO do detecta no PC, na varredura (7 processos disputando a CPU): mediana {np.median(ms):.2f} ms, p95 {np.percentile(ms, 95):.2f} ms em {len(ms)} quadros')
	import av
	det, ms1 = AR.detector(), []
	arq = next(r[1] for r in res if any(i <= 4 for _, i, _, _ in r[3]))
	with av.open(arq) as c:
		for k, fr in enumerate(c.decode(video=0)):
			img = fr.to_ndarray(format='bgr24')
			t0 = time.perf_counter()
			for i, q in AR.detecta(det, img, IDS):
				AR.mede(q, cam, m.LADO_ARUCO, m.X_CAMERA)
			ms1.append(1e3 * (time.perf_counter() - t0))
	print(f'   um processo so ({Path(arq).parent.name}, {len(ms1)} quadros): detecta + mede mediana {np.median(ms1):.2f} ms, p95 {np.percentile(ms1, 95):.2f} ms '
	      f'(Pi: hipotese x5-10 = {5 * np.median(ms1):.0f}-{10 * np.median(ms1):.0f} ms, contra os 42 ms do processa_quadro)')
	return res


########################################
# camada 3: simulacao (marcador sintetico na camera do carro)
########################################
from types import SimpleNamespace

NIVEIS = ('limpo', 'nominal', 'pesado')
_MARC = {}


def camera_de(m):
	return SimpleNamespace(RESOLUCAO=tuple(m.RESOLUCAO), FOV_HORIZONTAL=m.FOV_HORIZONTAL, LINHA_HORIZONTE=m.LINHA_HORIZONTE,
	                       GUINADA_CAMERA=m.GUINADA_CAMERA, X_CAMERA=m.X_CAMERA, ALTURA_CAMERA=m.ALTURA_CAMERA)


def imagem_marcador(i):
	# o marcador real: 7x7 modulos (5x5 de dados + borda preta de 1) e margem branca de 1 modulo. O quadrado PRETO (140 px) = LADO_ARUCO
	import cv2
	if i not in _MARC:
		dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
		q = cv2.aruco.generateImageMarker(dic, i, 140, borderBits=1)
		_MARC[i] = cv2.copyMakeBorder(q, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
	return _MARC[i]


def desenha_marcador(img, i, centro, normal, L, proj):
	# cola o marcador (centro e normal no referencial do eixo dianteiro) na imagem; devolve False se algum canto da folha cai fora ou atras
	import cv2
	dst = np.array([proj(P) for P in quadrado(np.asarray(centro, float), L * 9 / 7, normal)], np.float32)
	h, w = img.shape[:2]
	if not np.all(np.isfinite(dst)) or dst[:, 0].min() < 0 or dst[:, 0].max() >= w or dst[:, 1].min() < 0 or dst[:, 1].max() >= h:
		return False
	mk = imagem_marcador(i)
	s = mk.shape[0]
	Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), dst)
	cor = cv2.warpPerspective(mk, Hm, (w, h), flags=cv2.INTER_LINEAR).astype(float)
	masc = cv2.warpPerspective(np.ones_like(mk, np.float32), Hm, (w, h), flags=cv2.INTER_LINEAR)
	img[:] = (img * (1 - masc[..., None]) + cor[..., None] * masc[..., None]).astype(np.uint8)
	return True


def degrada(img, nivel, rng, borrao_px):
	# limpo: nada. nominal / pesado: borrao de movimento (exposicao 20 / 30 ms), desfoque, ruido, gama (exposicao), JPEG
	import cv2
	if nivel == 'limpo':
		return img
	pesado = nivel == 'pesado'
	x = img
	k = int(round(borrao_px * (1.5 if pesado else 1.0)))
	if k >= 2:
		x = cv2.filter2D(x, -1, np.ones((1, k), np.float32) / k)
	sig = rng.uniform(0.3, 1.5) if pesado else rng.uniform(0.0, 0.8)
	if sig > 0.1:
		x = cv2.GaussianBlur(x, (0, 0), sig)
	g = np.exp(rng.uniform(-0.5, 0.5)) if pesado else np.exp(rng.uniform(-0.2, 0.2))
	x = 255.0 * (x / 255.0) ** g + rng.normal(0, 8 if pesado else 4, x.shape)
	x = np.clip(x, 0, 255).astype(np.uint8)
	_, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(50, 70) if pesado else rng.uniform(75, 95))])
	return cv2.imdecode(buf, cv2.IMREAD_COLOR)


_C3 = None


def _prepara3():
	global _C3
	if _C3 is None:
		import warnings
		warnings.filterwarnings('ignore')
		import testa_cones as TC
		import os
		m = carrega_main()
		m.LADO_ARUCO = float(os.environ.get('ARUCO_LADO', m.LADO_ARUCO))   # comparar outro tamanho impresso sem mexer no main.py
		cc = camera_de(m)
		_C3 = dict(m=m, proj=projetor(cc), cam=AR.camera(cc.RESOLUCAO, cc.FOV_HORIZONTAL, cc.LINHA_HORIZONTE, cc.GUINADA_CAMERA),
		           fundo=TC.renderiza([], 0.0, 0.0, 0.0), det=AR.detector(), L=m.LADO_ARUCO, XC=m.X_CAMERA,
		           f=(m.RESOLUCAO[0] / 2.0) / math.tan(math.radians(m.FOV_HORIZONTAL) / 2.0))
	return _C3


def um_quadro(c, centro, normal, nivel, rng, v=1.0, t_exp=0.02, id_=2):
	# (visivel, detectado, id errado, d, rumo) de um quadro com o marcador
	img = c['fundo'].copy()
	if not desenha_marcador(img, id_, centro, normal, c['L'], c['proj']):
		return False, False, False, np.nan, np.nan
	d = math.hypot(centro[0], centro[1])
	borrao = c['f'] * v * t_exp / max(d, 0.3) * (abs(centro[1]) / max(centro[0], 0.3) + 0.2)
	ach = AR.detecta(c['det'], degrada(img, nivel, rng, borrao), range(100))
	bom = [q for i, q in ach if i == id_]
	errado = any(i != id_ for i, _ in ach)
	if not bom:
		return True, False, errado, np.nan, np.nan
	dm, rm, _ = AR.mede(bom[0], c['cam'], c['L'], c['XC'])
	return True, True, errado, dm, rm


def _celula(args):
	# uma celula da grade: (nivel, d) x todos os angulos e rumos
	nivel, d, sorteios, semente = args
	c = _prepara3()
	rng = np.random.default_rng(semente)
	lente = np.array([c['XC'], 0.0, c['m'].ALTURA_CAMERA])
	saida = []
	for ang in (0, 15, 30, 45, 60):
		for rumo in (-25, -15, -5, 5, 15, 25):
			r = math.radians(rumo)
			centro = np.array([d * math.cos(r), d * math.sin(r), 0.15])
			n0 = np.array([lente[0] - centro[0], -centro[1], 0.0])
			a = math.radians(ang) * (1 if rng.random() < 0.5 else -1)
			normal = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ n0
			vis = det = err = 0
			ed, er = [], []
			for _ in range(sorteios):
				ok, dt_, e_, dm, rm = um_quadro(c, centro, normal, nivel, rng)
				vis += ok
				det += dt_
				err += e_
				if dt_:
					ed.append(dm / math.hypot(centro[0], centro[1]) - 1)
					er.append(math.degrees(rm - math.atan2(centro[1], centro[0])))
			saida.append((nivel, d, ang, rumo, vis, det, err, ed, er))
	return saida


def _aproximacao(args):
	# uma passagem: carro a v em linha reta, marcador ao lado; deteccao quadro a quadro na camera sintetica
	k, nivel, semente = args
	c = _prepara3()
	rng = np.random.default_rng(semente)
	v, fps = 1.0, 13.0
	lado = rng.choice([-1, 1])
	y = lado * rng.uniform(0.0, 1.4)          # de na frente do carro, passando pelo cone do corredor (0,6 m), ate 0,8 m para fora
	h = rng.uniform(0.0, 0.3)
	ang = math.radians(rng.uniform(0, 45))   # placa virada para quem chega, girada para o corredor
	normal = np.array([-math.cos(ang), -lado * math.sin(ang), 0.0])
	x0, fase = 6.0, rng.uniform(0, 1 / fps)
	quadros = []
	for j in range(int(x0 / v * fps)):
		t = fase + j / fps
		centro = np.array([x0 - v * t, y, h])
		if centro[0] < 0.2:
			break
		vis, det, err, dm, _ = um_quadro(c, centro, normal, nivel, rng, v=v)
		quadros.append((t, vis, det, err, math.hypot(centro[0], centro[1]), dm))
	return k, nivel, (abs(y), h, math.degrees(ang)), quadros


def camada3(rapido, so_aproximacao=False):
	from concurrent.futures import ProcessPoolExecutor
	import os
	import pickle
	S = Path(__file__).resolve().parent / 'rotulos'
	S.mkdir(exist_ok=True)
	sorteios, passagens = (4, 100) if rapido else (8, 400)
	t0 = time.time()
	ds = np.arange(0.5, 5.01, 0.25)
	with ProcessPoolExecutor(7) as ex:
		grade = [] if so_aproximacao else [x for r in ex.map(_celula, [(n, float(d), sorteios, 1000 * i + j) for i, n in enumerate(NIVEIS) for j, d in enumerate(ds)]) for x in r]
		apr = list(ex.map(_aproximacao, [(k, n, 50000 + 7 * k + i) for k in range(passagens) for i, n in enumerate(('nominal', 'pesado'))]))
	lado = os.environ.get('ARUCO_LADO', 'main')
	pickle.dump(dict(grade=grade, apr=apr), open(S / f'aruco_camada3_lado_{lado}.pkl', 'wb'))
	print(f'camada 3 (LADO_ARUCO {lado}): grade {len(grade)} celulas x {sorteios} sorteios, {len(apr)} passagens em {time.time() - t0:.0f} s')

	print('\nGRADE: P(detectar) por distancia (linhas) e nivel; erro de d e rumo nas deteccoes; ids errados')
	for nivel in NIVEIS:
		g = [x for x in grade if x[0] == nivel]
		print(f'  {nivel}:')
		for d in ds[::2]:
			gd = [x for x in g if abs(x[1] - d) < 1e-6]
			por_ang = [sum(x[5] for x in gd if x[2] == a) / max(sum(x[4] for x in gd if x[2] == a), 1) for a in (0, 15, 30, 45, 60)]
			ed = [abs(e) for x in gd for e in x[7]]
			er = [abs(e) for x in gd for e in x[8]]
			print(f'    d {d:4.2f} m: P(det) por angulo 0/15/30/45/60: ' + ' '.join(f'{100 * p:3.0f}%' for p in por_ang) +
			      (f'   |erro d| p95 {100 * np.percentile(ed, 95):4.1f}%  |erro rumo| p95 {np.percentile(er, 95):4.2f} graus' if ed else ''))
		print(f'    ids errados: {sum(x[6] for x in g)} em {sum(x[4] for x in g)} quadros visiveis')

	print('\nAPROXIMACAO a 1 m/s, 13 quadros/s: P(confirmar enquanto o marcador esta no campo) e distancia verdadeira na confirmacao')
	# por faixa de afastamento lateral: na frente (0-0,5 m), no cone do corredor (0,5-0,9), fora (0,9-1,4)
	faixas = ((0.0, 0.5), (0.5, 0.9), (0.9, 1.4))
	escolha = {}
	for nivel in ('nominal', 'pesado'):
		for a_cada in (1, 2):
			for n, janela in ((1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (3, 2.0)):
				txt = []
				for fx in faixas:
					ps = [q for _, nv, (y, _, _), q in apr if nv == nivel and fx[0] <= y < fx[1]]
					conf, dconf, nunca_visto = 0, [], 0
					for q in ps:
						nunca_visto += not any(x[2] for x in q)
						v = AR.Votacao(n, janela, IDS)
						for j, (t, vis, det, err, d, dm) in enumerate(q):
							if j % a_cada == 0 and det and v.atualiza(t, [(2, (dm, 0.0, 1.0))]):
								conf += 1
								dconf.append(d)
								break
					p = conf / max(len(ps), 1)
					escolha[(nivel, a_cada, n, janela, fx)] = p
					txt.append(f'{100 * p:5.1f}% ({len(ps):3d}; nenhum quadro {nunca_visto:2d}; d {np.median(dconf) if dconf else float("nan"):.1f} m)')
				print(f'  {nivel:7s} A_CADA {a_cada} N {n} janela {janela:.0f} s | ' + ' | '.join(txt))
	print('  (colunas: lateral 0-0,5 | 0,5-0,9 | 0,9-1,4 m; entre parenteses: passagens, passagens sem NENHUMA deteccao, distancia mediana na confirmacao)')
	errados = sum(err for _, _, _, q in apr for (_, _, _, err, _, _) in q)
	print(f'  ids errados nas passagens: {errados} quadros de {sum(len(q) for _, _, _, q in apr)}')
	return escolha


def integracao():
	# corrida inteira do main.py (sim_curva_mapa) com um ID 2 ao lado do corredor: confirmado, d +-15%, nenhum outro ID; dirigir igual ao do ARUCO desligado
	import warnings
	warnings.filterwarnings('ignore')
	import sim_curva_mapa as SC
	import testa_cones as TC
	import testa_stanley as T
	cc = SimpleNamespace(RESOLUCAO=(T.W, T.H), FOV_HORIZONTAL=60.0, LINHA_HORIZONTE=T.LH, GUINADA_CAMERA=0.0, X_CAMERA=T.XC, ALTURA_CAMERA=T.ALT)
	proj = projetor(cc)
	m0 = carrega_main()
	L = m0.LADO_ARUCO
	MX, MY, MH = 2.5, -1.0, 0.15                         # reta do Mundo: x de -1 a 3; vermelho (direita) em y = -0,6: placa 0,4 m para fora
	MN = np.array([-math.cos(math.radians(20)), math.sin(math.radians(20)), 0.0])   # virada para quem chega, 20 graus para o corredor

	class MundoAruco(SC.Mundo):
		def __init__(s, *a, **k):
			super().__init__(*a, **k)
			s.poses = {}

		def renderiza(s, cones, xf, yf, th, rng=None):
			img = TC.renderiza(cones, xf, yf, th, rng)
			c, sn = math.cos(th), math.sin(th)
			centro = np.array([c * (MX - xf) + sn * (MY - yf), -sn * (MX - xf) + c * (MY - yf), MH])
			normal = np.array([c * MN[0] + sn * MN[1], -sn * MN[0] + c * MN[1], 0.0])
			desenha_marcador(img, 2, centro, normal, L, proj)
			s.poses[id(img)] = (xf, yf, th)
			return img

	def corrida(ligado):
		mu = MundoAruco(2.5, -1)
		reg = {}

		def gancho_main(m, car):
			orig = m.processa_quadro

			def pq(img, t):
				reg[t] = mu.poses.get(id(img))
				return orig(img, t)
			m.processa_quadro = pq
		r = SC.roda(dict(mundo=mu, const_ARUCO=ligado, gancho_main=gancho_main, devolve_m=True, T_FIM=20.0))
		return r, reg

	r1, reg = corrida(True)
	r0, _ = corrida(False)
	est = r1['m']._estado
	aruco = est.get('aruco', {})
	falhas = []
	print(f"integracao: motivo {r1['motivo']}, ids no estado {sorted(aruco)}, conflito {est.get('aruco_conflito')}")
	if 2 not in aruco or not aruco[2][5]:
		falhas.append('ID 2 nao confirmado')
	if set(aruco) - {2}:
		falhas.append(f'outros ids: {sorted(set(aruco) - {2})}')
	log = est.get('aruco_log', [])
	erros = []
	for t_q, i, lado, d, rumo, cx, cy, conf in log:
		pose = reg.get(t_q)
		if pose and i == 2:
			xf, yf, _ = pose
			erros.append(d / math.hypot(MX - xf, MY - yf) - 1)
	t_conf = r1['m']._estado['aruco_voto'].t_conf.get(2)
	if t_conf is not None:
		xf, yf, _ = reg[t_conf]
		d_conf = math.hypot(MX - xf, MY - yf)
		print(f'  confirmado em t = {t_conf:.2f} s a {d_conf:.2f} m (verdade); {len(erros)} deteccoes, erro de d: mediana {100 * np.median(erros):+.1f}%, '
		      f'pior {100 * max(erros, key=abs):+.1f}%')
	if not erros or max(abs(e) for e in erros) > 0.15:
		falhas.append('erro de d > 15%')
	igual = r0['passo'].shape == r1['passo'].shape and np.array_equal(r0['passo'], r1['passo'])
	print(f"  dirigir com ARUCO ligado == desligado: {igual} ({len(r1['passo'])} ciclos)")
	if not igual:
		falhas.append('ARUCO mudou a corrida')
	print('INTEGRACAO:', 'OK' if not falhas else f'FALHOU {falhas}')
	return falhas


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--camada', type=int, required=True)
	ap.add_argument('--prof', type=int, default=7)
	ap.add_argument('--plantado', choices=('votacao', 'mede'))
	ap.add_argument('--cache', default=str(Path.home() / 'AppData/Local/Temp/verifica_aruco_varredura.pkl'), help='varredura dos videos (camada 2)')
	ap.add_argument('--revarre', action='store_true')
	ap.add_argument('--rapido', action='store_true', help='camada 3 com menos sorteios')
	ap.add_argument('--so_integracao', action='store_true')
	ap.add_argument('--so_aproximacao', action='store_true', help='camada 3 sem a grade e sem a integracao (com ARUCO_LADO=0.09 compara outro tamanho)')
	a = ap.parse_args()
	PLANTADO = a.plantado
	if a.camada == 1:
		sys.exit(1 if camada1(a.prof) else 0)
	if a.camada == 2:
		camada2(a.cache, a.revarre)
	if a.camada == 3:
		if not a.so_integracao:
			camada3(a.rapido, a.so_aproximacao)
		if not a.so_aproximacao:
			sys.exit(1 if integracao() else 0)
