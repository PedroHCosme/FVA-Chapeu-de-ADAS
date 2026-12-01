# -*- coding: utf-8 -*-
########################################
# Disciplina: Topicos em Engenharia de Controle e Automacao IV (ENG075):
# Fundamentos de Veiculos Autonomos - 2026/2
# Professores: Armando Alves Neto e Leonardo A. Mozelli
# Cursos: Engenharia de Controle e Automacao
# DELT - Escola de Engenharia
# Universidade Federal de Minas Gerais
########################################
# CARRO REAL: segue a fita amarela com o Stanley (camera), velocidade pelo PD + feedforward
# e supervisor ADAS (ultrassom). Cada corrida grava car.csv, sonar.csv e lateral.csv.
#
# O carro so esterca sozinho com a chave de DIRECAO do radio em AUTO (em RC o car.set_steer obedece ao radio).
# A tracao deste arquivo (car.set_u) e sempre automatica, qualquer que seja a chave.
#
# COMO ESTE ARQUIVO E ORGANIZADO
#   1. CHAVES  -- tudo o que liga e desliga (um bloco so).
#   2. PARAMETROS -- todos os numeros de ajuste, em blocos [TAG], na ordem em que o codigo aparece.
#   3. CODIGO -- as funcoes, em secoes com o MESMO [TAG]: procure [TAG] (Ctrl+F) para ir dos numeros a logica.
#
#   TAG          parametros                                  codigo
#   [ENSAIO]     V_REF, V_CURVA, rampa, duracao              (usados em [VELOCIDADE] e [CORRIDA])
#   [LIMITES]    V_GUARDA, teto do acelerador, fita perdida  (usados em [VELOCIDADE], [DIRECAO], [FITA])
#   [VELOCIDADE] KP, TD, K_FF, TAU_FF                        PD + feedforward, alvo, rampa, fita perdida
#   [CONTROLE]   --                                          control_func: o ciclo de controle (junta tudo)
#   [FUZZY]      F_PARE, PTS_REF_*                           supervisor fuzzy (fator de velocidade pela confianca)
#   [ADAS]       sonar, frenagem, lider                      emergencia e camada suave
#   [CAMERA]     altura, FOV, horizonte inicial              homografia pixel -> chao
#   [HORIZONTE]  H_JANELA, H_TROCA...                        aprende LINHA_HORIZONTE andando
#   [FITA]       cor (HSV, classificador), geometria         mascara amarela, ajuste do arco, RANSAC, regra da parede
#   [CONES]      Lab, formato do cone, corredor              cones -> corredor (e, psi_e, c)
#   [MAPA]       atraso da camera, casamento, esquecimento   pose (giroscopio + odometro), mapa local de cones
#   [EKF]        Q, R, P, portao                             filtro sobre (e, psi_e, c)
#   [DIRECAO]    Stanley, L_CARRO, BATENTE                   Stanley, previsao da fita, fusao da medida
#   [CAMINHO]    -- (numeros em fva_car/caminho.py)          CAMINHO = 'novo': fileiras de cones no lugar de visao, Stanley e velocidade
#   [BUSCA]      arco, re, tempos                            maquina de estados da busca da fita
#   [VIDEO]      taxas e cores do video                      quadro da GUI, gravacao do mp4 e dos quadros
#   [THREAD]     --                                          thread de visao
#   [LOGS]       TELEMETRIA_HZ                               car.csv, sonar.csv, lateral.csv, telemetria
#   [CORRIDA]    --                                          laco de controle e __main__
#   [ESTADO]     _estado, _vdes_filt                         memoria compartilhada entre ciclos e threads

from fva_car import Car
from fva_car.filter import AlphaFilter, MovingAverage
from collections import deque
import numpy as np
import threading
import time
import os

########################################
# CHAVES: tudo o que liga e desliga fica NESTE bloco. O resto do arquivo sao numeros de ajuste (blocos PARAMETROS [TAG]).
# (os testes em analise/ trocam estes nomes por texto: um por linha, no formato NOME = valor  # comentario)
########################################
# --- O QUE O CARRO SEGUE
GUIA           = 'cones' # 'cones' = corredor de cones (verde a esquerda, vermelho a direita) | 'fita' = fita amarela no chao
CAMINHO        = 'atual' # 'atual' = metodo de hoje | 'novo' = fileiras de cones (fva_car/caminho.py; SPEC_CAMINHO.md). So vale com GUIA = 'cones'

# --- SEGURANCA
ADAS_ON        = False  # False = sem supervisor (SEGUREM o carro)
EXIGE_DIRECAO_AUTO = False   # chave de DIRECAO do radio em RC (ou radio sem sinal: o car.py esterca -20 graus sozinho): o carro NAO anda e avisa na saida

# --- VISAO DA FITA (a cor e a geometria: blocos [FITA] e [HORIZONTE])
CLASSIFICADOR_COR = True   # True = a cor da fita sai de uma regressao logistica treinada nos rotulos (analise/rotulos), no lugar das regras do bloco [FITA]; False = regras (FILTRO_RELATIVO ou S_MIN)
FILTRO_RELATIVO = True  # (so vale com CLASSIFICADOR_COR = False) True = aguenta reflexo: compara a amarelidade com o chao da mesma linha, em vez de exigir saturacao (17/11: 68% -> 99% de achados nos quadros rotulados)
RMS_MAX_FITA   = 0.010   # m -- descarta a medida se os pixels do ajuste final (janela de JANELA_FINA) se espalham mais que isto em torno da curva (fita fina: ~0,6 cm; porta/tenis/mancha larga: > 1 cm). 0 = desligado
PAREDE_ON      = False  # (17/11: nos 71 quadros rotulados nao mudou nenhuma medida, +17 ms por quadro no PC) tira da fita toda mancha amarela que sobe acima do horizonte (porta, pessoa): chao nao sobe. Depende de LINHA_HORIZONTE (HORIZONTE_AUTO)
HORIZONTE_AUTO = False  # (26/11: False, LINHA_HORIZONTE medido = 130. No replay de 14 corridas, horizonte fixo e aprendido deram a mesma concordancia quadro x mapa, e o aprendido troca a escala no meio da corrida) aprende LINHA_HORIZONTE andando (a inclinacao da camera muda de uma corrida para outra: 100 a 265 nos logs de 03 a 12/11). Cones: ponto de fuga das
                        # duas fileiras; fita: a largura da fita na imagem cresce linearmente com a linha e some no horizonte. False = fica LINHA_HORIZONTE

# --- MAPA LOCAL DE CONES (so vale com GUIA = 'cones'; numeros no bloco [MAPA])
MAPA_CONES     = True  # True = os cones ja vistos ficam guardados no referencial do odometro (rumo pelo giroscopio) e o corredor e ajustado com eles: nao some quando so 1 cone esta a vista. Tambem corrige o atraso da camera (MAPA_ATRASO_CAMERA)
FONTE_UNICA_MAPA = True  # (so vale com MAPA_CONES) True = o corredor sai SO do mapa (o quadro entra no mapa antes do ajuste, entao a informacao nova ja esta la); se o mapa falha, sem medida (a previsao segue). Sem troca entre mapa e quadro:
                         # a troca dava salto mediano de 16 cm e 13 graus (logs reais de 19 e 24/11). False = MAPA_PRIMEIRO decide a ordem e o outro e plano B. Replay de 14 corridas (26/11): ruido de e 3,0 -> 1,8 cm, p90 18,6 -> 10,0 cm, cobertura 81% igual
REINICIA_MAPA  = 4       # (so vale com FONTE_UNICA_MAPA) quadros SEGUIDOS em que o quadro sozinho discorda do mapa (|de| > PORTAO_REINICIO_E ou |dpsi| > PORTAO_REINICIO_PSI, ou o mapa nao da corredor): o mapa esta errado, recomeca so com o quadro atual. 0 = nunca
MAPA_PRIMEIRO  = True  # (so vale com MAPA_CONES e FONTE_UNICA_MAPA = False) True = o corredor sai primeiro dos cones do MAPA (com os de perto, que a camera nao ve) e o quadro sozinho e o plano B. False = quadro primeiro, mapa so de reserva (~4% dos quadros na simulacao). Sem vencedor claro com caos na deteccao (analise/sim_caos.py)
CAMERA_ULTIMO_QUADRO = False  # True = uma thread da camera esvazia a fila do V4L2 e a visao pega sempre o quadro mais recente, carimbado quando ele CHEGOU (car.get_image_t). False = cap.read() com a fila cheia (carimbo = antes do read; idade do quadro 30-200 ms, variavel). Com True a compensacao vale ATRASO_SEM_FILA, nao MAPA_ATRASO_CAMERA. Nao testado no carro real (19/11)

# --- ESTIMACAO E SUPERVISAO (as duas no padrao = comportamento de antes: cada medida vira a previsao; parada por D_SEM_FITA e T_SEM_FITA)
FILTRO_EKF     = False  # True = EKF sobre (e, psi_e, c): medida cuja distancia de Mahalanobis passa de GATE_CHI2 e ignorada (porta, tenis, cone falso)
SUPERVISOR     = 'fuzzy'   # 'fuzzy' = fator de velocidade de 0 a 1 pela confianca (v_alvo * fator; abaixo de F_PARE o carro freia) | 'nitido' = so D_SEM_FITA e T_SEM_FITA
PARTIDA_LIVRE  = True   # True = na 1a partida (ate v >= V_PARTIDA) o alvo e V_REF, sem descer pelo esterco (V_CURVA) nem pelo fator do fuzzy: o carro vence a faixa morta do ESC e sai do lugar. Abaixo de F_PARE o fuzzy ainda freia. False = o alvo de sempre. Nao testado no carro real (19/11)
PROPAGA_COM_GIRO = True  # True = entre quadros a previsao do corredor anda com o esterco EFETIVO, inferido do giroscopio (delta = atan(L_CARRO * w / v)), e nao com o esterco COMANDADO (que chega ~0,27 s atrasado, com ganho ~0,85: a 1 m/s ou mais o erro da previsao vira tranco de 15-30 graus a cada quadro novo). Sem giroscopio ou abaixo de V_GIRO_MIN: o comandado. Nao testado no carro (19/11)
MEDE_GUINADA   = False  # True = corrida de CALIBRACAO, o carro NAO anda: mede GUINADA_CAMERA (e LINHA_HORIZONTE) com o carro parado e PARALELO a uma fita amarela reta ~3 m a frente
                        # (regua: roda dianteira e traseira a mesma distancia da fita, 3 mm de diferenca no maximo = 0,5 grau). Rode ~15 s; o resultado sai na tela e em guinada.txt
                        # (e guinada.csv, quadro a quadro) na pasta da corrida. Copie o valor para GUINADA_CAMERA, volte para False. Fazer no inicio de cada dia de ensaio
VEL_POR_CURVATURA = True # True = o alvo de velocidade cai pela curvatura MEDIDA a frente (limite v^2*kappa <= A_LAT_CURVA), alem de cair pelo esterco atual. False = so pelo esterco (V_CURVA). O esterco chega ~0,5 s depois da curva aparecer: a 1,5 m/s isso e 0,75 m de curva sem freio.
                          # Cones: a curvatura vem de um ajuste separado (_curva_a_frente, PESO_K_FRENTE), ~2 m antes da curva. Simulador (26/11): a 0,7 m/s nao muda nada; a 1,0-1,2 m/s entra mais devagar
                          # (R 1,5: 0,45 contra 0,63 m/s) mas nao melhorou erro nem chegadas (o freio pelo esterco ja bastava la). O sim freia melhor que o carro real (so desliza, ~0,6 m/s^2): testar na pista
FF_CURVATURA   = False   # True = o Stanley ganha o esterco que a curvatura medida pede (atan(L*kappa)/G_ESTERCO). Sem ele o carro corre por fora na curva: e ~ (K_SOFT+v)/K * tan(L*kappa) = 16 cm a 0,8 m/s e raio 1,5 m (logs de 23/11: +13 cm na esquerda, -8 na direita)

# --- BUSCA DA FITA (as duas False: so freia e espera a fita aparecer)
BUSCA_ARCO     = False  # etapa 1
BUSCA_RE       = False  # etapa 2 (sem sensor atras: SEGUREM o carro nos primeiros testes)

# --- VIDEO E GRAVACAO
VIDEO_VISAO    = True   # transmite a visao para a aba Camera da GUI, porta 8080
GRAVA_QUADROS  = True   # guarda quadros crus da camera para testar a visao offline (analise/compara_filtros.py)
GRAVA_VIDEO    = True   # grava camera.mp4 + video_timestamps.csv (t = car.t) na pasta da corrida, em thread propria do camera.py
VIDEO_BEV      = True  # True = o video da GUI ganha, ao lado do quadro, a vista de cima (bird's eye) do chao: cones vistos (circulos), cones do mapa (quadrados), corredor medido (magenta) e previsto (ciano). So depuracao: a vista de cima nao entra no controle

########################################
# PARAMETROS [ENSAIO] condicoes da corrida
########################################
V_REF          = 1.3   # m/s -- velocidade de cruzeiro na reta
V_CURVA        = 0.6    # m/s -- alvo com a direcao no batente (entre 0 e 20 graus cai linear de V_REF ate aqui)
TAXA_RAMPA_V   = 0.9    # m/s^2 -- inclinacao maxima da referencia, subindo e descendo
A_LAT_CURVA    = 0.33   # m/s^2 -- (so vale com VEL_POR_CURVATURA) aceleracao lateral admitida: v <= sqrt(A_LAT_CURVA / curvatura). 0,33 = a curva de raio 1,5 m a 0,7 m/s, a velocidade em que ela foi validada (analise/sim_curva_mapa.py); raio 3 m -> 1,0 m/s, raio 5 m -> 1,3 m/s. Ainda sem medida no carro
ANTECIPA_DIRECAO = 0.0  # s -- (0 desliga) o Stanley age sobre a fita prevista este tempo a frente (o atraso medido da direcao e 0,30-0,36 s): a roda vira antes da curva
E_MAX_CONES    = 0.85 #valor original 0.6    # m -- (GUIA = 'cones') corredor com |e| maior que isto e descartado. 0,6 = o de antes (E_MAX_FITA); o carro que abre na curva e passa da fileira para e nunca mais anda (26/11: e 0,7-1,0 m por 25 s)
PESO_K_FRENTE  = 0.05  # (so vale com VEL_POR_CURVATURA e GUIA = 'cones') a priori da curvatura no ajuste separado que so serve ao limite de velocidade (a do Stanley usa PESO_K)
TAU_CURVATURA  = 0.3   # s -- filtro da curvatura medida para o limite de velocidade: a medida pula entre quadros e o carro nao freia por um quadro ruim
V_PARTIDA      = 0.3    # m/s -- (so vale com PARTIDA_LIVRE) a partida livre acaba na 1a vez que o carro passa desta velocidade
TEMPO_CORRIDA  = 50.0   # s -- duracao da corrida

########################################
# PARAMETROS [LIMITES] seguranca (usados em varios pontos)
########################################
V_GUARDA       = 5    # m/s -- acima disto u = -1 (None desliga). So protege abaixo do VELMAX 1,5 do car.py: acima dele o car.py zera u e o acelerador congela
ACELERADOR_MAX = 20.0   # graus -- teto do acelerador. So limita abaixo do teto do servos.py (~18 graus). Graus -> m/s muda com bateria e piso
D_SEM_FITA     = 0.6    # m -- andou isto sem ver fita: freia ate ela voltar
T_SEM_FITA     = 1.0    # s -- este tempo sem medida da fita: freia tambem (nao depende do encoder)
E_MAX_FITA     = 0.6    # m -- medida com |e| maior que isto nao e a fita: descarta

########################################
# PARAMETROS [VELOCIDADE] PD + feedforward (analise/sintonia.py, ponto #5 da fronteira de Pareto)
#   u = KP*erro + KP*TD*d(erro)/dt + (dvdes/dt + TAU_FF*d2vdes/dt2) / K_FF      erro = media_movel(vdes) - v
# O servos.py integra u, entao no acelerador esta lei e um PI + feedforward (analise/prova_integrador.py).
########################################
KP             = 0.225  # u por m/s de erro
TD             = 0.6    # s -- tempo derivativo (0 desliga); derivada filtrada com TD/5
TAU_VDES       = 0.2    # s -- filtro de 1a ordem da referencia
K_FF           = 2.9    # m/s^2 por u -- o MAIOR K medido, para o feedforward nunca empurrar demais
TAU_FF         = 0.61   # s -- atraso da planta que o feedforward compensa (0 desliga)

########################################
# PARAMETROS [FUZZY] supervisor fuzzy (a chave SUPERVISOR esta em CHAVES)
########################################
F_PARE         = 0.1    # SUPERVISOR 'fuzzy': fator abaixo disto = freia
PTS_REF_FITA   = 150    # pixels de fita que valem "muitos" para o supervisor
PTS_REF_CONES  = 8      # cones que valem "muitos" para o supervisor

########################################
# PARAMETROS [ADAS] ultrassom. Calibracao do sensor: analise/calibra_adas.py
#   emergencia: d < d_gatilho(v) -> u = -1, travado ate d > D_LIBERA
#   camada suave: limita a referencia pela distancia de frenagem e pelo lider que anda
#   Ultrassom sem eco = caminho livre.
########################################
SONAR_VIES     = 0.00   # m -- leitura menos distancia real
SONAR_RUIDO    = 0.005  # m -- desvio das leituras
SONAR_ALCANCE  = 2.900  # m -- maior distancia com leituras confiaveis
A_FREIO        = 0.5    # m/s^2 -- desaceleracao so por atrito (analise/parada.py, 12 paradas)
T_REACAO       = 0.7    # s -- do corte (u = -1) ate a velocidade cair 5% (analise/parada.py)
D_PARADA       = 0.1    # m -- folga entre o para-choque e o obstaculo, parado
A_PLAN         = 0.30   # m/s^2 -- a camada suave planeja frear com isto (< A_FREIO: sobra margem)
D_LIBERA       = 1.5    # m -- parado por obstaculo, so volta a andar com distancia maior que esta
TH_GAP         = 1.0    # s -- seguindo lider: distancia desejada = D_PARADA + TH_GAP * v
K_ACC          = 0.4    # 1/s -- vdes <= v_lider + K_ACC * (d - distancia desejada)
JANELA_AP      = 0.6    # s -- janela da reta d(t) que da a velocidade de aproximacao
JANELA_MEDIANA = 0.35   # s -- mediana das leituras (3 leituras a 10 Hz): rejeita eco espurio
T_SEGURA_ECO   = 1.0    # s -- sumiu o eco com obstaculo perto: segura a ultima leitura por este tempo
D_SEGURA_ECO   = 1.0    # m -- "perto" da linha acima
V_LIDER_MIN    = 0.2    # m/s -- acima disto o obstaculo conta como lider que anda

########################################
# PARAMETROS [CAMERA] camera -> chao: pinhole sem rolagem. x para a frente, y para a esquerda, origem no centro do eixo dianteiro
########################################
ALTURA_CAMERA  = 0.255  # m -- altura do centro da lente ao chao
X_CAMERA       = 0.175  # m -- lente a frente (+) ou atras (-) do eixo dianteiro
FOV_HORIZONTAL = 60.0   # graus -- abertura horizontal da webcam
LINHA_HORIZONTE = 130   # pixel -- linha da imagem onde o chao some ao longe: da a inclinacao da camera (valor inicial se HORIZONTE_AUTO). 130 = montagem de 24/11 (172 em 19/11)
GUINADA_CAMERA = 4    # graus, + = camera virada para a ESQUERDA do eixo do carro. Mede-se com analise/mede_guinada.py (carro parado e alinhado sobre uma fita reta). 0 = camera reta (como antes de 26/11).
                        # 5 = estimado no replay de 19/11: zera a discordancia entre memoria e quadro na reta (n = 97 janelas); 24/11 inconclusivo (0 a 6). Erro de 1 grau = 1,7 cm de lado a 1 m e o Stanley esterca 1 grau a mais
RESOLUCAO      = (640, 480)   # (largura, altura) do camera.py

########################################
# PARAMETROS [HORIZONTE] aprendizado de LINHA_HORIZONTE (a chave HORIZONTE_AUTO esta em CHAVES)
########################################
H_JANELA       = 40     # estimativas guardadas (a mediana delas e o horizonte)
H_MIN_AMOSTRAS = 8      # estimativas minimas antes de trocar o horizonte
H_TROCA        = 4      # linhas -- so troca se a mediana difere disto (cada troca desloca o chao por um instante)
H_FAIXA        = (80, 330)   # linhas -- estimativa fora disto e lixo

########################################
# PARAMETROS [FITA] fita amarela em HSV na escala do OpenCV (H 0-179, S e V 0-255); o camera.py entrega BGR
########################################
H_MIN          = 15
H_MAX          = 42
S_MIN          = 75     # fita velha/desbotada: 40; pegando madeira clara: 75-90
V_MIN          = 60
AMARELO_REL_MIN = 22    # min(R,G) - B acima da mediana da linha; platô 18-26 nos rotulos (<15 px: 88%), 22 no meio; leave-one-run-out 88%
H_MAX_REL      = 45     # H maximo do filtro relativo
CLF_REL_PREFILTRO = 10  # so pixels com amarelidade relativa acima disto vao ao classificador (o resto e chao): poupa o Pi
CLF_P_MIN      = 0.9    # probabilidade minima de ser fita
# atributos: (amarelidade relativa, min(R,G)-B, R-G, S, V, H); modelo treinado em 29 corridas (analise/classif_fita.py), padronizado: z = (x - MU)/SD, logit = z.W + B
CLF_MU = np.array([26.0622, 27.3367, 6.7846, 51.518, 176.6996, 25.1004])
CLF_SD = np.array([16.3494, 17.3539, 8.2247, 30.4572, 36.2027, 6.5685])
CLF_W  = np.array([-2.0596, 10.5271, 2.4597, -5.707, 2.4088, 0.5173])
CLF_B  = 1.372
FAIXA_VISAO   = (0.30, 0.95)   # fracao da altura da imagem que a visao usa (acima: corredor e portas)
X_MAX_VISAO    = 2.0    # m -- chao mais longe que isto nao entra (la cada pixel vale varios cm)
JANELA_FITA    = 0.12   # m -- so contam pixels amarelos a menos disto da fita prevista
JANELA_FINA    = 0.03   # m -- segunda passada do ajuste, e tolerancia do RANSAC
TRECHO_CURVA   = 0.5    # m -- fita vista num trecho maior que isto: ajusta arco; menor: mantem a curvatura prevista
C_MAX          = 0.6    # 1/m -- teto da meia curvatura medida (raio de 0,8 m)
MIN_PIXELS     = 40     # pixels amarelos minimos para medir (pedaco de fita picotada ja basta)
MAX_PIXELS     = 3000   # acima disto usa uma amostra regular dos pixels
PAREDE_MARGEM  = 15     # linhas -- acima do horizonte menos isto conta como parede (erro do horizonte aprendido: ~10; a fita fica >= 40 linhas abaixo dele)
PAREDE_ALCANCE = 100    # linhas acima do horizonte que a visao olha para achar paredes

########################################
# PARAMETROS [CONES] cones (analise/cones.py tem os experimentos). Cor em Lab: a > 0 avermelhado, a < 0 esverdeado, ~0 no piso e nas paredes
########################################
CONE_LINHAS    = (LINHA_HORIZONTE, 380)   # linhas da imagem que a visao de cones usa (do horizonte para baixo)
CONE_A_VERM    = 20.0   # a minimo do vermelho (cone 27; coluna marrom 15)
CONE_ANG_VERM  = (8.0, 48.0)   # graus -- angulo de matiz atan2(b, a) do vermelho (cone 28; madeira laranja 43 mas escura)
CONE_A_VERDE   = 9.0    # -a minimo do verde (cone -16 a -19)
CONE_L_MIN     = 18.0   # claridade minima (porta de madeira escura tem 12)
CONE_AREA_MIN  = 14     # pixels da caixa
CONE_ALTURA_MIN = 10    # pixels -- caixa mais baixa que isto esta longe demais (1 px = varios cm)
CONE_RAZAO     = (0.9, 3.0)   # altura / largura da caixa (o cone e mais alto que largo)
CONE_PREENCH_MIN = 0.38 # area da mascara / area da caixa (triangulo ~0,5)
CONE_VALE_MAX  = 0.6    # perfil de largura abaixo disto do menor pico entre 2 picos: sao 2 cones colados
CONE_VALE_PX   = 4      # pixels -- vale do contorno de cima entre 2 apices, abaixo dos dois: tambem sao 2 cones
X_MAX_CONES    = 5.0    # m -- cone mais longe que isto nao entra
JANELA_CONES   = 0.25   # m -- cone a mais que isto das fileiras ajustadas e descartado (falso positivo, cor trocada)
CONE_MIN_PONTOS = 3     # cones minimos para medir
CONE_MIN_TRECHO = 0.8   # m -- os cones tem que cobrir este trecho em x: 3 ou 4 cones juntos dao inclinacao absurda (visto nos quadros reais)PSI_MAX_CONES  = np.deg2rad(40.0)   # rad -- medida com |psi_e| maior que isto nao e o corredor...
PSI_MAX_PREVISTA = np.deg2rad(70.0)   # rad -- ...a menos que concorde com a previsao do carro (PORTAO_PREV_*): ai o carro esta mesmo torto. Sem isto, torto alem de 40 graus = sem medida = para e nunca mais ve nada
PORTAO_PREV_E  = 0.25   # m -- concorda com a previsao: |e - e_prevista| menor que isto...
PORTAO_PREV_PSI = np.deg2rad(15.0)   # rad -- ...e |psi - psi_prevista| menor que isto
CONE_MIN_CURVA = 5      # cones e trecho minimos para ajustar a curvatura; menos: mantem a prevista
TRECHO_CONES   = 1.0    # m
CURVA_PRIOR_ZERO = True # True = a curvatura do ajuste e puxada para 0 (reta), nao para a prevista: a prevista realimentava arcos absurdos (arco quase perpendicular ao corredor numa reta, replay 013134). False = puxa para a prevista
PESO_K         = 1.0    # a priori da curvatura (testado junto com CURVA_PRIOR_ZERO; era 0,05, ~ (1 / 0,15 de desvio) / (1 / 0,007 m de erro de 1 px por m^2)). Com CURVA_PRIOR_ZERO = False, volte a 0,05
PORTAO_REINICIO_E = 0.25               # m -- (REINICIA_MAPA) o quadro sozinho "discorda" do mapa acima disto...
PORTAO_REINICIO_PSI = np.deg2rad(15.0) # rad -- ...ou acima disto
LARGURA_CORREDOR = 1.2  # m -- so usado com UMA fileira visivel, ate medir a largura das duas
LARGURA_FILTRO = 0.2    # 0 a 1 -- quanto cada medida nova pesa na largura
PESO_P         = 0.3    # a priori da inclinacao do corredor (p perto da prevista pelo odometro); 0 = so os cones. Pesa contra os cones (peso 1/x^2 cada)
PESO_S         = 1.0    # a priori da posicao do centro (media dos dois s perto da prevista); 0 = so os cones. Simulado: cone desalinhado 6 cm na reta, RMS 6,8 -> 2,0 cm
K_PRIOR_MAX    = 0.05   # 1/m -- os a priori (PESO_P, PESO_S) so valem com a curvatura prevista menor que isto (raio > 20 m): na curva com cones faltando a previsao entorta o ajuste e ele descarta cones bons (simulado)
_C = np.arange(256) / 255.0
_LINEAR = np.where(_C <= 0.04045, _C / 12.92, ((_C + 0.055) / 1.055) ** 2.4).astype(np.float32)   # sRGB -> linear, por tabela

########################################
# PARAMETROS [MAPA] mapa local de cones (as chaves MAPA_CONES e MAPA_PRIMEIRO estao em CHAVES). Cada cone guarda (x, y) no mundo, cor, peso e faltas
########################################
ATRASO_SEM_FILA = 0.08     # s -- (so vale com CAMERA_ULTIMO_QUADRO) idade do quadro desde a chegada: exposicao + USB. ESTIMADO, nao medido: medir com analise/testa_estacionaridade.py em uma corrida com a chave ligada
MAPA_ATRASO_CAMERA = 0.2   # s -- o quadro de t_quadro mostra o mundo de t_quadro - isto (analise/testa_estacionaridade.py: minimo em 0,2 s; causa provavel: fila de quadros do camera.py). 0 = sem correcao
MAPA_BIAS_ALFA = 0.03      # por ciclo -- filtro do vies do giroscopio, so com o carro parado (v < 0,02)
MAPA_BIAS_MAX  = 0.035     # rad/s (2 graus/s) -- o giroscopio so conta como parado, para o vies, se estiver a menos disto do vies atual
MAPA_PORTAO_E  = 0.35      # m -- medida do MAPA que difere da prevista (e) por mais que isto e descartada
MAPA_PORTAO_PSI = np.deg2rad(30.0)   # rad -- idem para psi_e
MAPA_RAIO      = 0.15      # m -- um cone novo casa com um do mapa da mesma cor a menos de MAPA_RAIO + MAPA_RAIO_X2 * x^2
MAPA_RAIO_X2   = 0.03      # m por m^2 -- o erro do pe cresce com o quadrado da distancia
MAPA_W_MAX     = 8.0       # peso maximo de um cone do mapa (cada observacao pesa 1/x^2): fica entre ~8 observacoes a 1 m e a ultima, para a deriva do odometro nao fixar o mapa
MAPA_ATRAS     = 0.3       # m -- cone mais atras que isto do eixo dianteiro sai do mapa
MAPA_FALTAS    = 6         # quadros seguidos em que o cone devia estar a vista (faixa e angulo abaixo) e nao foi visto: sai do mapa (falso positivo, cone tirado)
MAPA_VISIVEL_X = (0.5, 3.0)   # m -- faixa em que a falta de um cone conta
MAPA_VISIVEL_ANG = np.deg2rad(24.0)   # rad -- metade do campo (FOV_HORIZONTAL / 2 = 30) com folga
MAPA_X_MIN     = 0.2     # m -- cone do mapa mais perto que isto do eixo dianteiro nao entra no ajuste (a camera nao ve abaixo de ~1,2 m: sao cones guardados). -0,3 melhora so a leitura crua (analise/leitura_caos.py); em malha fechada com caos na deteccao piora (analise/sim_caos.py: nivel 1, 3/8 falhas contra 0/8)
MAPA_MAX_CONES = 40        # cones guardados no mapa (nunca deve chegar a isto num corredor: guarda os mais perto)

########################################
# PARAMETROS [EKF] filtro (a chave FILTRO_EKF esta em CHAVES)
########################################
Q_FILTRO       = (0.02, 0.03, 0.05)   # desvio do processo por RAIZ de metro andado: e [m], psi [rad], c [1/m]
R_FITA         = (0.03, np.deg2rad(3.0), 0.15)   # desvio da medida da fita: e [m], psi [rad], c [1/m]
R_CONES        = (0.08, np.deg2rad(4.0), 0.20)   # idem para os cones (no banco o ruido deles era ~16x o da fita)
P_INICIAL      = (0.40, 0.50, 0.30)   # desvio antes da 1a medida (a 1a medida reinicia o filtro nela)
GATE_CHI2      = 11.34  # 99% com 3 graus de liberdade: inovacao com distancia de Mahalanobis ao quadrado maior que isto e ignorada
N_REINICIA     = 5      # medidas ignoradas e coerentes entre si, seguidas: a MEDIDA e que estava certa, o estado errado -> reinicia nela

########################################
# PARAMETROS [DIRECAO] Stanley
#   delta = psi_e + arctan(K_STANLEY * e / (K_SOFT + v))
#   e     [m]   distancia lateral da fita ao centro do eixo dianteiro (> 0 = fita a esquerda do carro)
#   psi_e [rad] angulo da fita em relacao ao eixo do carro (> 0 = fita aponta para a esquerda)
########################################
K_STANLEY      = 2.33   # 1/s -- taxa de convergencia do erro lateral
K_SOFT         = 0.7    # m/s -- evita K_STANLEY*e/v explodir com v pequeno. Era 0,2: a 0,3-0,5 m/s o ganho efetivo K/(K_SOFT+v) saturava o batente com 8-14 cm de erro. Simulado (analise/ganho_stanley.py): batente 24% -> 9%, inversoes do esterco 1,06 -> 0,74 /s, |e| 5,7 -> 3,6 cm. Nao testado no carro real
SINAL_DIRECAO  = 1.0    # +1 se a fita a esquerda vira as rodas para a ESQUERDA; senao -1
TRIM_DIRECAO   = 1.0    # graus -- somado a todo comando de direcao (servos.set_trim)
L_CARRO        = 0.36   # m -- entre-eixos; preve a fita entre quadros e nos vaos
BATENTE        = np.deg2rad(20.0)   # rad -- esterco maximo do carro
GANHO_FF_CURVATURA = 1   # (so vale com FF_CURVATURA) fracao do esterco de regime somada ao Stanley. Simulador (analise/ff_curvatura_real.py): 0,5 zera o vies e baixa o RMS; 1,0 passa do ponto (+3 cm para dentro)
FF_KAPPA_MIN   = 0.15   # 1/m -- zona morta da curvatura: abaixo disto (raio > 6,7 m) sem feedforward
G_ESTERCO      = 0.70   # esterco real / comandado, medido com o giroscopio nos logs de 23/11 (0,75 nas 2 corridas mais limpas, 0,6-0,75 por faixa de velocidade)
FF_MAX         = np.deg2rad(12.0)   # rad -- teto do feedforward
V_GIRO_MIN     = 0.3   # m/s -- (so vale com PROPAGA_COM_GIRO) abaixo disto atan(L*w/v) explode com o ruido do giroscopio: vale o esterco comandado

########################################
# PARAMETROS [BUSCA] fita perdida -> 1) arco para a frente, para o lado onde ela sumiu -> 2) re pelo caminho ja percorrido -> 3) desiste e para
# As duas chaves BUSCA_ARCO e BUSCA_RE estao em CHAVES; False: so freia e espera a fita aparecer.
########################################
V_BUSCA        = 0.3    # m/s -- velocidade do arco
D_ARCO         = 1.0    # m -- maior distancia do arco
T_ARCO         = 5.0    # s -- maior tempo do arco (vale mesmo com o encoder lendo zero)
V_RE           = 0.25   # m/s -- velocidade da re
K_RE           = 0.075  # u por m/s de erro -- 1/3 de KP: o servos.py integra a re 3 vezes mais rapido
ACELERADOR_RE_MAX = 12.0   # graus -- teto do acelerador na re
D_RE_MAX       = 2.0    # m -- maior distancia da re (inclui desfazer o arco)
T_RE_MAX       = 16.0   # s -- maior tempo da re
T_PARAR        = 4.0    # s -- espera o carro parar antes de trocar de marcha
V_PARADO       = 0.05   # m/s -- abaixo disto conta como parado
T_RETOMADA     = 0.3    # s -- depois de voltar para a frente, tempo para a visao ter quadro novo
V_RETOMADA     = 0.5    # m/s -- teto de velocidade depois de reencontrar a fita, ate andar D_PROGRESSO nela
MAX_BUSCAS     = 3      # buscas seguidas sem andar D_PROGRESSO na fita: desiste (ex.: fita acabou)
D_PROGRESSO    = 2.0    # m -- andou isto seguindo a fita: zera a contagem de buscas
MIN_PIXELS_BUSCA = 150  # pixels usados para aceitar a fita durante a busca (mais exigente: nao confundir com porta ou caixa)
TRECHO_BUSCA   = 0.25   # m -- trecho minimo de fita para aceitar durante a busca
CODIGO_BUSCA = {None: 0, 'arco': 1, 're_parando': 2, 're': 3, 're_saindo': 4, 'retomando': 5, 'desistiu': 6}   # coluna busca do lateral.csv

########################################
# PARAMETROS [VIDEO] taxas e cores do quadro da GUI
#   vermelho = amarelo ignorado | verde = pixels usados | magenta = fita ajustada | branco = eixo do carro | ciano = FAIXA_VISAO
########################################
VIDEO_HZ       = 10.0   # Hz -- quadros do video; a compressao so roda com a GUI conectada
GRAVA_HZ       = 2.0    # Hz -- quadros guardados por segundo; vao para logs/<corrida>/quadros/ depois que o carro para
GRAVA_VIDEO_HZ = 10.0   # Hz -- quadros do mp4; e tambem a velocidade de reproducao, entao use a taxa real da camera ou menos
COR_IGNORADO, COR_USADO = (0, 0, 255), (0, 255, 0)
COR_FITA, COR_EIXO, COR_FAIXA = (255, 0, 255), (255, 255, 255), (255, 255, 0)
BEV_ALCANCE    = 4.0    # m -- VIDEO_BEV: a vista de cima vai do eixo dianteiro ate aqui (alem de ~4 m uma linha da imagem vale 10 cm de chao: so borra)
BEV_LARGURA    = 1.5    # m -- VIDEO_BEV: vai de -BEV_LARGURA a +BEV_LARGURA ao lado do eixo
BEV_RES        = 0.02   # m por pixel da vista de cima (so 2 cm: a imagem nao tem mais que isso de chao por pixel a mais de 1,5 m)

########################################
# PARAMETROS [LOGS] telemetria
########################################
TELEMETRIA_HZ  = 10.0   # Hz -- linhas DATA para a GUI

########################################
# PARAMETROS [ESTADO] memoria compartilhada (nao e ajuste)
########################################
_estado = {}                          # memoria compartilhada entre as chamadas e as threads
_vdes_filt = AlphaFilter(alpha=1.0)   # alpha recalculado a cada chamada com car.dt

########################################
# CODIGO [VELOCIDADE] controle de velocidade (PD + feedforward), alvo, rampa, chave de direcao do radio, fita perdida
########################################
def _filtra_referencia(car, vdes_bruto):
	# devolve a referencia filtrada e a derivada dela
	if car.dt > 0:
		_vdes_filt.alpha = np.clip(car.dt / TAU_VDES, 0.0, 1.0)
	vdes_anterior = _vdes_filt.value
	vdes = _vdes_filt.filter(vdes_bruto)
	dvdes_dt = (vdes_bruto - vdes_anterior) / TAU_VDES
	return vdes, dvdes_dt

def _erro_velocidade(car, vdes):
	# referencia atrasada pela MESMA media movel do car.v: o P nao reage ao atraso do sensor
	vdes_ma = _estado.setdefault('vdes_ma', MovingAverage(n=car.v_filt.n))
	return vdes_ma.filter(vdes) - car.v

def _derivada_erro(car, erro):
	# derivada filtrada com TD/5: devolve a fase que a media movel tira
	if TD <= 0.0 or car.dt <= 0:
		return 0.0
	erro_ant = _estado.get('erro_ant', erro)
	derro_dt = _estado.get('derro', 0.0)
	b = car.dt / (TD / 5.0 + car.dt)
	derro_dt += b * ((erro - erro_ant) / car.dt - derro_dt)
	_estado['derro'], _estado['erro_ant'] = derro_dt, erro
	return derro_dt

def _derivada2_referencia(car, dvdes_dt):
	if TAU_FF <= 0.0 or car.dt <= 0:
		return 0.0
	dvdes_ant = _estado.get('dvdes_ant', dvdes_dt)
	_estado['dvdes_ant'] = dvdes_dt
	return (dvdes_dt - dvdes_ant) / car.dt

def controlador_longitudinal(car, vdes_bruto):
	vdes, dvdes_dt = _filtra_referencia(car, vdes_bruto)
	erro = _erro_velocidade(car, vdes)
	derro_dt = _derivada_erro(car, erro)
	d2vdes_dt2 = _derivada2_referencia(car, dvdes_dt)

	termo_p = KP * erro
	termo_d = KP * TD * derro_dt
	termo_ff = (dvdes_dt + TAU_FF * d2vdes_dt2) / K_FF
	u = termo_p + termo_d + termo_ff

	if V_GUARDA is not None and car.v > V_GUARDA:
		u = -1.0
	return float(np.clip(u, -1.0, 1.0))   # u < 0 baixa o acelerador (o carro so desacelera por atrito)

def _zera_lei():
	# freando: filtros e derivadas voltam a zero, a retomada nao parte de estado velho
	_vdes_filt.reset(0.0)
	if 'vdes_ma' in _estado:
		_estado['vdes_ma'].reset(0.0)
	for chave in ('derro', 'erro_ant', 'dvdes_ant'):
		_estado.pop(chave, None)

def _c_filtrada(car):
	# meia curvatura c [1/m, + = curva a esquerda] da fita prevista, filtrada (TAU_CURVATURA): a medida pula entre quadros. Serve ao limite de velocidade e ao feedforward
	c = _estado['fita'][2] if 'fita' in _estado else 0.0
	dt = max(car.t - _estado.get('t_curv', car.t), 0.0)
	_estado['t_curv'] = car.t
	_estado['c_filt'] = _estado.get('c_filt', c) + dt / (TAU_CURVATURA + dt) * (c - _estado.get('c_filt', c))
	return _estado['c_filt']

def _kappa_frente_sinal(car):
	# curvatura [1/m, + = esquerda] a frente dos cones (_curva_a_frente), filtrada com TAU_CURVATURA como a da fita. Uma vez por ciclo (o dt e do relogio)
	if _estado.get('t_kf') == car.t:
		return _estado['kf_filt']
	k = _estado.get('k_frente', 0.0)
	dt = max(car.t - _estado.get('t_kf', car.t), 0.0)
	_estado['t_kf'] = car.t
	_estado['kf_filt'] = _estado.get('kf_filt', k) + dt / (TAU_CURVATURA + dt) * (k - _estado.get('kf_filt', k))
	return _estado['kf_filt']

def _kappa_frente(car):
	return abs(_kappa_frente_sinal(car))

def _curvatura_frente(car):
	# curvatura [1/m, + = esquerda] para o feedforward e a antecipacao: com cones a do ajuste separado (a do Stanley e puxada para 0), com fita a medida
	return _kappa_frente_sinal(car) if GUIA == 'cones' else 2.0 * _c_filtrada(car)

def ff_curvatura(car):
	# esterco [rad, + = esquerda] que a curva pede em regime (bicicleta: atan(L*kappa)) dividido pelo ganho real do esterco (o carro faz ~70% do comandado). Zona morta em FF_KAPPA_MIN:
	# reta e curva muito aberta nao levam feedforward (c ruidoso; em 19/11 o feedforward sem zona morta piorou as retas no simulador)
	if not FF_CURVATURA:
		return 0.0
	kappa = _curvatura_frente(car)
	kappa = float(np.sign(kappa) * max(abs(kappa) - FF_KAPPA_MIN, 0.0))
	return float(np.clip(GANHO_FF_CURVATURA * np.arctan(L_CARRO * kappa) / G_ESTERCO, -FF_MAX, FF_MAX))

def _alvo_velocidade(car):
	# mais devagar quanto mais a direcao esterca (nunca mais rapido, mesmo com V_CURVA acima de V_REF)
	queda_max = max(V_REF - V_CURVA, 0.0)
	fracao_esterco = min(abs(getattr(car, 'st', 0.0)) / BATENTE, 1.0)
	v_alvo = V_REF - queda_max * fracao_esterco
	if VEL_POR_CURVATURA and not _novo():   # (no metodo novo o limite de curva vem do caminho: Leitura.v_max) a curvatura MEDIDA a frente avisa antes do esterco (que chega ~0,5 s depois): v^2 * kappa <= A_LAT_CURVA, com piso em V_CURVA
		kappa = _kappa_frente(car) if GUIA == 'cones' else abs(2.0 * _c_filtrada(car))   # c e a meia curvatura no eixo (y'' = 2c); a diferenca da curvatura de verdade pela inclinacao psi (< 3% ate 15 graus) fica de fora
		v_alvo = min(v_alvo, max(np.sqrt(A_LAT_CURVA / max(kappa, 1e-3)), V_CURVA))
	if _estado.get('buscas', 0) > 0:   # acabou de perder a fita: devagar ate andar D_PROGRESSO nela
		v_alvo = min(v_alvo, V_RETOMADA)
	return v_alvo

def _rampa_referencia(car, v_alvo):
	# a referencia anda ate o alvo com no maximo TAXA_RAMPA_V: o feedforward deriva duas vezes, degrau vira pico
	passo = TAXA_RAMPA_V * (car.t - _estado.get('t_vdes', car.t))
	vdes = _estado.get('vdes', 0.0)
	vdes += float(np.clip(v_alvo - vdes, -passo, passo))
	_estado['vdes'], _estado['t_vdes'] = vdes, car.t
	return vdes

def _direcao_em_auto(car):
	# chave de DIRECAO do radio (lida pelo Arduino): 1 = AUTO, 0 = RC. Em RC o car.set_steer ignora o Stanley e usa o radio;
	# radio desligado / sem sinal = pulso 0 = -1 = -20 graus (todo para a direita). Car sem a chave (testes) = AUTO
	return bool(getattr(car, 'sel_direcao', 1))

def _avisa_modo_direcao(car):
	# uma linha na saida a cada troca: e a primeira coisa a olhar quando o carro esterca sem motivo
	auto = _direcao_em_auto(car)
	if _estado.get('direcao_auto') == auto:
		return
	_estado['direcao_auto'] = auto
	if auto:
		print(f"DIRECAO em AUTO: o main.py esterca (t = {car.t:.1f} s)", flush=True)
	else:
		print(f"DIRECAO em RC: o RADIO esterca e o Stanley e IGNORADO (rc_direcao {getattr(car, 'rc_direcao', 0.0):+.2f}; -1.00 parado = radio sem sinal)"
		      f"{'. Carro PARADO ate a chave ir para AUTO' if EXIGE_DIRECAO_AUTO else ''} (t = {car.t:.1f} s)", flush=True)

def _t_medida_valida():
	# instante do quadro da ultima medida que valeu: com o filtro, a ultima que passou no portao (a ultima candidata pode ter sido ignorada)
	t = _estado.get('t_aceita', 0.0) if FILTRO_EKF else _estado['linha'][0]
	# com o mapa a medida e carimbada MAPA_ATRASO_CAMERA antes (instante da captura, para a previsao). "Ha quanto tempo sem medida" conta do carimbo do quadro:
	# sem esta soma o fuzzy via toda medida 0,2 s mais velha (fator mediano 0,72, carro 35% mais lento; analise/sim_curva_mapa.py)
	return t + (MAPA_ATRASO_CAMERA if (MAPA_CONES and GUIA == 'cones') else 0.0)

def _fita_perdida(car):
	longe_sem_fita = _estado.get('sem_fita', 0.0) > D_SEM_FITA
	tempo_sem_fita = _estado.get('visto') and car.t - _t_medida_valida() > T_SEM_FITA
	return longe_sem_fita or tempo_sem_fita

########################################
# CODIGO [FUZZY] supervisor fuzzy: confianca -> fator de velocidade. Pertinencias lineares por partes, regras com saida constante (Sugeno),
# peso da regra = minimo das pertinencias, saida = media ponderada. Entradas: incerteza do filtro, inovacao recente, pontos vistos, tempo sem medida valida.
########################################
def _sobe(x, a, b):
	return float(np.clip((x - a) / (b - a), 0.0, 1.0))   # 0 ate a, 1 de b em diante

def _desce(x, a, b):
	return 1.0 - _sobe(x, a, b)

def _tri(x, a, b, c):
	return min(_sobe(x, a, b), _desce(x, b, c))

def fator_confianca(sigma_e, nis, n_rel, t_sem, n_rej):
	# sigma_e [m] desvio do erro lateral | nis = media da distancia de Mahalanobis^2 das medidas (3 gl: ~3 se o filtro esta consistente)
	# n_rel 0..1 pontos vistos / pontos de referencia | t_sem [s] sem medida valida | n_rej medidas ignoradas seguidas
	baixa, media, alta = _desce(sigma_e, 0.03, 0.06), _tri(sigma_e, 0.03, 0.07, 0.12), _sobe(sigma_e, 0.08, 0.15)
	curto, medio, longo = _desce(t_sem, 0.15, 0.4), _tri(t_sem, 0.2, 0.5, 0.9), _sobe(t_sem, 0.6, 1.0)
	normal, alta_inovacao = _desce(nis, 4.0, 9.0), _sobe(nis, 5.0, 11.0)
	poucos, seguidas = _desce(n_rel, 0.3, 1.0), _sobe(n_rej, 1.0, 4.0)
	regras = ((min(baixa, curto, normal), 1.0), (media, 0.7), (alta, 0.3), (medio, 0.5), (longo, 0.0),
	          (alta_inovacao, 0.5), (poucos, 0.6), (seguidas, 0.2))
	soma = sum(w for w, _ in regras)
	return sum(w * y for w, y in regras) / soma if soma > 1e-9 else 0.0

def _fator_supervisor(car):
	P = _estado.get('P')
	sigma_e = float(np.sqrt(P[0, 0])) if (FILTRO_EKF and P is not None) else 0.0
	return fator_confianca(sigma_e, _estado.get('nis', 0.0), _estado.get('n_rel', 1.0), car.t - _t_medida_valida(), _estado.get('n_rej', 0))

########################################
# CODIGO [CONTROLE] control_func: o ciclo de controle; chama [VELOCIDADE], [FUZZY], [ADAS], [BUSCA]
########################################
def control_func(car):
	if MEDE_GUINADA or (EXIGE_DIRECAO_AUTO and not _direcao_em_auto(car)):   # calibrando a camera, ou o car.set_steer esta obedecendo ao radio: nao anda
		_zera_lei()
		_estado['vdes'], _estado['t_vdes'] = 0.0, car.t   # a rampa recomeca do zero quando a chave voltar para AUTO
		car.vref = 0.0
		car.set_u(-1.0)
		return
	if _novo():
		_controle_novo(car)
		return
	_atualiza_busca(car)
	modo = _estado.get('busca')
	if modo not in (None, 'arco'):
		_controle_manobra(car, modo)
		return
	_registra_trilha(car)
	v_alvo = V_BUSCA if modo == 'arco' else _alvo_velocidade(car)
	fuzzy = SUPERVISOR == 'fuzzy' and modo is None   # na busca (arco) o supervisor nitido de sempre
	fator = _fator_supervisor(car) if fuzzy else 1.0
	_estado['fator'] = fator
	partida = PARTIDA_LIVRE and modo is None and not _estado.get('partiu')   # 1a partida: o alvo nao cai pelo esterco nem pelo fator (so o freio abaixo de F_PARE)
	if partida and abs(getattr(car, 'v', 0.0)) >= V_PARTIDA:
		_estado['partiu'], partida = True, False
	vdes = _rampa_referencia(car, V_REF if partida else v_alvo * fator)
	frear = False
	if ADAS_ON:
		vdes, frear = _adas(car, vdes)
	if modo is None and (fator < F_PARE if fuzzy else _fita_perdida(car)):
		vdes, frear = 0.0, True
	if frear:
		_zera_lei()
	car.vref = vdes                           # so para o log e a GUI
	u = controlador_longitudinal(car, vdes)   # roda sempre: os filtros nao ficam velhos
	car.set_u(-1.0 if frear else u)

########################################
# CODIGO [ADAS] emergencia e camada suave pelo ultrassom
########################################
def _d_gatilho(v):
	# distancia que o carro precisa para parar a partir de v
	d_reacao = v * T_REACAO
	d_frenagem = v * v / (2.0 * A_FREIO)
	return d_reacao + d_frenagem + D_PARADA

def _v_cruzeiro(alcance):
	# maior velocidade cujo gatilho cabe no alcance do sensor
	raiz = np.sqrt(T_REACAO ** 2 + 2.0 * (alcance - D_PARADA) / A_FREIO)
	return A_FREIO * (-T_REACAO + raiz)

V_CRUZ = _v_cruzeiro(SONAR_ALCANCE)

def _distancia_sonar(car, s):
	# distancia atual [m]; inf = caminho livre
	d_lido, valido = _estado.get('sonar', (4.0, False))
	if valido:
		d = d_lido - SONAR_VIES
		s['ult'] = (car.t, d)
		return d
	t_ultima, d_ultima = s['ult']
	if car.t - t_ultima < T_SEGURA_ECO and d_ultima < D_SEGURA_ECO:
		return d_ultima
	return np.inf

def _mediana_distancia(car, s, d):
	# atualiza as janelas de leituras e devolve a distancia filtrada, descontada a margem de ruido
	novo_hist = [(car.t, d)] if np.isfinite(d) else []
	s['hist'] = [(t, x) for t, x in s['hist'] if car.t - t < JANELA_AP] + novo_hist
	s['buf'] = [(t, x) for t, x in s['buf'] if car.t - t < JANELA_MEDIANA] + [(car.t, d)]
	return float(np.median([x for _, x in s['buf']])) - 2.0 * SONAR_RUIDO

def _velocidade_aproximacao(s, v):
	# -inclinacao da reta d(t): (v_ap, v_lider). Sem leituras suficientes: (0, None)
	h = s['hist']
	if len(h) < 4 or h[-1][0] - h[0][0] < 0.5 * JANELA_AP:
		return 0.0, None
	tt, dd = np.array(h).T
	v_ap = -float(np.polyfit(tt - tt[-1], dd, 1)[0])
	return v_ap, max(v - v_ap, 0.0)

def _atualiza_emergencia(s, d, v, v_gatilho):
	if not s['frear'] and v > 0.05 and d < _d_gatilho(v_gatilho):
		s['frear'] = True
	elif s['frear'] and d > D_LIBERA and d > _d_gatilho(v) + 0.3:
		s['frear'] = False

def _alvo_suave(vdes, d, v, v_lider):
	if not np.isfinite(d):
		return min(vdes, V_CRUZ)
	v_frenagem = float(np.sqrt(2.0 * A_PLAN * max(d - D_PARADA, 0.0)))
	alvo = min(vdes, V_CRUZ, v_frenagem)
	if v_lider is not None and v_lider > V_LIDER_MIN:
		d_desejada = D_PARADA + TH_GAP * v
		alvo = min(alvo, v_lider + K_ACC * (d - d_desejada))
	return alvo

def _adas(car, vdes):
	# devolve (vdes, frear); o sensor chega em _estado['sonar'] = (d, valid) a cada ciclo
	s = _estado.setdefault('adas', dict(buf=[], hist=[], frear=False, v_out=0.0, ult=(-1e9, 0.0)))
	d = _mediana_distancia(car, s, _distancia_sonar(car, s))
	v = max(car.v, 0.0)
	v_ap, v_lider = _velocidade_aproximacao(s, v)
	_atualiza_emergencia(s, d, v, max(v, v_ap))   # o gatilho vale para o mais rapido dos dois
	if s['frear']:
		s['v_out'] = 0.0
		_estado['adas_cod'] = 2
		return 0.0, True
	alvo = _alvo_suave(vdes, d, v, v_lider)
	s['v_out'] = min(alvo, s['v_out'] + TAXA_RAMPA_V * max(car.dt, 0.0))   # sobe devagar, desce na hora
	_estado['adas_cod'] = 1 if s['v_out'] < vdes - 1e-3 else 0
	return s['v_out'], False

########################################
# CODIGO [FITA] cor: pixels amarelos (HSV, filtro relativo, classificador)
########################################
def _hsv(img):
	# matiz, saturacao e valor de uma imagem BGR, na escala do OpenCV
	arr = img.astype(np.float32)
	b, g, r = arr[..., 0], arr[..., 1], arr[..., 2]
	valor = np.maximum(np.maximum(r, g), b)
	delta = valor - np.minimum(np.minimum(r, g), b)
	d = np.maximum(delta, 1e-5)
	matiz_r = (30.0 * (g - b) / d) % 180.0
	matiz_g = 30.0 * ((b - r) / d + 2.0)
	matiz_b = 30.0 * ((r - g) / d + 4.0)
	matiz = np.where(valor == r, matiz_r, np.where(valor == g, matiz_g, matiz_b))
	saturacao = 255.0 * delta / np.maximum(valor, 1e-5)
	return matiz, saturacao, valor, delta

def _sem_pixels_isolados(m):
	# exige vizinho amarelo na horizontal e na vertical
	limpa = m.copy()
	limpa[:, 1:-1] &= m[:, :-2] | m[:, 2:]
	limpa[1:-1, :] &= m[:-2, :] | m[2:, :]
	return limpa

def _amarelo_acima_do_chao(img):
	# o reflexo soma branco aos 3 canais: a saturacao despenca, mas min(R,G) - B continua acima do chao
	arr = img.astype(np.float32)
	b, g, r = arr[..., 0], arr[..., 1], arr[..., 2]
	amarelidade = np.minimum(r, g) - b
	return amarelidade - np.median(amarelidade, axis=1, keepdims=True)

def _mascara_classificador(img):
	# so os pixels que passam num filtro frouxo vao ao classificador (tipicamente poucos %): a conta e um produto de 6 numeros por pixel
	relativo = _amarelo_acima_do_chao(img)
	vv, uu = np.nonzero((relativo >= CLF_REL_PREFILTRO) & (img.max(axis=2) >= V_MIN))
	mascara = np.zeros(relativo.shape, bool)
	if len(vv):
		px = img[vv, uu].astype(np.float32)
		matiz, saturacao, valor, _ = _hsv(px)
		x = np.column_stack([relativo[vv, uu], np.minimum(px[:, 2], px[:, 1]) - px[:, 0], px[:, 2] - px[:, 1], saturacao, valor, matiz])
		logit = ((x - CLF_MU) / CLF_SD) @ CLF_W + CLF_B
		mascara[vv, uu] = logit >= np.log(CLF_P_MIN / (1.0 - CLF_P_MIN))
	return _sem_pixels_isolados(mascara)

def mascara_amarela(img):
	if CLASSIFICADOR_COR:
		return _mascara_classificador(img)
	matiz, saturacao, valor, delta = _hsv(img)
	if FILTRO_RELATIVO:
		amarelo = (_amarelo_acima_do_chao(img) >= AMARELO_REL_MIN) & (matiz >= H_MIN) & (matiz <= H_MAX_REL) & (valor >= V_MIN)
	else:
		amarelo = (delta > 0) & (matiz >= H_MIN) & (matiz <= H_MAX) & (saturacao >= S_MIN) & (valor >= V_MIN)
	return _sem_pixels_isolados(amarelo)

########################################
# CODIGO [CAMERA] camera -> chao (homografia pinhole)
########################################
def homografia(pixels, chao):
	# homografia por 4 pontos (DLT com H[2,2] = 1)
	A, b = [], []
	for (u, v), (x, y) in zip(pixels, chao):
		A += [[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]]
		b += [x, y]
	h = np.linalg.solve(np.array(A, float), np.array(b, float))
	return np.append(h, 1.0).reshape(3, 3)

def homografia_pinhole(guinada=None):
	# projeta 4 pontos do chao pela camera (altura, inclinacao pelo horizonte, foco pelo FOV) e calibra com eles. guinada [graus] None = GUINADA_CAMERA
	largura, altura = RESOLUCAO
	foco = (largura / 2.0) / np.tan(np.deg2rad(FOV_HORIZONTAL) / 2.0)
	inclinacao = np.arctan((altura / 2.0 - LINHA_HORIZONTE) / foco)
	b = np.deg2rad(GUINADA_CAMERA if guinada is None else guinada)   # guinada: gira os eixos da camera em torno da vertical (+ = esquerda)
	gira = np.array([[np.cos(b), -np.sin(b), 0.0], [np.sin(b), np.cos(b), 0.0], [0.0, 0.0, 1.0]])
	eixo_optico = gira @ np.array([np.cos(inclinacao), 0.0, -np.sin(inclinacao)])
	direita_img = gira @ np.array([0.0, -1.0, 0.0])
	baixo_img = gira @ np.array([-np.sin(inclinacao), 0.0, -np.cos(inclinacao)])
	chao = [(1.0, 0.3), (1.0, -0.3), (2.0, 0.6), (2.0, -0.6)]
	pixels = []
	for x, y in chao:
		P = np.array([x - X_CAMERA, y, -ALTURA_CAMERA])
		profundidade = P @ eixo_optico
		pixels.append((largura / 2.0 + foco * (P @ direita_img) / profundidade,
		               altura / 2.0 + foco * (P @ baixo_img) / profundidade))
	return homografia(pixels, chao)

H_CHAO = homografia_pinhole()

def no_chao(u, v):
	# pixel (coluna, linha) -> (x, y) no chao [m]; aceita numeros ou vetores
	x, y, z = H_CHAO @ np.vstack([np.ravel(u), np.ravel(v), np.ones(np.size(u))])
	if np.ndim(u):
		return x / z, y / z
	return float(x[0] / z[0]), float(y[0] / z[0])

########################################
# CODIGO [FITA] ajuste. A fita e um arco de circulo (reta = curvatura 0), escrito como
#   y = s + p*x + k*(x^2 + y^2)      circ = (s, p, k)
# E linear em (s, p, k): minimos quadrados direto, sem singularidade na reta (k = 0).
########################################
def _ransac(x, y, tentativas=60):
	# reta com mais pixels perto: acha a fita do zero mesmo com outras coisas amarelas no chao
	rng = np.random.default_rng(0)
	melhor, n_melhor = None, 0
	for i, j in rng.integers(len(x), size=(tentativas, 2)):
		if abs(x[j] - x[i]) < 0.05:
			continue
		inclinacao = (y[j] - y[i]) / (x[j] - x[i])
		n = np.count_nonzero(np.abs(y - y[i] - inclinacao * (x - x[i])) < JANELA_FINA)
		if n > n_melhor:
			melhor, n_melhor = (y[i] - inclinacao * x[i], inclinacao, 0.0), n
	return melhor

def _circulo(e, psi, c):
	# (s, p, k) do circulo que passa em (0, e) com inclinacao tan(psi) e y''/2 = c
	t = np.tan(psi)
	k = c / (1.0 + t * t + 2.0 * c * e)
	s = e - k * e * e
	p = t * (1.0 - 2.0 * k * e)
	return s, p, k

def _no_eixo(s, p, k):
	# (e, psi_e, c) do circulo em x = 0: raiz de k*y^2 - y + s = 0 perto de s; derivadas implicitas
	e = 2.0 * s / (1.0 + np.sqrt(max(1.0 - 4.0 * k * s, 0.0)))
	denominador = 1.0 - 2.0 * k * e
	t = p / denominador
	c = k * (1.0 + t * t) / denominador
	return e, np.arctan(t), c

def _distancia(circ, x, y):
	# distancia aproximada [m] de cada ponto ao circulo: |F| / |grad F|
	s, p, k = circ
	F = s + p * x + k * (x * x + y * y) - y
	grad_F = np.hypot(p + 2.0 * k * x, 2.0 * k * y - 1.0)
	return np.abs(F) / grad_F

def _ajusta_curvatura_fixa(xs, ys, k):
	# trecho curto nao determina a curvatura: fica k, ajusta so posicao e inclinacao
	p, s = np.polyfit(xs, ys - k * (xs * xs + ys * ys), 1)
	return s, p, k

def _trecho_determina_arco(xs):
	# trecho longo e espalhado (nao 2 montinhos)
	return np.ptp(xs) > TRECHO_CURVA and len(np.unique(np.round(xs, 1))) >= 4

def _ajusta_arco(xs, ys):
	# (s, p, k) livres, ou None se os pixels nao os determinam
	A = np.column_stack([np.ones_like(xs), xs, xs * xs + ys * ys])
	arco, _, posto, _ = np.linalg.lstsq(A, ys, rcond=None)
	return tuple(arco) if posto == 3 else None

def _refina_circulo(circ, x, y):
	# duas passadas: pixels perto da curva atual -> novo ajuste. Devolve (circ, perto) ou None
	for janela in (JANELA_FITA, JANELA_FINA):
		perto = _distancia(circ, x, y) < janela
		if np.count_nonzero(perto) < MIN_PIXELS:
			return None
		xs, ys = x[perto], y[perto]
		circ = _ajusta_curvatura_fixa(xs, ys, circ[2])
		if _trecho_determina_arco(xs):
			circ = _ajusta_arco(xs, ys) or circ
	return circ, perto

def _tira_paredes(mascara, topo):
	# o chao nunca sobe acima do horizonte; uma mancha que sobe (porta, perna, tenis amarrado na perna...) e vertical: tira a mancha inteira,
	# inclusive a base que cai abaixo do horizonte e que a homografia espalharia como se fosse uma linha no chao. Rotula em meia resolucao
	pequena = _erosao(_dilatacao(mascara[::2, ::2], 3, 3), 3, 3)   # fecha: junta os pedacos da mesma mancha
	rotulos, objetos = _rotula(pequena, oito=True)
	n = len(objetos)
	limite = (int(LINHA_HORIZONTE) - PAREDE_MARGEM - topo) // 2
	if n == 0 or limite <= 0:
		return mascara
	parede = np.isin(rotulos, np.unique(rotulos[:limite][rotulos[:limite] > 0]))
	return mascara & ~np.kron(parede, np.ones((2, 2), bool))[:mascara.shape[0], :mascara.shape[1]]

def _pixels_amarelos(img):
	# (colunas, linhas) dos pixels amarelos na FAIXA_VISAO, no maximo ~MAX_PIXELS
	altura = img.shape[0]
	linha_ini = int(altura * FAIXA_VISAO[0])
	linha_fim = int(altura * FAIXA_VISAO[1])
	topo = min(max(int(LINHA_HORIZONTE) - PAREDE_ALCANCE, 0), linha_ini) if PAREDE_ON else linha_ini   # olha acima do horizonte so para achar paredes
	mascara = mascara_amarela(img[topo:linha_fim])
	if PAREDE_ON:
		mascara = _tira_paredes(mascara, topo)
	vv, uu = np.nonzero(mascara[linha_ini - topo:])
	if len(uu) > MAX_PIXELS:
		passo = len(uu) // MAX_PIXELS + 1
		vv, uu = vv[::passo], uu[::passo]
	return uu, vv + linha_ini

def mede_fita(img, prevista):
	# (e, psi_e, c) da fita no eixo dianteiro, ou None. Usa todo pixel amarelo do chao: na fita picotada basta algum pedaco.
	# prevista = (e, psi_e, c) esperado agora (so contam pixels perto dele) ou None (acha do zero).
	uu, vv = _pixels_amarelos(img)
	if len(uu) < MIN_PIXELS:
		return None
	x, y = no_chao(uu, vv)
	no_alcance = (x > 0.0) & (x < X_MAX_VISAO)
	x, y, uu, vv = x[no_alcance], y[no_alcance], uu[no_alcance], vv[no_alcance]
	_estado['desenho'] = (uu, vv, None, None)
	if len(x) < MIN_PIXELS:
		return None
	circ = _ransac(x, y) if prevista is None else _circulo(*prevista)
	if circ is None:
		return None
	if _estado.get('busca') is not None and prevista is None:
		circ = (circ[0], circ[1], _estado['fita'][2])   # reencontrando na curva: parte da curvatura conhecida, a reta do RANSAC erra psi_e
	ajuste = _refina_circulo(circ, x, y)
	if ajuste is None:
		return None
	circ, perto = ajuste
	_estado['desenho'] = (uu, vv, perto, circ)
	if RMS_MAX_FITA > 0 and np.sqrt(np.mean(_distancia(circ, x[perto], y[perto]) ** 2)) > RMS_MAX_FITA:
		return None   # pixels largos demais em torno da curva: nao e fita
	e, psi, c = _no_eixo(*circ)
	return float(e), float(psi), float(np.clip(c, -C_MAX, C_MAX))

def _medida_confiavel():
	# durante a busca so aceita trecho longo com muitos pixels
	uu, vv, perto, _ = _estado['desenho']
	if np.count_nonzero(perto) < MIN_PIXELS_BUSCA:
		return False
	x, _ = no_chao(uu[perto], vv[perto])
	return np.ptp(x) >= TRECHO_BUSCA

########################################
# CODIGO [CONES] corredor de cones. Cada cone vira um ponto no chao pelo pe da caixa (no_chao); as duas fileiras sao arcos paralelos
#   y = s_lado + p*x + k*(x^2 + y^2)     (mesmos p e k, s diferente: linear em s_esq, s_dir, p, k)
# e o corredor e o arco do meio: sai o mesmo (e, psi_e, c) da fita, e o resto da lei (previsao, Stanley, freio) nao muda.
########################################

def _f_lab(t):
	return np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)

def _lab(faixa_bgr):
	# (L, a, b) de cada pixel
	r, g, b = (_LINEAR[faixa_bgr[..., canal]] for canal in (2, 1, 0))
	x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
	y = 0.2126 * r + 0.7152 * g + 0.0722 * b
	z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
	fx, fy, fz = _f_lab(x), _f_lab(y), _f_lab(z)
	return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)

def mascaras_cones(faixa_bgr):
	# (vermelho, verde) booleanas. O matiz do vermelho (b entre a*tan(8) e a*tan(48)) evita o trigonometrico por pixel
	L, a, b = _lab(faixa_bgr)
	tan_min, tan_max = np.tan(np.deg2rad(CONE_ANG_VERM[0])), np.tan(np.deg2rad(CONE_ANG_VERM[1]))
	vermelho = (a >= CONE_A_VERM) & (b >= a * tan_min) & (b <= a * tan_max) & (L >= CONE_L_MIN)
	verde = (a <= -CONE_A_VERDE) & (L >= CONE_L_MIN)
	return vermelho, verde

# Morfologia e componentes conexas em numpy puro (o Pi nao tem scipy). Iguais ao scipy.ndimage com borda 0 e rotulos na ordem do 1o pixel:
# analise/testa_morfologia.py confere contra o scipy.
def _desloca(m, dy, dx):
	# out[i, j] = m[i + dy, j + dx]; fora da imagem = False
	h, w = m.shape
	out = np.zeros_like(m)
	i0, i1, j0, j1 = max(-dy, 0), min(h, h - dy), max(-dx, 0), min(w, w - dx)
	if i0 < i1 and j0 < j1:
		out[i0:i1, j0:j1] = m[i0 + dy:i1 + dy, j0 + dx:j1 + dx]
	return out

def _erosao(m, h, w):
	# elemento h x w de uns, centro em (h//2, w//2)
	out = np.ones_like(m)
	for a in range(h):
		for b in range(w):
			out &= _desloca(m, a - h // 2, b - w // 2)
	return out

def _dilatacao(m, h, w):
	out = np.zeros_like(m)
	for a in range(h):
		for b in range(w):
			out |= _desloca(m, -(a - h // 2), -(b - w // 2))
	return out

def _rotula(mascara, oito=False):
	# componentes conexas (4 vizinhos; 8 com oito=True): (rotulos 1..n, [(fatia_y, fatia_x) de cada rotulo]). Une trechos horizontais ("runs") da
	# linha de cima com os da de baixo: o laco de Python anda nos trechos (centenas), nao nos pixels
	h, w = mascara.shape
	p = np.zeros((h, w + 2), np.int8)
	p[:, 1:-1] = mascara
	d = np.diff(p, axis=1)
	ys, xi = np.nonzero(d == 1)
	xf = np.nonzero(d == -1)[1]
	n = len(ys)
	pai = list(range(n))

	def raiz(i):
		while pai[i] != i:
			pai[i] = pai[pai[i]]
			i = pai[i]
		return i
	linha = np.searchsorted(ys, np.arange(h + 1))
	folga = 1 if oito else 0
	for y in range(1, h):
		a0, a1, b0, b1 = linha[y - 1], linha[y], linha[y], linha[y + 1]
		i = a0
		for j in range(b0, b1):
			while i < a1 and xf[i] + folga <= xi[j]:
				i += 1
			k = i
			while k < a1 and xi[k] < xf[j] + folga:
				rk, rj = raiz(k), raiz(j)
				if rk != rj:
					pai[max(rk, rj)] = min(rk, rj)
				k += 1
	rotulos = np.zeros((h, w), np.int32)
	novo, caixas = {}, []
	for r in range(n):
		raiz_r = raiz(r)
		if raiz_r not in novo:
			novo[raiz_r] = len(novo) + 1
			caixas.append([ys[r], ys[r], xi[r], xf[r]])
		c = caixas[novo[raiz_r] - 1]
		c[0], c[1], c[2], c[3] = min(c[0], ys[r]), max(c[1], ys[r]), min(c[2], xi[r]), max(c[3], xf[r])
		rotulos[ys[r], xi[r]:xf[r]] = novo[raiz_r]
	return rotulos, [(slice(int(c[0]), int(c[1]) + 1), slice(int(c[2]), int(c[3]))) for c in caixas]

def _limpa_mascara(mascara):
	# abre (tira ruido de 1 a 2 pixels) e fecha (junta a faixa clara do cone, o reflexo, ao corpo)
	return _erosao(_dilatacao(_dilatacao(_erosao(mascara, 2, 2), 2, 2), 3, 3), 3, 3)

def _cortes_por_apice(mancha):
	# cones em fila que se afasta se sobrepoem na imagem (a contagem de pixels por coluna nao tem vale), mas cada um tem um apice:
	# cortamos no ponto mais baixo do contorno de cima entre dois apices, se o vale tem CONE_VALE_PX ou mais abaixo dos dois
	topo = np.where(mancha.any(0), mancha.argmax(0), mancha.shape[0]).astype(float)
	apices = [x for x in range(len(topo)) if topo[x] <= topo[max(x - 2, 0):x + 3].min() and (x == 0 or topo[x] < topo[x - 1] or topo[x] < topo[min(x + 1, len(topo) - 1)])]
	cortes = []
	for p, q in zip(apices[:-1], apices[1:]):
		if q - p < 3:
			continue
		vale = p + int(np.argmax(topo[p:q + 1]))
		if topo[vale] - max(topo[p], topo[q]) >= CONE_VALE_PX and vale - (cortes[-1] if cortes else 0) >= 3:
			cortes.append(vale)
	return cortes

def _cortes_entre_cones(mancha):
	# colunas onde cortar uma mancha que junta cones vizinhos: pelo perfil de largura e pelos apices
	return sorted(set(_cortes_pelo_perfil(mancha.sum(0))) | set(_cortes_por_apice(mancha)))

def _cortes_pelo_perfil(coluna):
	# coluna[x] = pixels da mascara na coluna x: um cone e um triangulo (um pico) e entre dois cones colados o perfil cai a ~50% do menor pico
	c = np.convolve(coluna.astype(float), np.ones(3) / 3.0, mode='same')
	picos = [x for x in range(1, len(c) - 1) if c[x] >= c[x - 1] and c[x] > c[x + 1] and c[x] >= 0.4 * c.max()]
	fundidos = []
	for p in picos:
		if fundidos and p - fundidos[-1] < 3:
			fundidos[-1] = p if c[p] > c[fundidos[-1]] else fundidos[-1]
		else:
			fundidos.append(p)
	cortes = []
	for p, q in zip(fundidos[:-1], fundidos[1:]):
		vale = p + int(np.argmin(c[p:q + 1]))
		if c[vale] <= CONE_VALE_MAX * min(c[p], c[q]) and vale - (cortes[-1] if cortes else 0) >= 3:
			cortes.append(vale)
	return cortes

def _cone_da_mancha(mancha, cor, u0, v0):
	# caixa justa da mancha, ou None se nao tem forma de cone. u0, v0 = canto da mancha na imagem
	linhas, colunas = np.nonzero(mancha.any(1))[0], np.nonzero(mancha.any(0))[0]
	if len(linhas) == 0:
		return None
	mancha = mancha[linhas[0]:linhas[-1] + 1, colunas[0]:colunas[-1] + 1]
	largura = mancha.shape[1]
	area = int(mancha.sum())
	# posicao pelo APICE: o centro do cone e a coluna do apice e o pe e onde a mascara termina nela. Num pedaco cortado de uma fila de
	# cones a caixa inclui a base do vizinho (mais perto), e o pe e o centro da caixa saem errados
	coluna = int(np.median(np.nonzero(mancha[0])[0]))
	altura = mancha.shape[0] if mancha[:, coluna].all() else int(np.argmin(mancha[:, coluna]))
	if area < CONE_AREA_MIN or altura < CONE_ALTURA_MIN:
		return None
	if not CONE_RAZAO[0] <= altura / largura <= CONE_RAZAO[1] or area / (altura * largura) < CONE_PREENCH_MIN:
		return None
	u, v = u0 + colunas[0], v0 + linhas[0]
	return dict(cor=cor, u=u + coluna + 0.5, v_pe=v + altura, u0=u, v0=v, largura=largura, altura=altura)

def _cones_da_mascara(mascara, cor, linha0):
	rotulos, objetos = _rotula(_limpa_mascara(mascara))
	cones = []
	for i, (ys, xs) in enumerate(objetos, start=1):
		mancha = rotulos[ys, xs] == i
		limites = [0] + _cortes_entre_cones(mancha) + [mancha.shape[1]]
		for a, b in zip(limites[:-1], limites[1:]):
			cone = _cone_da_mancha(mancha[:, a:b], cor, xs.start + a, ys.start + linha0)
			if cone is not None:
				cones.append(cone)
	return cones

def detecta_cones(img):
	# lista de cones (dicts com cor, u, v_pe, caixa) na imagem BGR
	linha0, linha1 = CONE_LINHAS
	vermelho, verde = mascaras_cones(img[linha0:linha1])
	return _cones_da_mascara(vermelho, 'vermelho', linha0) + _cones_da_mascara(verde, 'verde', linha0)

def _cones_no_chao(cones):
	# (x, y, verde) de cada cone ao alcance, no frame do eixo dianteiro. O lado de cada cor NAO e fixo: o ajuste descobre (ver _ajusta_fileiras)
	if not cones:
		return np.zeros(0), np.zeros(0), np.zeros(0, bool)
	x, y = no_chao([c['u'] for c in cones], [c['v_pe'] for c in cones])
	verde = np.array([c['cor'] == 'verde' for c in cones])
	ao_alcance = np.isfinite(x) & (x > 0.2) & (x < X_MAX_CONES)
	return x[ao_alcance], y[ao_alcance], verde[ao_alcance]

def _ajusta_fileiras(x, y, verde, k_fixo, previsto=None, peso_k=None):
	peso_k = PESO_K if peso_k is None else peso_k
	# minimos quadrados com peso 1/x^2 (1 pixel de erro no pe vale x^2 metros). (s_verde, s_vermelho, p, k): uma fileira por COR, com p e k
	# em comum; s de uma cor sem cone = None. k fica em k_fixo se os cones nao determinam a curvatura (poucos, ou num trecho curto)
	ha_esq, ha_dir = verde.any(), (~verde).any()
	k_livre = len(x) >= CONE_MIN_CURVA and np.ptp(x) >= TRECHO_CONES
	r2 = x * x + y * y
	colunas = ([verde.astype(float)] if ha_esq else []) + ([(~verde).astype(float)] if ha_dir else []) + [x] + ([r2] if k_livre else [])
	A, alvo = np.column_stack(colunas), y if k_livre else y - k_fixo * r2
	peso = 1.0 / np.maximum(x, 0.5) ** 2
	A, alvo = A * peso[:, None], alvo * peso
	if k_livre:   # a priori fraca: a curvatura fica perto da prevista, a menos que os cones peçam outra (o ruido dela cresce com x^2 no eixo)
		linha_k = np.zeros(A.shape[1])
		linha_k[-1] = peso_k
		A, alvo = np.vstack([A, linha_k]), np.append(alvo, peso_k * k_fixo)
	if previsto is not None and abs(previsto[2]) < K_PRIOR_MAX:   # a previsao do odometro (centro do corredor) segura a inclinacao e a posicao quando os cones sao poucos ou tortos
		s_prev, p_prev, _ = previsto
		coluna_p = int(ha_esq) + int(ha_dir)
		if PESO_P > 0:
			linha_p = np.zeros(A.shape[1])
			linha_p[coluna_p] = PESO_P
			A, alvo = np.vstack([A, linha_p]), np.append(alvo, PESO_P * p_prev)
		if PESO_S > 0 and ha_esq and ha_dir:
			linha_s = np.zeros(A.shape[1])
			linha_s[:2] = 0.5 * PESO_S
			A, alvo = np.vstack([A, linha_s]), np.append(alvo, PESO_S * s_prev)
	solucao, _, posto, _ = np.linalg.lstsq(A, alvo, rcond=None)
	if posto < A.shape[1]:
		return None
	s_verde, s_vermelho = (solucao[0] if ha_esq else None), (solucao[int(ha_esq)] if ha_dir else None)
	return s_verde, s_vermelho, solucao[int(ha_esq) + int(ha_dir)], (solucao[-1] if k_livre else k_fixo)

def _fora_das_fileiras(x, y, verde, ajuste):
	# distancia [m] de cada cone a sua fileira
	s_verde, s_vermelho, p, k = ajuste
	s = np.where(verde, s_verde if s_verde is not None else 0.0, s_vermelho if s_vermelho is not None else 0.0)
	return _distancia((s, p, k), x, y)

def ajusta_corredor(x, y, verde, k_fixo, previsto=None, peso_k=None):
	# duas passadas: a segunda sem os cones longe das fileiras (cone de outro corredor, mancha verde no chao). None se nao ha cones
	usa = np.ones(len(x), bool)
	for _ in range(2):
		if np.count_nonzero(usa) < CONE_MIN_PONTOS or np.ptp(x[usa]) < CONE_MIN_TRECHO:
			return None
		ajuste = _ajusta_fileiras(x[usa], y[usa], verde[usa], k_fixo, previsto, peso_k)
		if ajuste is None:
			return None
		usa = _fora_das_fileiras(x, y, verde, ajuste) < JANELA_CONES
	return ajuste if np.count_nonzero(usa) >= CONE_MIN_PONTOS and np.ptp(x[usa]) >= CONE_MIN_TRECHO else None

def _arco_do_meio(ajuste):
	# ((s, p, k) do centro, largura medida ou None). O lado de cada cor sai do ajuste (s_verde > s_vermelho: verde a esquerda) e fica
	# guardado. Com uma cor so: centro a meia largura (a ultima medida) dela, para o lado onde essa cor esteve da ultima vez
	# Fileiras CONCENTRICAS (mesmos p, k; s diferente): raio rho = (1/2k)*q, q = sqrt(1 + p^2 - 4*k*s). O centro tem o raio MEDIO, nao o s medio: a media dos s
	# erra k*ds^2/(q_v+q_r)^2 (7 cm a R 2,5 m, corredor de 1,2 m; analise/leitura_local.py). Formas estaveis em k -> 0 (viram a media / a meia largura).
	s_verde, s_vermelho, p, k = ajuste
	q = lambda s: np.sqrt(max(1.0 + p * p - 4.0 * k * s, 1e-6))
	if s_verde is not None and s_vermelho is not None:
		_estado['verde_esquerda'] = bool(s_verde > s_vermelho)
		qv, qr = q(s_verde), q(s_vermelho)
		return ((s_verde + s_vermelho) / 2.0 + k * (s_verde - s_vermelho) ** 2 / (qv + qr) ** 2, p, k), 2.0 * abs(s_verde - s_vermelho) / (qv + qr)
	largura = _estado.get('largura', LARGURA_CORREDOR)
	s_um = s_verde if s_verde is not None else s_vermelho
	sinal = 1.0 if (s_verde is not None) == _estado.get('verde_esquerda', True) else -1.0   # +1: o centro tem s MENOR que o da fileira vista
	return (s_um - sinal * largura * q(s_um) / 2.0 - k * largura ** 2 / 4.0, p, k), None

def _atualiza_largura(largura):
	if largura is not None and 0.4 < largura < 2.5:
		_estado['largura'] = (1.0 - LARGURA_FILTRO) * _estado.get('largura', largura) + LARGURA_FILTRO * largura

def _curva_a_frente(x, y, verde):
	# VEL_POR_CURVATURA com cones: curvatura [1/m] do corredor para o limite de velocidade, de um ajuste SEPARADO com a priori fraca (PESO_K_FRENTE).
	# A do Stanley e puxada para 0 (CURVA_PRIOR_ZERO) e numa curva de raio 1,5 m le ~0,1 da verdade: o freio nunca disparava (analise/sim_curva_mapa.py, 26/11).
	# Na reta esta pode ver arco falso: o erro e frear a toa (mais devagar), nao bater
	if not (VEL_POR_CURVATURA or FF_CURVATURA or ANTECIPA_DIRECAO) or len(x) < CONE_MIN_CURVA or np.ptp(x) < TRECHO_CONES:
		return   # poucos cones (dentro da curva): a curvatura nao e medida, fica a ultima
	ajuste = ajusta_corredor(x, y, verde, 0.0, None, PESO_K_FRENTE)
	if ajuste is not None:
		_estado['k_frente'] = float(np.clip(2.0 * ajuste[3], -2.0 * C_MAX, 2.0 * C_MAX))   # com sinal: + = curva a esquerda

def mede_cones(img, prevista):
	# (e, psi_e, c) do CENTRO do corredor no eixo dianteiro, ou None (mesmo contrato do mede_fita)
	cones = detecta_cones(img)
	_estado['desenho_cones'] = (cones, None)
	x, y, verde = _cones_no_chao(cones)
	_curva_a_frente(x, y, verde)
	return _corredor_dos_cones(x, y, verde, prevista, cones)

def _corredor_dos_cones(x, y, verde, prevista, cones):
	# o corredor dos cones (x, y no eixo dianteiro; verde = cor) e as mesmas checagens, para o quadro sozinho ou para o mapa. cones = so o desenho
	previsto = _circulo(*prevista) if prevista is not None else None   # (s, p, k) do centro, pela previsao do odometro
	k_prior = 0.0 if (CURVA_PRIOR_ZERO or previsto is None) else previsto[2]
	ajuste = ajusta_corredor(x, y, verde, k_prior, previsto)
	if ajuste is None:
		return None
	arco, largura = _arco_do_meio(ajuste)
	if largura is not None and not 0.4 < largura < 2.5:   # cone de outro corredor ou falso positivo: nao e o corredor
		return None
	e, psi, c = _no_eixo(*arco)
	_atualiza_largura(largura)
	_estado['desenho_cones'] = (cones, arco)
	return float(e), float(psi), float(np.clip(c, -C_MAX, C_MAX))

def mede_guia(img, prevista, t_quadro=None):
	if GUIA == 'cones':
		return mede_cones_mapa(img, prevista, t_quadro) if MAPA_CONES and t_quadro is not None else mede_cones(img, prevista)
	return mede_fita(img, prevista)

def _pontos_relativos():
	# 0..1: pixels de fita (ou cones) que a ultima medida usou, em relacao a "muitos" (para o supervisor fuzzy)
	if GUIA == 'cones':
		n = _estado['n_mapa'] if MAPA_CONES and 'n_mapa' in _estado else len(_estado['desenho_cones'][0])
		return min(n / PTS_REF_CONES, 1.0)
	perto = _estado['desenho'][2]
	return 0.0 if perto is None else min(np.count_nonzero(perto) / PTS_REF_FITA, 1.0)

########################################
# CODIGO [MAPA] pose e mapa local de cones. O cone e fixo no mundo: guardado no referencial do odometro, continua valendo quando sai do campo
# da camera (so 1 cone a vista junto da parede, cones laterais fora do quadro). Rumo = integral do giroscopio (analise/testa_estacionaridade.py)
########################################
_trava_pose = threading.Lock()

def _atualiza_pose(car):
	# pose do eixo dianteiro no referencial da partida, uma vez por ciclo. Rumo: giroscopio menos o vies medido parado (sem giroscopio: o w do car.py);
	# distancia: odometro. O historico (t, rumo, x, y) deixa a visao pedir a pose do instante em que o quadro foi captado
	p = _estado.setdefault('pose', dict(t=car.t, th=0.0, xr=0.0, yr=0.0, bias=0.0, hist=deque(maxlen=600)))
	dt = car.t - p['t']
	p['t'] = car.t
	if not 0.0 < dt < 0.5:
		if dt >= 0.5 and _novo():   # buraco no odometro: o metodo novo descarta mapa, ancora e caminhos (as duas threads comparam o contador com o ultimo visto)
			_estado['t_salto'] = car.t   # antes do contador: quem le o contador novo ja ve este instante
			_estado['saltos'] = _estado.get('saltos', 0) + 1
			print(f"CAMINHO NOVO: ciclo de {dt:.2f} s, mapa descartado (t = {car.t:.1f} s)", flush=True)
		return
	w_giro = getattr(car, 'w_imu', np.nan)
	if np.isfinite(w_giro):
		if abs(car.v) < 0.02 and abs(w_giro - p['bias']) < MAPA_BIAS_MAX:   # parado E sem girar: carro girado na mao nao e vies
			p['bias'] += MAPA_BIAS_ALFA * (w_giro - p['bias'])
		w = w_giro - p['bias']
	else:
		w = getattr(car, 'w', 0.0)
		if _novo() and not _estado.get('sem_giro'):   # sem giroscopio o metodo novo nao anda ate o fim da corrida
			_estado['sem_giro'] = True
			print(f"CAMINHO NOVO: SEM GIROSCOPIO, carro parado ate o fim da corrida (t = {car.t:.1f} s)", flush=True)
	p['th'] += w * dt
	v = max(car.v, 0.0)
	p['xr'] += v * np.cos(p['th']) * dt
	p['yr'] += v * np.sin(p['th']) * dt
	with _trava_pose:
		p['hist'].append((car.t, p['th'], p['xr'] + L_CARRO * np.cos(p['th']), p['yr'] + L_CARRO * np.sin(p['th'])))

def _pose_em(t):
	# (rumo, x, y) do eixo dianteiro em t, interpolado do historico; None sem historico
	with _trava_pose:
		h = np.array(_estado['pose']['hist'], float) if 'pose' in _estado else np.zeros((0, 4))
	if len(h) < 2:
		return None
	return tuple(float(np.interp(t, h[:, 0], h[:, i])) for i in (1, 2, 3))

def _mapa_no_carro(mapa, pose):
	# cones do mapa no referencial do eixo dianteiro na pose (rumo, x, y)
	th, xf, yf = pose
	dx, dy = mapa[:, 0] - xf, mapa[:, 1] - yf
	return np.cos(th) * dx + np.sin(th) * dy, -np.sin(th) * dx + np.cos(th) * dy

def _mapa_integra(x, y, verde, pose):
	# junta os cones do quadro (x, y no eixo dianteiro) ao mapa guardado em _estado['mapa'] (colunas: x, y no mundo, verde, peso, faltas)
	th, xf, yf = pose
	mapa = _estado.get('mapa', np.zeros((0, 5)))
	obs = np.column_stack([xf + np.cos(th) * x - np.sin(th) * y, yf + np.sin(th) * x + np.cos(th) * y]) if len(x) else np.zeros((0, 2))
	cor_m, cor_o = mapa[:, 2] > 0.5, np.asarray(verde, bool)
	dist = np.hypot(obs[:, None, 0] - mapa[None, :, 0], obs[:, None, 1] - mapa[None, :, 1])
	dist[cor_o[:, None] != cor_m[None, :]] = np.inf
	porta = MAPA_RAIO + MAPA_RAIO_X2 * np.asarray(x, float) ** 2
	casou_obs, casou_mapa = np.zeros(len(obs), bool), np.zeros(len(mapa), bool)
	_estado['mapa_res'] = residuos = []   # distancia de cada cone casado ao do mapa: mede o quanto a pose (rumo, atraso) bate (analise/replay_mapa.py)
	while dist.size and np.isfinite(dist).any():   # casamento um a um, o par mais proximo primeiro
		i, j = np.unravel_index(np.argmin(dist), dist.shape)
		if dist[i, j] >= porta[i]:
			break
		residuos.append(float(dist[i, j]))
		w = 1.0 / max(float(x[i]), 0.5) ** 2
		mapa[j, :2] = (mapa[j, :2] * mapa[j, 3] + obs[i] * w) / (mapa[j, 3] + w)
		mapa[j, 3], mapa[j, 4] = min(mapa[j, 3] + w, MAPA_W_MAX), 0.0
		casou_obs[i], casou_mapa[j] = True, True
		dist[i, :], dist[:, j] = np.inf, np.inf
	xm, ym = _mapa_no_carro(mapa, pose)
	devia_ver = (xm >= MAPA_VISIVEL_X[0]) & (xm <= MAPA_VISIVEL_X[1]) & (np.abs(np.arctan2(ym, np.maximum(xm, 1e-3))) < MAPA_VISIVEL_ANG)
	mapa[~casou_mapa & devia_ver, 4] += 1.0
	novos = [[*obs[i], float(cor_o[i]), 1.0 / max(float(x[i]), 0.5) ** 2, 0.0] for i in np.flatnonzero(~casou_obs)]
	mapa = np.vstack([mapa] + ([np.array(novos)] if novos else []))
	xm, ym = _mapa_no_carro(mapa, pose)
	fica = (mapa[:, 4] < MAPA_FALTAS) & (xm > -MAPA_ATRAS) & (xm < X_MAX_CONES + 1.0)
	mapa = mapa[fica]
	if len(mapa) > MAPA_MAX_CONES:   # nunca deve acontecer num corredor: guarda os mais perto
		xm, ym = _mapa_no_carro(mapa, pose)
		mapa = mapa[np.argsort(np.hypot(xm, ym))[:MAPA_MAX_CONES]]
	return mapa

def mede_cones_mapa(img, prevista, t_quadro):
	# como mede_cones, mas o corredor sai dos cones do mapa, na pose do instante em que o quadro foi captado (t_quadro - MAPA_ATRASO_CAMERA)
	cones = detecta_cones(img)
	_estado['desenho_cones'] = (cones, None)
	x, y, verde = _cones_no_chao(cones)
	pose = _pose_em(t_quadro - MAPA_ATRASO_CAMERA)
	if pose is None:   # primeiros ciclos, sem historico de pose: so este quadro
		return _corredor_dos_cones(x, y, verde, prevista, cones)
	_estado['mapa'] = _mapa_integra(x, y, verde, pose)
	xm, ym = _mapa_no_carro(_estado['mapa'], pose)
	vistos = (xm > MAPA_X_MIN) & (xm < X_MAX_CONES)
	_estado['n_mapa'] = int(vistos.sum())
	_curva_a_frente(xm[vistos], ym[vistos], _estado['mapa'][vistos, 2] > 0.5)
	# o quadro sozinho primeiro (o de sempre, com cones de uma observacao so); o mapa so entra quando o quadro nao da corredor. Replay de 17/11 (curva):
	# ajustando SO o mapa, cones perto repetidos e fora de lugar entortavam o arco (psi +64, -77 graus) e a medida sumia na curva
	def do_quadro():
		return _corredor_dos_cones(x, y, verde, prevista, cones)

	def do_mapa():
		medida = _corredor_dos_cones(xm[vistos], ym[vistos], _estado['mapa'][vistos, 2] > 0.5, prevista, cones)
		if medida is not None and prevista is not None and (abs(medida[0] - prevista[0]) > MAPA_PORTAO_E or abs(medida[1] - prevista[1]) > MAPA_PORTAO_PSI):
			return None   # o mapa discorda demais do que o carro ja sabia: nao e uma medida, e um mapa torto
		return medida
	if FONTE_UNICA_MAPA:
		medida = do_mapa()
		if REINICIA_MAPA:   # o quadro sozinho (sem previsao) so vigia o mapa: insistindo em discordar, o mapa e que esta errado e recomeca deste quadro
			q = _corredor_dos_cones(x, y, verde, None, cones)
			discorda = q is not None and (medida is None or abs(q[0] - medida[0]) > PORTAO_REINICIO_E or abs(q[1] - medida[1]) > PORTAO_REINICIO_PSI)
			_estado['n_discorda'] = _estado.get('n_discorda', 0) + 1 if discorda else 0
			if _estado['n_discorda'] >= REINICIA_MAPA:
				_estado['mapa'] = np.zeros((0, 5))
				_estado['mapa'] = _mapa_integra(x, y, verde, pose)
				_estado['n_discorda'] = 0
				_estado['n_reinicios'] = _estado.get('n_reinicios', 0) + 1
				_estado['fonte_mapa'] = 0
				return q
		_estado['fonte_mapa'] = 1 if medida is not None else 0
		return medida
	for fonte, mede in (((1, do_mapa), (0, do_quadro)) if MAPA_PRIMEIRO else ((0, do_quadro), (1, do_mapa))):
		medida = mede()
		if medida is not None:
			_estado['fonte_mapa'] = fonte
			return medida
	_estado['fonte_mapa'] = 0
	return None

########################################
# CODIGO [HORIZONTE] onde o chao some na imagem. Duas retas paralelas no chao se cruzam na linha do horizonte, e uma faixa de largura fixa
# tem largura em pixels = k*(linha - horizonte). Os dois resultados nao dependem de onde o carro esta nem de para onde aponta.
########################################
def _horizonte_dos_cones(cones):
	# linha onde as duas fileiras (uma reta u = a + b*v por cor) se cruzam, ou None
	por = {}
	for c in cones:
		por.setdefault(c['cor'], []).append((c['v_pe'], c['u']))
	fileiras = [np.array(p, float) for p in por.values() if len(p) >= 3 and np.ptp([q[0] for q in p]) >= 40]
	if len(fileiras) < 2:
		return None
	(b1, a1), (b2, a2) = (np.polyfit(f[:, 0], f[:, 1], 1) for f in fileiras[:2])
	return (a2 - a1) / (b1 - b2) if abs(b1 - b2) >= 0.3 else None

def _horizonte_da_fita(img):
	# acumula (linha, largura a meia altura da fita) e devolve a linha em que a reta largura x linha chega a zero, ou None
	uu, vv, perto, _ = _estado['desenho']
	if perto is None:
		return None
	uu, vv = uu[perto], vv[perto]
	ini = int(img.shape[0] * FAIXA_VISAO[0])
	amarelo = _amarelo_acima_do_chao(img[ini:int(img.shape[0] * FAIXA_VISAO[1])])
	pontos = _estado.setdefault('h_pontos', [])
	for linha in range(int(vv.min()), int(vv.max()) + 1, 6):
		colunas = uu[vv == linha]
		if len(colunas) == 0:
			continue
		u0 = int(np.median(colunas))
		a, b = max(u0 - 25, 0), min(u0 + 25, img.shape[1] - 1)
		perfil = amarelo[linha - ini, a:b]
		if len(perfil) < 12 or perfil.max() < 14:
			continue
		j = int(np.argmax(perfil))
		acima = perfil > perfil[j] / 2
		esq = dir = j
		while esq > 0 and acima[esq - 1]:
			esq -= 1
		while dir < len(acima) - 1 and acima[dir + 1]:
			dir += 1
		pontos.append((linha, dir - esq + 1))
	del pontos[:-600]
	if len(pontos) < 150:
		return None
	p = np.array(pontos, float)
	i = np.random.default_rng(0).integers(len(p), size=(1500, 2))
	ok = np.abs(p[i[:, 0], 0] - p[i[:, 1], 0]) > 40
	if ok.sum() < 100:
		return None
	incl = np.median((p[i[ok, 1], 1] - p[i[ok, 0], 1]) / (p[i[ok, 1], 0] - p[i[ok, 0], 0]))
	return -np.median(p[:, 1] - incl * p[:, 0]) / incl if 0.03 < incl < 0.15 else None   # fita de ~2 cm a 25 cm de altura: ~0,08

def _aprende_horizonte(img, medida):
	global LINHA_HORIZONTE, H_CHAO, CONE_LINHAS
	if GUIA == 'cones':
		h = _horizonte_dos_cones(_estado['desenho_cones'][0])
	elif medida is not None and _estado.get('n_linha', 0) % 5 == 0:
		h = _horizonte_da_fita(img)
	else:
		h = None
	estimativas = _estado.setdefault('h_est', [])
	if h is not None and H_FAIXA[0] < h < H_FAIXA[1]:
		estimativas.append(float(h))
		del estimativas[:-H_JANELA]
	if len(estimativas) >= H_MIN_AMOSTRAS and abs(np.median(estimativas) - LINHA_HORIZONTE) >= H_TROCA:
		LINHA_HORIZONTE = float(np.median(estimativas))
		H_CHAO = homografia_pinhole()
		CONE_LINHAS = (int(min(LINHA_HORIZONTE, 300)), CONE_LINHAS[1])

def mede_guinada_quadro(img, t_quadro):
	# MEDE_GUINADA: carro parado e paralelo a fita, entao o angulo dela no referencial do carro e zero. Lida com a camera suposta reta
	# (H_CHAO com guinada 0, trocado em corrida), a fita aparece com psi_e = -guinada: camera virada para a esquerda ve a fita apontando para a direita
	medida = mede_fita(img, None)
	if medida is not None:
		h = _horizonte_da_fita(img)
		_estado.setdefault('guinada', []).append((t_quadro, -np.degrees(medida[1]), medida[0], np.nan if h is None else h))

def processa_quadro(img, t_quadro):
	# mede a fita (ou o corredor) perto da prevista (ou do zero, se faz tempo que nao ve) e guarda em _estado['linha']
	if _novo():
		return _quadro_novo(img, t_quadro)
	_estado['t_img'] = t_quadro   # so para o painel BEV: o mapa tem de ser desenhado na pose em que o quadro foi captado, nao na de agora
	buscando = _estado.get('busca') is not None
	recente = not buscando and _estado.get('visto') and _estado.get('sem_fita', 0.0) < D_SEM_FITA
	medida = mede_guia(img, _estado.get('fita') if recente else None, t_quadro)
	if HORIZONTE_AUTO:
		_aprende_horizonte(img, medida)
	if medida is not None and abs(medida[0]) > (E_MAX_CONES if GUIA == 'cones' else E_MAX_FITA):   # o RANSAC achou outra coisa amarela / corredor longe demais
		medida = None
	if medida is not None and buscando and not _medida_confiavel():
		medida = None
	if medida is not None:
		t_medida = t_quadro - MAPA_ATRASO_CAMERA if (MAPA_CONES and GUIA == 'cones') else t_quadro   # a medida vale para o instante em que o quadro foi captado
		_estado['linha'], _estado['visto'] = (t_medida, *medida), True
		_estado['n_linha'] = _estado.get('n_linha', 0) + 1
		_estado['n_rel'] = _pontos_relativos()
	return medida

########################################
# CODIGO [DIRECAO] Stanley, previsao da fita entre quadros e fusao da medida (com o [EKF] quando a chave esta ligada)
########################################
def stanley(e, psi, v):
	return psi + np.arctan2(K_STANLEY * e, K_SOFT + max(v, 0.0))

def _anda_fita(e, psi, c, ds, delta):
	# a fita vista depois de o carro andar ds com esterco delta (> 0 = esquerda)
	tan_psi = np.tan(psi)
	tan_delta = np.tan(delta)
	deslocamento = ds * (tan_psi - tan_delta) + c * ds * ds   # a fita em x = ds vira o novo x = 0; a roda anda de lado
	e_novo = e + deslocamento
	giro_fita = np.arctan(tan_psi + 2.0 * c * ds)           # a fita vira (curva)
	giro_carro = ds * tan_delta / L_CARRO                   # o carro gira
	return e_novo, giro_fita - giro_carro

def _jacobiano(z, ds, delta):
	# derivada numerica de _anda_fita em (e, psi, c); c nao muda no passo
	F = np.eye(3)
	base = np.array(_anda_fita(z[0], z[1], z[2], ds, delta))
	for i in range(3):
		w = np.array(z, float)
		w[i] += 1e-4
		F[:2, i] = (np.array(_anda_fita(w[0], w[1], w[2], ds, delta)) - base) / 1e-4
	return F

def _ekf_prediz(z, P, ds, delta):
	F = _jacobiano(z, ds, delta)
	e, psi = _anda_fita(z[0], z[1], z[2], ds, delta)
	return np.array([e, psi, z[2]]), F @ P @ F.T + np.diag(np.square(Q_FILTRO)) * abs(ds)   # o processo so incha andando: parado, a crenca nao muda

def _ekf_atualiza(z, P, zm, R):
	# (z, P, d2, aceita). H = I (a visao mede os 3). d2 = distancia de Mahalanobis^2 da inovacao; passou de GATE_CHI2: nao entra
	R = np.diag(np.square(R))
	S = P + R
	y = np.asarray(zm, float) - z
	d2 = float(y @ np.linalg.solve(S, y))
	if d2 > GATE_CHI2:
		return z, P, d2, False
	K = P @ np.linalg.inv(S)
	I_K = np.eye(3) - K
	return z + K @ y, I_K @ P @ I_K.T + K @ R @ K.T, d2, True   # forma de Joseph: P continua simetrica e positiva

def _reinicia_filtro(t_quadro, zm, R):
	_estado.update(fita=tuple(zm), P=np.diag(np.square(R)), t_fita=t_quadro, sem_fita=0.0, t_aceita=t_quadro, n_rej=0, n_coerentes=0, cand=None)
	_estado['hist'] = deque([(t_quadro, np.array(zm, float), np.diag(np.square(R)))], maxlen=100)

def _funde_medida(car, t_quadro, zm):
	# a medida e do quadro de t_quadro: funde com o estado DAQUELE instante (guardado em hist) e depois anda ate agora, como antes
	R = R_CONES if GUIA == 'cones' else R_FITA
	if not _estado.get('ekf_iniciado'):   # a 1a medida de verdade: reinicia o filtro nela
		_estado['ekf_iniciado'] = True
		_reinicia_filtro(t_quadro, zm, R)
		return
	snap = next((h for h in reversed(_estado['hist']) if h[0] <= t_quadro), None)
	t_s, z_s, P_s = snap if snap else (_estado['t_fita'], np.array(_estado['fita'], float), _estado['P'])
	z, P, d2, aceita = _ekf_atualiza(z_s, P_s, zm, R)
	_estado['nis'] = 0.8 * _estado.get('nis', 3.0) + 0.2 * min(d2, 30.0)
	if aceita:
		_estado.update(fita=tuple(z), P=P, t_fita=t_s, sem_fita=0.0, t_aceita=t_quadro, n_rej=0, n_coerentes=0, cand=None)
		_estado['hist'] = deque([(t_s, z, P)], maxlen=100)   # o passado antes desta medida era outro
		return
	_estado['n_rej'] = _estado.get('n_rej', 0) + 1
	cand = _estado.get('cand')   # ignoradas que concordam entre si e nao com o filtro: o filtro e que esta errado
	coerente = cand is not None and abs(zm[0] - cand[0]) < 0.10 and abs(zm[1] - cand[1]) < 0.15
	_estado['n_coerentes'] = _estado.get('n_coerentes', 0) + 1 if coerente else 0
	_estado['cand'] = tuple(zm)
	if _estado['n_coerentes'] >= N_REINICIA:
		print(f"FILTRO: {N_REINICIA} medidas coerentes ignoradas seguidas; reiniciado nelas (e {zm[0]:+.2f} m, psi {np.degrees(zm[1]):+.0f} graus, t = {car.t:.1f} s)", flush=True)
		_reinicia_filtro(t_quadro, zm, R)

def _esterco_efetivo(car):
	# esterco [rad, + = esquerda] que move a previsao entre quadros: o comandado, ou (PROPAGA_COM_GIRO) o que o giroscopio diz que o carro faz: w = v*tan(delta)/L
	w = getattr(car, 'w_imu', np.nan)
	if PROPAGA_COM_GIRO and car.v > V_GIRO_MIN and np.isfinite(w) and 'pose' in _estado:
		return float(np.clip(np.arctan(L_CARRO * (w - _estado['pose']['bias']) / car.v), -1.5 * BATENTE, 1.5 * BATENTE))
	return SINAL_DIRECAO * car.st

def fita_prevista(car):
	# parte da ultima medida e anda com o carro desde aquele quadro: cobre o atraso da camera e os vaos da fita.
	# _estado['sem_fita'] = metros andados sem medida nova. Com FILTRO_EKF a medida passa antes pelo portao de inovacao (_funde_medida)
	t_quadro, e, psi, c = _estado['linha']
	n_linha = _estado.get('n_linha', 0)
	if FILTRO_EKF and 'P' not in _estado:   # 1a chamada: ainda sem fita (a linha e a de mentira), o estado e (0, 0, 0) com incerteza larga
		_estado.update(fita=(0.0, 0.0, 0.0), P=np.diag(np.square(P_INICIAL)), t_fita=t_quadro, sem_fita=0.0, t_aceita=t_quadro, n_usada=n_linha, hist=deque(maxlen=100))
	elif _estado.get('n_usada') != n_linha:   # medida nova (pelo contador: o 1o quadro pode ter o mesmo t)
		_estado['n_usada'] = n_linha
		if FILTRO_EKF:
			_funde_medida(car, t_quadro, (e, psi, c))
		else:
			_estado['t_fita'], _estado['sem_fita'], _estado['fita'] = t_quadro, 0.0, (e, psi, c)
	e, psi, c = _estado['fita']
	ds = max(car.v, 0.0) * (car.t - _estado['t_fita'])
	if FILTRO_EKF:
		z, _estado['P'] = _ekf_prediz(np.array([e, psi, c]), _estado['P'], ds, SINAL_DIRECAO * car.st)
		e, psi, c = z
		_estado['hist'].append((car.t, z, _estado['P']))
	else:
		e, psi = _anda_fita(e, psi, c, ds, _esterco_efetivo(car))
	_estado['t_fita'], _estado['fita'], _estado['sem_fita'] = car.t, (e, psi, c), _estado['sem_fita'] + ds
	return e, psi

def direcao(car):
	# esterco [rad] para o car.set_steer
	if _novo():
		return _direcao_nova(car)
	e, psi = fita_prevista(car)
	modo = _estado.get('busca')
	if ANTECIPA_DIRECAO > 0 and car.v > 0:   # o Stanley olha onde o carro vai estar quando a roda obedecer: anda a fita ANTECIPA_DIRECAO s com o esterco atual, na curvatura vista a frente
		e, psi = _anda_fita(e, psi, _curvatura_frente(car) / 2.0, car.v * ANTECIPA_DIRECAO, _esterco_efetivo(car))
	if modo is None:
		return SINAL_DIRECAO * (stanley(e, psi, car.v) + ff_curvatura(car))
	if modo == 'arco':
		return SINAL_DIRECAO * _estado['lado_busca'] * BATENTE
	if modo == 're':
		return _esterco_re(car)
	return car.st   # parado, trocando de marcha: rodas onde estao

########################################
# CODIGO [CAMINHO] metodo novo (CAMINHO = 'novo', so com GUIA = 'cones'): fileiras de cones, fva_car/caminho.py. A visao publica um Resultado em
# _estado['caminho']; o controle le uma referencia por ciclo. Freia com caminho velho ou ausente, erro, sem giroscopio ou depois de buraco no odometro
########################################
def _novo():
	return CAMINHO == 'novo' and GUIA == 'cones'

def _metodo_novo():
	# (modulo, Planejador, Condutor), criados no 1o uso e de novo quando o _estado e limpo. O import fica aqui: com 'atual' um fva_car antigo no carro nao derruba o programa
	if 'novo' not in _estado:
		from fva_car import caminho
		p = dict(caminho.P, A_LAT=A_LAT_CURVA, V_CURVA=V_CURVA, X_CAMERA=X_CAMERA, GUINADA=np.deg2rad(GUINADA_CAMERA))
		_estado.setdefault('novo', (caminho, caminho.Planejador(p), caminho.Condutor(p)))   # setdefault: se as duas threads chegam juntas, ficam com o mesmo
	return _estado['novo']

def _avisa_erro(onde, erro):
	# uma linha por erro diferente, para nao encher a saida a cada quadro
	texto = repr(erro)
	if _estado.get('erro_' + onde) != texto:
		_estado['erro_' + onde] = texto
		print(f"CAMINHO NOVO, erro na {onde} (freando): {texto}", flush=True)

def _quadro_novo(img, t_quadro):
	# thread da visao: cones do quadro -> Planejador -> _estado['caminho'] numa UMA atribuicao. Devolve (e, psi_e, c) do caminho na pose do quadro, ou None.
	# Sem publicar, o ultimo resultado envelhece e o Condutor freia
	anterior, _estado['img_ant'] = _estado.get('img_ant'), img
	if anterior is not None and np.array_equal(img, anterior):   # camera congelada
		return None
	try:
		cones = detecta_cones(img)
		_estado['desenho_cones'] = (cones, None)
		x, y, verde = _cones_no_chao(cones)
		salto = _estado.get('saltos', 0)   # lido ANTES da pose: um buraco daqui em diante invalida este resultado
		t_captura = t_quadro - MAPA_ATRASO_CAMERA
		pose = _pose_em(t_captura)
		if pose is None or t_captura < _estado.get('t_salto', -np.inf):   # sem odometro ainda, ou quadro captado antes do buraco (a pose dele nao vale)
			return None
		caminho, planejador, _ = _metodo_novo()
		destravar = _estado.pop('pede_destrava', False)
		entrada = dict(t=t_quadro, pose=pose, x=x, y=y, verde=verde, salto=salto, destrava=destravar, n=-1, pts=np.zeros((0, 2)))
		_estado.setdefault('cam_quadros', []).append(entrada)   # antes da conta: com erro no modulo o replay recebe as mesmas entradas
		if destravar:
			planejador.destrava()
		res = planejador.quadro(x, y, verde, pose, t_quadro, salto)
		entrada.update(n=res.n, pts=res.pts)
		_estado['caminho'] = res
		pts = caminho.para_carro(pose, res.pts)
		if len(pts) < 2:
			return None
		s, e = caminho.projeta(pts)
		medida = (e, caminho.rumo(pts, s), float(caminho.curvatura(pts, s)) / 2.0)
		_estado['linha'] = (t_captura, *medida)   # so para o lateral.csv e o video
		return medida
	except Exception as erro:
		_estado['caminho'] = None
		_avisa_erro('visao', erro)
		return None

def _direcao_nova(car):
	# thread de controle: Leitura do ultimo Resultado na pose prevista ANTECIPA_DIRECAO s a frente. Deixa _estado['lei'] para o _controle_novo
	recentes = _estado.setdefault('st_recentes', deque())   # (t, esterco): sem caminho nenhum, o volante fica na mediana destes
	recentes.append((car.t, getattr(car, 'st', 0.0)))
	res = _estado.get('caminho')   # UMA leitura por ciclo
	lei, pose = None, (np.nan, np.nan, np.nan)
	try:
		caminho, _, condutor = _metodo_novo()
		while recentes[0][0] < car.t - condutor.p['T_ESTERCO']:
			recentes.popleft()
		odometro = _estado.get('pose')
		if odometro and odometro['hist']:
			w = getattr(car, 'w_imu', np.nan) - odometro['bias']
			pose = caminho.pose_prevista(odometro['hist'][-1][1:], max(car.v, 0.0), w if np.isfinite(w) else 0.0, ANTECIPA_DIRECAO, L_CARRO)
			lei = condutor.ciclo(res, pose, car.v, car.t, _estado.get('saltos', 0))
	except Exception as erro:
		lei = None
		_avisa_erro('direcao', erro)
	valida = lei is not None and lei.e is not None and bool(np.isfinite(lei.e + lei.psi))
	if lei is not None and (_estado.get('sem_giro') or not valida):
		lei = lei._replace(v_max=0.0)
	_estado['lei'] = lei
	if lei is not None and lei.destrava:
		_estado['pede_destrava'] = True   # a thread da visao consome
	e, psi = (lei.e, lei.psi) if valida else (np.nan, np.nan)
	# o que o _registra_ciclo e o video leem
	_estado['fita'] = (e, psi, 0.0)
	_estado['sem_fita'] = _estado.get('sem_fita', 0.0) + max(car.v, 0.0) * car.dt if lei is None or lei.estado != 1 else 0.0
	_estado.setdefault('cam_ciclos', []).append((car.t, *pose, -1 if lei is None else lei.n, e, psi, 0.0 if lei is None else lei.L,
	                                             0.0 if lei is None else lei.v_max, 0 if lei is None else lei.estado, np.nan if res is None else res.largura))
	if not valida:
		return float(np.median([st for _, st in recentes]))
	return SINAL_DIRECAO * stanley(e, psi, car.v)

def _controle_novo(car):
	# o control_func do metodo novo: sem busca e sem supervisor; a Leitura limita a velocidade (v_max 0 = freia). O ADAS e o mesmo
	lei = _estado.get('lei')
	v_max = lei.v_max if lei is not None and lei.v_max > 0.0 else 0.0   # nan tambem cai em 0
	partida = PARTIDA_LIVRE and not _estado.get('partiu')
	if partida and abs(getattr(car, 'v', 0.0)) >= V_PARTIDA:
		_estado['partiu'], partida = True, False
	vdes = _rampa_referencia(car, min(V_REF if partida else _alvo_velocidade(car), v_max))
	frear = False
	if ADAS_ON:
		vdes, frear = _adas(car, vdes)
	if v_max <= 0.0:
		vdes, frear = 0.0, True
	if frear:
		_zera_lei()
	car.vref = vdes
	u = controlador_longitudinal(car, vdes)
	car.set_u(-1.0 if frear else u)

def _salva_caminho(car):
	# caminho.csv (um por ciclo de controle; pose = a prevista que o Condutor usou) e caminho_quadros.npz (as entradas do Planejador quadro a
	# quadro, os pontos e as constantes: analise/replay_caminho.py refaz no PC)
	np.savetxt(os.path.join(car.logfile, 'caminho.csv'), np.array(_estado.get('cam_ciclos', []), float).reshape(-1, 11), delimiter=',',
	           header='t,th,x,y,n,e,psi,L,v_max,estado,largura', comments='', fmt='%.4f')
	if 'novo' not in _estado:
		return
	q = [dict(r) for r in list(_estado.get('cam_quadros', []))]   # copia: a thread da visao pode ainda estar viva
	junta = lambda chave, vazio: np.concatenate([vazio] + [r[chave] for r in q])
	np.savez_compressed(os.path.join(car.logfile, 'caminho_quadros.npz'),
	                    t=np.array([r['t'] for r in q], float), pose=np.array([r['pose'] for r in q], float).reshape(-1, 3),
	                    salto=np.array([r['salto'] for r in q], int), destrava=np.array([r['destrava'] for r in q], bool), n=np.array([r['n'] for r in q], int),
	                    n_det=np.array([len(r['x']) for r in q], int), x=junta('x', np.zeros(0)), y=junta('y', np.zeros(0)), verde=junta('verde', np.zeros(0, bool)),
	                    n_pts=np.array([len(r['pts']) for r in q], int), pts=junta('pts', np.zeros((0, 2))),
	                    **{'P_' + k: np.asarray(v) for k, v in _estado['novo'][1].p.items()})

########################################
# CODIGO [BUSCA] fita perdida: maquina de estados
# None -> arco -> re_parando -> re -> re_saindo -> retomando -> None (fita achada) ou desistiu
########################################

def _muda_busca(car, modo):
	_estado['busca'], _estado['t_busca'], _estado['d_busca'] = modo, None, 0.0   # t_busca: marcado no proximo ciclo (trocar de marcha trava o laco)
	print(f"BUSCA: {modo or 'fita achada'} (t = {car.t:.1f} s)", flush=True)

def _tempo_na_etapa(car):
	if _estado['t_busca'] is None:
		_estado['t_busca'] = car.t
	return car.t - _estado['t_busca']

def _reinicia_lei():
	# depois de manobrar a velocidade recomeca do zero, sem salto na referencia
	_zera_lei()
	_estado['vdes'] = 0.0
	_estado.pop('t_vdes', None)

def _registra_trilha(car):
	# caminho recente para a frente, (ds, esterco): a re refaz o mesmo caminho ao contrario
	if not BUSCA_RE:
		return
	ds = max(car.v, 0.0) * car.dt
	if ds <= 0.0:
		return
	trilha = _estado.setdefault('trilha', deque())
	trilha.append((ds, getattr(car, 'st', 0.0)))
	_estado['trilha_m'] = _estado.get('trilha_m', 0.0) + ds
	while _estado['trilha_m'] > D_RE_MAX:
		_estado['trilha_m'] -= trilha.popleft()[0]

def _esterco_re(car):
	# anda para tras na trilha: o mesmo esterco, de re, refaz o mesmo arco
	trilha = _estado.get('trilha')
	restante = abs(car.v) * car.dt
	esterco = car.st
	while trilha and restante > 0.0:
		ds, esterco = trilha[-1]
		if ds <= restante:
			restante -= ds
			trilha.pop()
			_estado['trilha_m'] -= ds
		else:
			trilha[-1] = (ds - restante, esterco)
			_estado['trilha_m'] -= restante
			restante = 0.0
	return esterco

def _desiste(car):
	car.bz.beep(1.0)
	_muda_busca(car, 'desistiu')

def _etapa_re(car):
	if BUSCA_RE and _estado.get('trilha'):
		_reinicia_lei()
		_muda_busca(car, 're_parando')
	else:
		_desiste(car)

def _comeca_busca(car):
	_estado['buscas'] = _estado.get('buscas', 0) + 1
	if _estado['buscas'] > MAX_BUSCAS:
		_desiste(car)
	elif BUSCA_ARCO:
		e, psi, _ = _estado['fita']
		_estado['lado_busca'] = 1.0 if stanley(e, psi, V_BUSCA) >= 0.0 else -1.0
		_muda_busca(car, 'arco')
	else:
		_etapa_re(car)

def _conta_progresso(car):
	_estado['d_seguindo'] = _estado.get('d_seguindo', 0.0) + max(car.v, 0.0) * car.dt
	if _estado['d_seguindo'] >= D_PROGRESSO:
		_estado['buscas'] = 0

def _atualiza_busca(car):
	modo = _estado.get('busca')
	perdida = _fita_perdida(car)
	if modo is None:
		if GUIA != 'fita' or not (BUSCA_ARCO or BUSCA_RE):   # a busca (arco e re) foi feita para a fita; com cones so freia
			return
		if perdida and _estado.get('visto'):
			_estado['d_seguindo'] = 0.0
			_comeca_busca(car)
		elif not perdida:
			_conta_progresso(car)
		return
	_estado['d_busca'] += abs(car.v) * car.dt
	tempo = _tempo_na_etapa(car)
	parado = abs(car.v) < V_PARADO or tempo >= T_PARAR
	if modo == 'arco':
		if not perdida:
			_muda_busca(car, None)
		elif _estado['d_busca'] >= D_ARCO or tempo >= T_ARCO:
			_etapa_re(car)
	elif modo == 're_parando' and parado:
		car.set_reverse()
		_reinicia_lei()
		_muda_busca(car, 're')
	elif modo == 're':
		if not perdida or not _estado.get('trilha') or _estado['d_busca'] >= D_RE_MAX or tempo >= T_RE_MAX:
			_muda_busca(car, 're_saindo')
	elif modo == 're_saindo' and parado:
		car.set_forward()
		_reinicia_lei()
		_muda_busca(car, 'retomando')
	elif modo == 'retomando' and tempo >= T_RETOMADA:
		if perdida:
			_desiste(car)
		else:
			_muda_busca(car, None)
	elif modo == 'desistiu' and not perdida:
		_muda_busca(car, None)

def _u_re(car):
	# o servos.py integra u: P na velocidade vira PI no acelerador. Com o teto, nunca acelera acima de ACELERADOR_RE_MAX
	u = K_RE * (V_RE - abs(car.v))
	if abs(car.atuador.th_pwm) >= np.deg2rad(ACELERADOR_RE_MAX):
		u = min(u, 0.0)
	return u

def _controle_manobra(car, modo):
	# re: anda para tras devagar; demais etapas: parado
	if modo == 're':
		car.vref = -V_RE
		car.set_u(_u_re(car))
	else:
		car.vref = 0.0
		car.set_u(-1.0)

########################################
# CODIGO [VIDEO] o quadro com o que a visao fez, para a aba Camera da GUI
# vermelho = amarelo ignorado | verde = pixels usados | magenta = fita ajustada | branco = eixo do carro | ciano = FAIXA_VISAO
########################################

def _desenha_pontos(vis, x, y, cor):
	# pontos do chao [m] -> quadrados de 5 pixels (o video sai em meia resolucao)
	a, b, c = np.linalg.inv(H_CHAO) @ np.vstack([x, y, np.ones(len(x))])
	for u, v in zip((a / c).astype(int), (b / c).astype(int)):
		if 2 <= u < vis.shape[1] - 2 and 2 <= v < vis.shape[0] - 2:
			vis[v - 2:v + 3, u - 2:u + 3] = cor

def _desenha_fita(vis, circ, xs):
	s, p, k = circ
	a = s + p * xs + k * xs * xs
	discriminante = 1.0 - 4.0 * k * a
	ok = discriminante >= 0.0
	y = 2.0 * a[ok] / (1.0 + np.sqrt(discriminante[ok]))
	_desenha_pontos(vis, xs[ok], y, COR_FITA)

def _texto_video(car):
	e, psi, _ = _estado.get('fita', (0.0, 0.0, 0.0))
	idade = car.t - _estado['linha'][0]
	return f"e {100 * e:+.1f} cm  psi {np.rad2deg(psi):+.1f}  st {np.rad2deg(car.st):+.1f}  v {car.v:.2f}  idade {idade:.2f} s"

def _desenha_cones(vis, cones, arco, xs):
	# caixa de cada cone (cor do cone) e o centro do corredor em magenta
	for c in cones:
		cor = COR_IGNORADO if c['cor'] == 'vermelho' else COR_USADO
		v0, v1, u0, u1 = c['v0'], c['v0'] + c['altura'], c['u0'], c['u0'] + c['largura']
		vis[[v0, v1 - 1], u0:u1] = cor
		vis[v0:v1, [u0, u1 - 1]] = cor
	if arco is not None:
		_desenha_fita(vis, arco, xs)

def _grade_bev(forma):
	# (v, u, valido) de cada celula da vista de cima: o pixel da imagem que cai nela pela H_CHAO (a mesma de no_chao). Linha 0 = a mais PERTO do eixo
	# dianteiro, coluna 0 = a mais a ESQUERDA (y > 0). Guardada enquanto H_CHAO for a mesma (o horizonte automatico troca a H_CHAO)
	cache = _estado.get('bev_grade')
	if cache is not None and cache[0] is H_CHAO and cache[1] == forma:
		return cache[2:]
	n_x, n_y = int(round(BEV_ALCANCE / BEV_RES)), int(round(2.0 * BEV_LARGURA / BEV_RES))
	gy, gx = np.meshgrid(BEV_LARGURA - (np.arange(n_y) + 0.5) * BEV_RES, (np.arange(n_x) + 0.5) * BEV_RES)
	u, v, w = np.linalg.inv(H_CHAO) @ np.vstack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
	with np.errstate(divide='ignore', invalid='ignore'):
		u, v = np.round(u / w), np.round(v / w)
	valido = (v > LINHA_HORIZONTE) & (u >= 0) & (u < forma[1]) & (v < forma[0])   # abaixo do horizonte: so la a imagem e chao (um ponto atras da camera cairia acima dele)
	u, v = np.where(valido, u, 0).astype(int), np.where(valido, v, 0).astype(int)
	_estado['bev_grade'] = (H_CHAO, forma, v, u, valido)
	return v, u, valido

def _marca_bev(painel, x, y, cor, r=3, cheio=True):
	# (x, y) no eixo dianteiro [m] -> quadrado de lado 2r+1 pixels no painel (x cresce para CIMA; y > 0 a esquerda); fora do painel nao desenha
	i, j = int((BEV_ALCANCE - x) / BEV_RES), int((BEV_LARGURA - y) / BEV_RES)
	if not (0 <= i < painel.shape[0] and 0 <= j < painel.shape[1]):
		return
	i0, i1, j0, j1 = max(i - r, 0), min(i + r + 1, painel.shape[0]), max(j - r, 0), min(j + r + 1, painel.shape[1])
	if cheio:
		painel[i0:i1, j0:j1] = cor
	else:
		painel[i0:i1, [j0, j1 - 1]] = cor
		painel[[i0, i1 - 1], j0:j1] = cor

def _curva_bev(painel, circ, cor):
	xs = np.arange(0.0, BEV_ALCANCE, 0.02)
	s, p, k = circ
	a = s + p * xs + k * xs * xs
	d = 1.0 - 4.0 * k * a
	ok = d >= 0.0
	for x, y in zip(xs[ok], 2.0 * a[ok] / (1.0 + np.sqrt(d[ok]))):
		_marca_bev(painel, x, y, cor, r=1)

def painel_bev(img, car, altura):
	# vista de cima do chao com o que a visao e o mapa sabem, para a depuracao no video (VIDEO_BEV). So numpy: o Pi nao precisa de mais nada.
	# O chao vem da MESMA homografia da medida; tudo que nao e chao (cone, porta, pessoa) aparece borrado para longe, a partir do pe
	v, u, valido = _grade_bev(img.shape[:2])
	painel = np.where(valido[..., None], img[v, u], np.uint8(40)).reshape(int(round(BEV_ALCANCE / BEV_RES)), int(round(2.0 * BEV_LARGURA / BEV_RES)), 3)
	painel = painel[::-1].copy()   # longe em cima
	for x in np.arange(1.0, BEV_ALCANCE, 1.0):   # grade de 1 m e o eixo do carro
		painel[int((BEV_ALCANCE - x) / BEV_RES)] = (90, 90, 90)
	painel[:, int(BEV_LARGURA / BEV_RES)] = (90, 90, 90)
	if GUIA == 'cones':
		cones, arco = _estado.get('desenho_cones', ([], None))
		if MAPA_CONES and 'mapa' in _estado and len(_estado['mapa']):
			pose = _pose_em(_estado.get('t_img', car.t) - MAPA_ATRASO_CAMERA)   # pose da captura: e nela que o chao do painel esta
			if pose is not None:
				xm, ym = _mapa_no_carro(_estado['mapa'], pose)
				for xx, yy, vd in zip(xm, ym, _estado['mapa'][:, 2] > 0.5):
					_marca_bev(painel, xx, yy, COR_USADO if vd else COR_IGNORADO, r=4, cheio=False)
		x, y, verde = _cones_no_chao(cones)
		for xx, yy, vd in zip(x, y, verde):
			_marca_bev(painel, xx, yy, COR_USADO if vd else COR_IGNORADO, r=2)
		if arco is not None:
			_curva_bev(painel, arco, COR_FITA)
	else:
		uu, vv, perto, circ = _estado.get('desenho', (np.array([], int), np.array([], int), None, None))
		if perto is not None and np.any(perto):
			x, y = no_chao(uu[perto], vv[perto])
			for xx, yy in zip(x[::3], y[::3]):
				_marca_bev(painel, xx, yy, COR_USADO, r=1)
		if circ is not None:
			_curva_bev(painel, circ, COR_FITA)
	if 'fita' in _estado:
		_curva_bev(painel, _circulo(*_estado['fita']), COR_FAIXA)
	f = max(altura // painel.shape[0], 1)
	painel = np.repeat(np.repeat(painel, f, axis=0), f, axis=1)
	return np.vstack([np.full((max(altura - painel.shape[0], 0), painel.shape[1], 3), 40, np.uint8), painel])[-altura:]

def quadro_visao(img, car):
	import cv2   # o camera.py ja depende dele; os testes no PC nao
	vis = img.copy()
	altura = vis.shape[0]
	xs = np.arange(0.3, X_MAX_CONES if GUIA == 'cones' else X_MAX_VISAO, 0.05)
	_desenha_pontos(vis, xs, np.zeros(len(xs)), COR_EIXO)
	if GUIA == 'cones':
		vis[[CONE_LINHAS[0]]] = COR_FAIXA
		_desenha_cones(vis, *_estado.get('desenho_cones', ([], None)), xs)
	else:
		vis[[int(altura * FAIXA_VISAO[0]), int(altura * FAIXA_VISAO[1]) - 1]] = COR_FAIXA
		uu, vv, perto, circ = _estado.get('desenho', (np.array([], int), np.array([], int), None, None))
		vis[vv, uu] = COR_IGNORADO
		if circ is not None:
			vis[vv[perto], uu[perto]] = COR_USADO
			_desenha_fita(vis, circ, xs)
	texto = _texto_video(car)
	cv2.putText(vis, texto, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
	cv2.putText(vis, texto, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
	if VIDEO_BEV:
		vis = np.hstack([vis, painel_bev(img, car, vis.shape[0])])
	return vis

def inicia_gravacao(car):
	# mp4 com timestamps alinhados ao car.t (o mesmo t do lateral.csv). Sem gravacao o carro anda igual
	if not GRAVA_VIDEO:
		return
	try:
		car.cam.start_recording(car.logfile, t0=car.tinit, fps=GRAVA_VIDEO_HZ)
		_estado['gravando'] = True
	except (AttributeError, OSError, RuntimeError) as erro:
		print(f"GRAVACAO de video desligada: {erro!r}", flush=True)

def inicia_video(car):
	# sem video o carro anda igual: camera.py antigo no carro ou porta ocupada nao param a corrida
	if not VIDEO_VISAO:
		return
	try:
		car.cam.start_stream(fps=VIDEO_HZ)
		_estado['video'] = True
	except (AttributeError, OSError) as erro:
		print(f"VIDEO desligado: {erro!r}", flush=True)

########################################
# CODIGO [THREAD] thread de visao
########################################
def _guarda_quadro(img, t_quadro):
	# so guarda a referencia: a escrita em disco fica para depois da corrida, para nao atrasar a visao
	if GRAVA_QUADROS and t_quadro - _estado.get('t_gravado', -1e9) >= 1.0 / GRAVA_HZ:
		_estado['t_gravado'] = t_quadro
		_estado.setdefault('quadros', []).append((t_quadro, img))

def vision_func(car, stop_event):
	video = _estado.get('video', False)
	while not stop_event.is_set():
		if CAMERA_ULTIMO_QUADRO and hasattr(car, 'get_image_t'):
			img, t_quadro = car.get_image_t(gray=False)
		else:
			t_quadro = car.t
			img = car.get_image(gray=False)
		if img is None:
			time.sleep(0.01)
			continue
		t_ini = time.monotonic()
		if MEDE_GUINADA:
			mede_guinada_quadro(img, t_quadro)
		else:
			processa_quadro(img, t_quadro)
		t_fim = time.monotonic()
		_estado['proc_ms'], _estado['idade_ms'] = 1e3 * (t_fim - t_ini), 1e3 * (t_fim - getattr(car, 'tinit', 0.0) - t_quadro)
		_guarda_quadro(img, t_quadro)
		if _estado.get('gravando'):
			car.cam.record_frame(img, capture_time=car.tinit + t_quadro)   # imagem crua, antes do overlay; nao bloqueia
		if video and car.t - _estado.get('t_video', -1.0) >= 1.0 / VIDEO_HZ:
			_estado['t_video'] = car.t
			try:
				car.cam.publish_frame(quadro_visao(img, car))
			except Exception as erro:   # o video nunca derruba a visao: sem esta thread a fita congela
				print(f"VIDEO desligado: {erro!r}", flush=True)
				video = False

########################################
# CODIGO [LOGS] logs e telemetria
########################################
def _salva_sonar(car, linhas):
	# t [s], d [m], valid (0 = sem eco por 0,3 s), alvo [m] (sempre nan), adas (0 livre, 1 limitando a referencia, 2 emergencia)
	np.savetxt(os.path.join(car.logfile, 'sonar.csv'), np.array(linhas, float).reshape(-1, 5), delimiter=',',
	           header='t,d,valid,alvo,adas', comments='', fmt='%.4f')

def _salva_lateral(car, linhas):
	# t [s], t_quadro [s] (t - t_quadro = idade da medida), e_med e psi_e_med (a medida desse quadro),
	# e e psi_e (a fita prevista agora, que o Stanley usa) [m, rad], st [rad], sem_fita [m], busca (CODIGO_BUSCA),
	# dir_auto (1 = chave de DIRECAO em AUTO; 0 = RC: o st desta linha veio do radio), rc_direcao (-1 a 1; -1 fixo = radio sem sinal),
	# sigma_e [m] (desvio do e no EKF; 0 sem filtro), nis (media da distancia de Mahalanobis^2; 0 sem filtro), n_rej (medidas ignoradas seguidas),
	# fator (do supervisor fuzzy; 1 no nitido), horizonte (LINHA_HORIZONTE em uso, pixel),
	# n_mapa (cones do mapa a vista na ultima medida; 0 sem MAPA_CONES), th_giro (rumo integrado do giroscopio, rad),
	# fonte_mapa (1 = a ultima medida veio do mapa porque o quadro sozinho nao deu corredor),
	# proc_ms (tempo de processa_quadro no ultimo quadro) e idade_ms (do carimbo do quadro ate a medida pronta: espera + processamento) [ms]
	np.savetxt(os.path.join(car.logfile, 'lateral.csv'), np.array(linhas, float).reshape(-1, 21), delimiter=',',
	           header='t,t_quadro,e_med,psi_e_med,e,psi_e,st,sem_fita,busca,dir_auto,rc_direcao,sigma_e,nis,n_rej,fator,horizonte,n_mapa,th_giro,fonte_mapa,proc_ms,idade_ms', comments='', fmt='%.4f')

def _salva_quadros(car):
	# PNG sem perda, em BGR. O nome tem o t_quadro, o mesmo do lateral.csv
	quadros = _estado.get('quadros', [])
	if not quadros:
		return
	import cv2   # o camera.py ja depende dele; os testes no PC nao
	pasta = os.path.join(car.logfile, 'quadros')
	os.makedirs(pasta, exist_ok=True)
	for t_quadro, img in quadros:
		cv2.imwrite(os.path.join(pasta, f'quadro_{t_quadro:07.3f}.png'), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
	print(f"{len(quadros)} quadros salvos em {pasta}", flush=True)

def _salva_guinada(car):
	# MEDE_GUINADA: guinada.csv (quadro a quadro) e guinada.txt (o resultado, a mediana dos quadros)
	linhas = _estado.get('guinada', [])
	if linhas:
		d = np.array(linhas, float)
		np.savetxt(os.path.join(car.logfile, 'guinada.csv'), d, delimiter=',', header='t_quadro,guinada_graus,e_fita,horizonte', comments='', fmt='%.4f')
		metade = len(d) // 2   # o carro mexido no meio da medida aparece como diferenca entre as metades (26/11: 2,0 -> 5,8 graus numa corrida)
		texto = (f"GUINADA_CAMERA = {np.median(d[:, 1]):+.1f} graus (dispersao entre quadros {np.std(d[:, 1]):.1f}, {len(d)} quadros com fita; "
		         f"fita a {100 * np.median(d[:, 2]):+.0f} cm do eixo; 1a metade {np.median(d[:metade, 1]):+.1f}, 2a {np.median(d[metade:, 1]):+.1f}: se diferem > 0,5, alguem mexeu)\n"
		         # ponytail: o horizonte pela largura da fita pulou de 75 a 220 com o carro parado (26/11): fica so no csv, nao serve para copiar
		         + "Erro de paralelismo do carro entra direto: 3 mm de diferenca entre as rodas = 0,5 grau. Meca duas vezes, tirando e recolocando o carro.\n")
	else:
		texto = "MEDE_GUINADA: nenhum quadro achou a fita. Confira se ela esta no campo da camera e bem iluminada.\n"
	with open(os.path.join(car.logfile, 'guinada.txt'), 'w') as f:
		f.write(texto)
	print(texto, end='', flush=True)

def _registra_ciclo(car, dist, valid, sonar_log, lateral_log):
	sonar_log.append((car.t, dist, int(valid), np.nan, _estado.get('adas_cod', 0)))
	t_quadro, e_med, psi_med, _ = _estado['linha']
	e, psi, _ = _estado['fita']
	P = _estado.get('P')
	lateral_log.append((car.t, t_quadro, e_med, psi_med, e, psi, car.st, _estado['sem_fita'], CODIGO_BUSCA[_estado.get('busca')],
	                    int(_direcao_em_auto(car)), getattr(car, 'rc_direcao', 0.0),
	                    float(np.sqrt(P[0, 0])) if (FILTRO_EKF and P is not None) else 0.0, _estado.get('nis', 0.0) if FILTRO_EKF else 0.0,
	                    _estado.get('n_rej', 0), _estado.get('fator', 1.0), LINHA_HORIZONTE,
	                    _estado.get('n_mapa', 0) if MAPA_CONES else 0, _estado.get('pose', {}).get('th', 0.0), _estado.get('fonte_mapa', 0),
	                    _estado.get('proc_ms', np.nan), _estado.get('idade_ms', np.nan)))

def _envia_telemetria(car):
	# linha DATA para a GUI, subamostrada
	if car.t - _estado.get('t_telemetria', -1e9) < 1.0 / TELEMETRIA_HZ:
		return
	_estado['t_telemetria'] = car.t
	print(
		f"DATA,"
		f"{car.t:.2f},"
		f"{car.p[0]:.2f},"
		f"{car.p[1]:.2f},"
		f"{car.v:.2f},"
		f"{car.vref:.2f},"
		f"{car.a:.2f},"
		f"{car.u:.2f},"
		f"{car.w:.2f},"
		f"{car.th:.2f}",
		flush=True
	)

########################################
# CODIGO [CORRIDA] laco de controle e partida
########################################
def _imprime_configuracao():
	print(f"GUIA {GUIA}, V_REF {V_REF} m/s, {TEMPO_CORRIDA:.0f} s, PD + FF (KP {KP}, TD {TD}, TAU_VDES {TAU_VDES}, K_FF {K_FF}, TAU_FF {TAU_FF}), "
	      f"Stanley (K {K_STANLEY}, K_SOFT {K_SOFT}, sinal {SINAL_DIRECAO:+.0f}, trim {TRIM_DIRECAO} graus), "
	      f"acelerador max {ACELERADOR_MAX} graus, ADAS {'ligado' if ADAS_ON else 'DESLIGADO'}, "
	      f"filtro {'classificador' if CLASSIFICADOR_COR else 'relativo' if FILTRO_RELATIVO else 'saturacao'}, horizonte {'auto' if HORIZONTE_AUTO else 'fixo'}, RMS fita {RMS_MAX_FITA * 100:.1f} cm, grava quadros {'sim' if GRAVA_QUADROS else 'nao'}, mp4 {'sim' if GRAVA_VIDEO else 'nao'}, "
	      f"busca arco {'sim' if BUSCA_ARCO else 'nao'}, re {'sim' if BUSCA_RE else 'nao'}, "
	      f"filtro EKF {'LIGADO' if FILTRO_EKF else 'desligado'}, supervisor {SUPERVISOR}, "
	      f"mapa de cones {'LIGADO (atraso da camera ' + str(MAPA_ATRASO_CAMERA) + ' s)' if MAPA_CONES else 'desligado'}", flush=True)
	if _novo():
		print("CAMINHO NOVO (fva_car/caminho.py): sem o mapa acima, sem busca, supervisor, EKF nem horizonte automatico; a velocidade e limitada pelo caminho a vista", flush=True)

def _cria_carro():
	car = Car({
		'ts'               : TEMPO_CORRIDA,
		'save'             : True,
		'logfile'          : 'logs/',
		'camera'           : True,
		'us_buzzer'        : True,
		'initial_position' : [0, 0, np.deg2rad(0)],
	})
	car.atuador.set_trim(steer=np.deg2rad(TRIM_DIRECAO))
	car.atuador.max_throttle = min(car.atuador.max_throttle, np.deg2rad(ACELERADOR_MAX))
	return car

def _laco_de_controle(car, sonar_log, lateral_log):
	while car.t < TEMPO_CORRIDA:
		if not car.step():
			break
		_atualiza_pose(car)
		_avisa_modo_direcao(car)
		car.set_steer(direcao(car))
		dist, valid = car.get_distance()
		_estado['sonar'] = (dist, valid)
		control_func(car)
		_registra_ciclo(car, dist, valid, sonar_log, lateral_log)
		_envia_telemetria(car)

def _salva_logs(car, sonar_log, lateral_log):
	if not getattr(car, 'traj', None):
		return
	if _novo():
		car.set_u(-1.0)   # o servos.py segue integrando o ultimo u enquanto os arquivos sao gravados (e o metodo novo grava mais): solta o acelerador antes
	car.save()
	_salva_sonar(car, sonar_log)
	if lateral_log:
		_salva_lateral(car, lateral_log)
	if _novo():
		try:
			_salva_caminho(car)
		except Exception as erro:   # o resto da gravacao e o car.close() nao podem cair por causa disto
			print(f"caminho.csv / caminho_quadros.npz NAO salvos: {erro!r}", flush=True)
	if MEDE_GUINADA:
		_salva_guinada(car)

def corrida(car):
	global MAPA_ATRASO_CAMERA, H_CHAO
	if MEDE_GUINADA:
		H_CHAO = homografia_pinhole(0.0)   # mede contra a camera suposta reta
		print("MEDE_GUINADA: calibracao da camera, o carro NAO anda. Carro parado e paralelo a uma fita amarela reta", flush=True)
	if CAMERA_ULTIMO_QUADRO and hasattr(car, 'get_image_t'):
		MAPA_ATRASO_CAMERA = ATRASO_SEM_FILA   # o quadro e carimbado na chegada: a compensacao e so exposicao + USB
		print(f"CAMERA: quadro mais recente, carimbo na chegada; compensacao {MAPA_ATRASO_CAMERA} s", flush=True)
	sonar_log, lateral_log = [], []
	stop_event = threading.Event()
	thread_visao = None
	try:
		if _novo():
			_metodo_novo()   # fva_car antigo no carro: o erro sai aqui, antes de o carro andar
		car.start_mission()
		_estado['linha'] = (car.t, 0.0, 0.0, 0.0)   # ainda sem fita
		inicia_gravacao(car)
		inicia_video(car)
		thread_visao = threading.Thread(target=vision_func, args=(car, stop_event), daemon=True)
		thread_visao.start()
		_laco_de_controle(car, sonar_log, lateral_log)   # o controle fica na thread principal
	finally:
		stop_event.set()
		if thread_visao is not None:
			thread_visao.join(timeout=1.0)
		_salva_logs(car, sonar_log, lateral_log)   # salva mesmo com erro: o log e o que explica o erro
		car.close()
		_salva_quadros(car)   # demora alguns segundos: so depois que o carro parou

########################################
# main
########################################
if __name__ == "__main__":
	_imprime_configuracao()
	corrida(_cria_carro())
	print('Terminou...')
