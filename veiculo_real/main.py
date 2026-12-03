# -*- coding: utf-8 -*-
########################################
# Disciplina: Topicos em Engenharia de Controle e Automacao IV (ENG075):
# Fundamentos de Veiculos Autonomos - 2026/2
# Professores: Armando Alves Neto e Leonardo A. Mozelli
# Cursos: Engenharia de Controle e Automacao
# DELT - Escola de Engenharia
# Universidade Federal de Minas Gerais
########################################
# CARRO REAL: segue o corredor de cones com o Stanley (camera), velocidade pelo PD + feedforward
# e supervisor ADAS (ultrassom). Cada corrida grava car.csv, sonar.csv, lateral.csv e (com ARUCO) aruco.csv.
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
#   [LIMITES]    V_GUARDA, teto do acelerador, corredor perdido  (usados em [VELOCIDADE], [DIRECAO], [CONES])
#   [VELOCIDADE] KP, TD, K_FF, TAU_FF                        PD + feedforward, alvo, rampa, corredor perdido
#   [CONTROLE]   --                                          control_func: o ciclo de controle (junta tudo)
#   [FUZZY]      F_PARE, PTS_REF_*                           supervisor fuzzy (fator de velocidade pela confianca)
#   [ADAS]       sonar, frenagem, lider                      emergencia e camada suave
#   [CAMERA]     altura, FOV, horizonte inicial              homografia pixel -> chao
#   [CONES]      Lab, formato do cone, corredor              cones -> corredor (e, psi_e, c); arco de circulo (_circulo, _no_eixo)
#   [MAPA]       atraso da camera, casamento, esquecimento   pose (giroscopio + odometro), mapa local de cones
#   [ARUCO]      LADO_ARUCO, votacao                         (usados em [QUADRO]: _processa_aruco; fva_car/aruco.py)
#   [PROVA1]     RAMO_PADRAO, DX_INVERSAO, D_PARE_ARUCO      ramo do Y pela ordem das cores, decisao pelo ArUco, parada no ID 0 (fva_car/prova1.py)
#   [QUADRO]     --                                          processa_quadro: um quadro da camera -> medida do corredor (+ ArUco)
#   [DIRECAO]    Stanley, L_CARRO, BATENTE                   Stanley, previsao do corredor entre quadros
#   [CAMINHO]    -- (numeros em fva_car/caminho.py)          CAMINHO = 'novo': fileiras de cones no lugar de visao, Stanley e velocidade
#   [VIDEO]     taxas e cores do video                      quadro da GUI, gravacao do mp4 e dos quadros
#   [THREAD]     --                                          thread de visao
#   [LOGS]       TELEMETRIA_HZ                               car.csv, sonar.csv, lateral.csv, aruco.csv, prova1.csv, telemetria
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
CAMINHO        = 'novo' # 'atual' = metodo de hoje | 'novo' = fileiras de cones (fva_car/caminho.py; SPEC_CAMINHO.md)
PLANEJADOR_NOVO = 'fileiras'   # (so com CAMINHO = 'novo') 'fileiras' = o planejador de cadeias | 'arcos' = arcos candidatos sobre o mapa, sem fileiras nem lado de cor (caminho.tentaculos). Replay de 30/10: caminho >= 1,5 m em 46-91% dos quadros contra 37-72%, MAS em malha fechada no simulador (n=12) foi pior: hoje_dir 8/12 contra 11/12 e |e| maior. Experimental
EXIGE_GIRO_NOVO = False     # True = o metodo novo fica parado sem giroscopio (como era). False = sem giroscopio o rumo vem do modelo (car.w), como no 'atual'

# --- SEGURANCA
ADAS_ON        = False  # False = sem supervisor (SEGUREM o carro)
EXIGE_DIRECAO_AUTO = False   # chave de DIRECAO do radio em RC (ou radio sem sinal: o car.py esterca -20 graus sozinho): o carro NAO anda e avisa na saida
LARGADA_SONAR  = True   # [PROVAS 1 e 2] True = o carro so anda depois de o ultrassom VER o obstaculo da largada e ver ele SAIR (numeros em [PARTIDA], fva_car/largada.py, SPEC_LARGADA.md).
                        # Confira no console "LARGADA: ARMADO" antes de cada tentativa: sem isso o sonar nao esta vendo o obstaculo. False = anda ao ligar (como antes de 03/12)
ARUCO          = True   # [PROVAS 1 e 2] le ArUco (DICT_5X5_100, IDs 0-4) e publica id confirmado, distancia e rumo em _estado['aruco'] e no aruco.csv.
                        # NAO muda direcao nem velocidade (numeros em [ARUCO], fva_car/aruco.py, SPEC_ARUCO.md)
PROVA          = 1      # [PROVAS] 0 = so o corredor (como antes de 03/12) | 1 = prova 1: ramo do Y pelo ID 1/2 e parada no ID 0 (numeros em [PROVA1], fva_car/prova1.py, SPEC_PROVA1.md).
                        # Exige ARUCO. Vale nos dois CAMINHOs (03/12: no 'novo' o filtro de ramo tambem limpa o mapa do Planejador)

# --- MAPA LOCAL DE CONES (numeros no bloco [MAPA])
MAPA_CONES     = True  # True = os cones ja vistos ficam guardados no referencial do odometro (rumo pelo giroscopio) e o corredor e ajustado com eles: nao some quando so 1 cone esta a vista. Tambem corrige o atraso da camera (MAPA_ATRASO_CAMERA)
USA_GIRO       = False  # False = ignora o giroscopio MESMO PLUGADO (decisao de 01/12: com IMU o esterco oscila ~3x mais em 1-3 Hz). Antes desta chave o codigo usava a IMU sempre que ela respondia: as 4 corridas do colega de 01/12 a noite rodaram COM giroscopio
FONTE_UNICA_MAPA = True  # (so vale com MAPA_CONES) True = o corredor sai SO do mapa (o quadro entra no mapa antes do ajuste, entao a informacao nova ja esta la); se o mapa falha, sem medida (a previsao segue). Sem troca entre mapa e quadro:
                         # a troca dava salto mediano de 16 cm e 13 graus (logs reais de 19 e 24/11). False = MAPA_PRIMEIRO decide a ordem e o outro e plano B. Replay de 14 corridas (26/11): ruido de e 3,0 -> 1,8 cm, p90 18,6 -> 10,0 cm, cobertura 81% igual
REINICIA_MAPA  = 4       # (so vale com FONTE_UNICA_MAPA) quadros SEGUIDOS em que o quadro sozinho discorda do mapa (|de| > PORTAO_REINICIO_E ou |dpsi| > PORTAO_REINICIO_PSI, ou o mapa nao da corredor): o mapa esta errado, recomeca so com o quadro atual. 0 = nunca
MAPA_PRIMEIRO  = True  # (so vale com MAPA_CONES e FONTE_UNICA_MAPA = False) True = o corredor sai primeiro dos cones do MAPA (com os de perto, que a camera nao ve) e o quadro sozinho e o plano B. False = quadro primeiro, mapa so de reserva (~4% dos quadros na simulacao). Sem vencedor claro com caos na deteccao (analise/sim_caos.py)
AJUSTE_ROBUSTO = True  # [ESTIMATIVA 02/12] True = o ajuste das fileiras tira UM cone por vez (o pior) e reajusta ate todos ficarem a menos de JANELA_CONES. False = 2 passadas (a 1a com TODOS):
                       # um falso positivo guardado no mapa (fora do campo, nunca sai por faltas) entortava a 1a passada (k livre), ela deixava < 3 cones e o mapa inteiro virava None
JANELA_CRESCENTE = 2   # [CAMINHO 02/12] 0 = desligada | 1 = sempre | 2 = so SEM previsao (perdido ou parado). O arco unico so vale PERTO: ajusta primeiro os cones a menos de JANELA_PERTO m do eixo dianteiro
                       # e acrescenta os mais longe so se caem a menos de JANELA_CONES desse arco. Na entrada do grampo o mapa tem 14-18 cones, metade do U e da outra perna: o ajuste com TODOS (tirando o pior
                       # um a um) acabava na fileira da outra perna (s 4,2 m) ou em None, e o carro parado nunca saia (volta_a, sementes 2/10/11). 1 = sempre: volta +4 mas curva_dir/esq -7 (bancada, n = 24)
PREVISTA_EXPIRA_T = 1.5   # [CAMINHO 02/12] s -- 0 = desligada. Sem medida ha mais que isto, a previsao deixa de valer (portao de cones e de medida), como ja deixava por D_SEM_FITA m andados:
                       # PARADO, sem_fita nao cresce e uma previsao errada valia para sempre (volta_a semente 5: psi previsto -60 graus, verdade -15, 10 s parado). Com JANELA_CRESCENTE 2, bancada
                       # (7 pistas, sementes 0-11 e 100-111): limpas 125 -> 132 de 168 (volta_a 9 -> 12, volta_b 8 -> 10, retorno 19 -> 20), zz e e da reta iguais. So a expiracao: 130; so a janela: 125.
                       # Videos reais (4): cobertura +1 a +4 pontos com as duas (so a expiracao: +0 a +2). Nao testado no carro real
FALTA_POR_PROJECAO = True  # [ESTIMATIVA 02/12] True = cone do mapa so ganha falta (MAPA_FALTAS) se o pe dele PROJETA dentro das linhas/colunas que a visao usa. False = faixa x 0,5-3 m e angulo 24 graus
                           # medidos do EIXO DIANTEIRO: a camera esta 17,5 cm a frente e a linha 380 e x = 0,65 m, entao cone a 0,5-0,65 m ou na borda ganhava falta sem poder ser visto e o mapa apagava justo os de perto
REINICIO_POR_CASAMENTO = True  # [ESTIMATIVA 02/12] (REINICIA_MAPA) "o mapa esta errado" = em REINICIA_MAPA quadros seguidos, menos da metade dos cones do quadro a x < REINICIO_X_PERTO (>= 3 deles)
                           # casou com um cone do mapa (porta da AMZ: o quadro so vale se casa com os marcos). False = o e/psi do QUADRO SOZINHO, extrapolado ate x = 0, discorda do mapa (0,25 m / 15 graus):
                           # na curva o quadro tem 3-5 cones a 1,7-3,2 m, k ~ 0, e erra e +0,6 a +0,7 m e psi -16 a -31 graus (verdade ~0) com o mapa certo a 1 cm: o reinicio trocava o mapa bom por ele
PORTAO_CONES_PREVISTA = True  # [ESTIMATIVA 02/12] com previsao valida, so entram no ajuste os cones a menos de largura/2 + MAPA_PORTAO_E do centro PREVISTO (associacao com porta, antes do ajuste).
                           # False = todos. No retorno o mapa guarda cones da OUTRA perna da pista (2-4 m ao lado): o ajuste escolhia aquele corredor (e 4 m, psi 70 graus de erro, previsao certa a 1 cm),
                           # o portao depois do ajuste rejeitava 266 quadros seguidos e o carro parava (volta_a, semente 0)
COR_ACUMULADA  = True  # [ESTIMATIVA 02/12] True = o casamento quadro-mapa ignora a cor e cada cone do mapa guarda a fracao de vezes em que foi visto verde (cor = maioria; Andresen 2020 e AMZ:
                       # cor como contagem no tempo). False = so casa com a mesma cor: um quadro com a cor trocada criava um cone-fantasma da outra cor no mesmo lugar, que fora do campo nunca sai,
                       # e o par verde+vermelho colado tirava o ajuste do corredor (volta_a semente 0: o carro parou 15 s numa curva com 14 cones no mapa e nenhuma medida)
LADO_SO_APRENDIDO = True   # [ESTIMATIVA 02/12] True = corredor de UMA cor so vira medida depois que o lado das cores foi aprendido num quadro com as duas. False = antes disso supoe verde a esquerda:
                           # na pista de hoje (verde a DIREITA) a 1a medida, so com vermelhos, saiu e = +1,20 m (verdade -0,06) e virou a previsao (hoje_reta semente 107)
LADO_FIXO      = 1    # [REGRA DA PROVA 03/12] lado do VERDE: 1 = esquerda (regra: verde = limite esquerdo, vermelho = direito, sempre) | -1 = direita (pista de 01/12) |
                     # 0 = aprende pelas cores (LADO_EVIDENCIA, LADO_SO_APRENDIDO; pista sem regra). Fixo: uma cor so ja vira medida desde o 1o quadro e o lado nunca inverte.
                     # Bancada (7 pistas, sementes 0-11 e 100-111, verde a esquerda): 136 -> 137 limpas de 168. Rejeitar ajuste de duas cores com o verde a direita foi testado e saiu
                     # (replay real: medidas 87 -> 54%; os videos antigos nao seguem a regra)
LADO_EVIDENCIA = 20  # [PROPOSTA esp_lado 02/12] 0 = como era (o lado das cores = o do ULTIMO ajuste com as duas cores). > 0 = o lado e evidencia acumulada: cada ajuste de duas cores vota
                     # com peso = cones da cor MENOS vista que o ajuste final encaixou, so se esse peso >= COR_MIN_CONES e a largura medida esta a menos de LADO_TOL_LARG da aprendida;
                     # a soma fica limitada a +-LADO_EVIDENCIA (para virar, a evidencia contraria tem de vencer a acumulada). O 1o voto da corrida nao passa pelos filtros (lado aprendido tao cedo quanto antes).
                     # Bancada hoje_dir sem 105: UM verde falso (o robusto tirou os outros verdes, nv 1 contra 5 vermelhos, largura 0,55 contra 1,16) invertia o lado e o carro parou: agora 12/12.
                     # Dados reais (4 videos de 30/10): inversoes do lado 0/4/23/2 -> 0/0/0/0, cobertura e saltos iguais. Sem o filtro de largura: 4 inversoes na 100205. Limite 5, 20 ou 1e9: mesmo resultado
CAMERA_ULTIMO_QUADRO = False  # True = uma thread da camera esvazia a fila do V4L2 e a visao pega sempre o quadro mais recente, carimbado quando ele CHEGOU (car.get_image_t). False = cap.read() com a fila cheia (carimbo = antes do read; idade do quadro 30-200 ms, variavel). Com True a compensacao vale ATRASO_SEM_FILA, nao MAPA_ATRASO_CAMERA. Nao testado no carro real (19/11)

# --- SUPERVISAO (cada medida vira a previsao; parada por D_SEM_FITA e T_SEM_FITA no 'nitido')
SUPERVISOR     = 'fuzzy'   # 'fuzzy' = fator de velocidade de 0 a 1 pela confianca (v_alvo * fator; abaixo de F_PARE o carro freia) | 'nitido' = so D_SEM_FITA e T_SEM_FITA
PARTIDA_LIVRE  = True   # True = na 1a partida (ate v >= V_PARTIDA) o alvo e V_REF, sem descer pelo esterco (V_CURVA) nem pelo fator do fuzzy: o carro vence a faixa morta do ESC e sai do lugar. Abaixo de F_PARE o fuzzy ainda freia. False = o alvo de sempre. Nao testado no carro real (19/11)
PROPAGA_COM_GIRO = True  # True = entre quadros a previsao do corredor anda com o esterco EFETIVO, inferido do giroscopio (delta = atan(L_CARRO * w / v)), e nao com o esterco COMANDADO (que chega ~0,27 s atrasado, com ganho ~0,85: a 1 m/s ou mais o erro da previsao vira tranco de 15-30 graus a cada quadro novo). Sem giroscopio ou abaixo de V_GIRO_MIN: o comandado. Nao testado no carro (19/11)
VEL_POR_CURVATURA = True # True = o alvo de velocidade cai pela curvatura MEDIDA a frente (limite v^2*kappa <= A_LAT_CURVA), alem de cair pelo esterco atual. False = so pelo esterco (V_CURVA). O esterco chega ~0,5 s depois da curva aparecer: a 1,5 m/s isso e 0,75 m de curva sem freio.
                          # Cones: a curvatura vem de um ajuste separado (_curva_a_frente, PESO_K_FRENTE), ~2 m antes da curva. Simulador (26/11): a 0,7 m/s nao muda nada; a 1,0-1,2 m/s entra mais devagar
                          # (R 1,5: 0,45 contra 0,63 m/s) mas nao melhorou erro nem chegadas (o freio pelo esterco ja bastava la). O sim freia melhor que o carro real (so desliza, ~0,6 m/s^2): testar na pista
CONTROLADOR    = 'pp'   # 'stanley' | 'pp' (pure pursuit ADAPTATIVO do colega, ver [DIRECAO]: no carro real em 01/12 fez todas as curvas). Simulador sem IMU (agente4, 01/12): o pp zera o esterco no batente em reta (22% -> 0-1%) e e menos oscilante; na curva so ajuda onde ha caminho. Nao testado no carro real
FF_CURVATURA   = False   # (so com 'stanley') True = o Stanley ganha o esterco que a curvatura medida pede (atan(L*kappa)/G_ESTERCO). Sem ele o carro corre por fora na curva: e ~ (K_SOFT+v)/K * tan(L*kappa) = 16 cm a 0,8 m/s e raio 1,5 m (logs de 23/11: +13 cm na esquerda, -8 na direita)

# --- PARTIDA E BAIXA VELOCIDADE (analise de 1/12, analise/partida_1dez/; numeros no bloco [PARTIDA])
LEI_PARTIDA    = 'remendo'  # (ligado como no teste do colega em 01/12, que fez todas as curvas)  False | 'remendo' (= True) | 'th' (remendo + malha de acelerador, ver _u_th). 'remendo' = (1) arrancada por limiar: acelerador rapido ate perto do limiar de arrancada aprendido e devagar ate v > V_MOVE (hoje 3-13 s parado com u = KP*V_REF = 0,14); (2) caminho perdido / fuzzy < F_PARE = PAUSA: segura o acelerador por T_PAUSA e depois baixa so ate o piso (limiar - PISO_MARGEM), sem zerar a lei; so PARA de verdade (u = -1 ate 0, zera a lei) depois de T_PARA, no ADAS ou carro preso; (3) acelerador limitado a limiar + (vdes + V_FOLGA)/G_NOM (sem windup: a 061115 foi de 0 a 1,15 m/s). False = a lei de sempre. Nao testado no carro real
WATCHDOG_S     = None   # s -- (servos.py) None = desligado. Sem set_torque por este tempo (laco de controle travado: 0,2 a 3,8 s em 25 corridas) o servos.py nao deixa mais o acelerador SUBIR (segura se o ultimo u era positivo); sem set_torque por 4x este tempo ele baixa o acelerador (u equivalente -0,5). Sem isto, o u = +1 do instante da trava sobe 12,5 graus em 1,3 s (063116: v 1,59). Sugestao: 0.25. Nao testado no carro real

# --- VIDEO E GRAVACAO
VIDEO_VISAO    = True   # transmite a visao para a aba Camera da GUI, porta 8080
GRAVA_QUADROS  = True   # guarda quadros crus da camera para testar a visao offline (analise/compara_filtros.py)
GRAVA_VIDEO    = True   # grava camera.mp4 + video_timestamps.csv (t = car.t) na pasta da corrida, em thread propria do camera.py
VIDEO_BEV      = True  # True = o video da GUI ganha, ao lado do quadro, a vista de cima (bird's eye) do chao: cones vistos (circulos), cones do mapa (quadrados), corredor medido (magenta) e previsto (ciano). So depuracao: a vista de cima nao entra no controle

########################################
# PARAMETROS [ENSAIO] condicoes da corrida
########################################
V_REF          = 1   # m/s -- velocidade de cruzeiro na reta
V_CURVA        = 0.7    # m/s -- alvo com a direcao no batente (entre 0 e 20 graus cai linear de V_REF ate aqui)
TAXA_RAMPA_V   = 0.9    # m/s^2 -- inclinacao maxima da referencia, subindo e descendo
A_LAT_CURVA    = 0.33   # m/s^2 -- (so vale com VEL_POR_CURVATURA) aceleracao lateral admitida: v <= sqrt(A_LAT_CURVA / curvatura). 0,33 = a curva de raio 1,5 m a 0,7 m/s, a velocidade em que ela foi validada (analise/sim_curva_mapa.py); raio 3 m -> 1,0 m/s, raio 5 m -> 1,3 m/s. Ainda sem medida no carro
ANTECIPA_DIRECAO = 0.33  # s -- (0 desliga; SO no 'stanley': o 'pp' nao usa) o Stanley age sobre a fita prevista este tempo a frente (o atraso medido da direcao e 0,30-0,36 s): a roda vira antes da curva
E_MAX_CONES    = 0.85 #valor original 0.6    # m -- corredor com |e| maior que isto e descartado. 0,6 = o de antes; o carro que abre na curva e passa da fileira para e nunca mais anda (26/11: e 0,7-1,0 m por 25 s)
PESO_K_FRENTE  = 0.05  # (so vale com VEL_POR_CURVATURA) a priori da curvatura no ajuste separado que so serve ao limite de velocidade (a do Stanley usa PESO_K)
TAU_CURVATURA  = 0.3   # s -- filtro da curvatura medida para o limite de velocidade: a medida pula entre quadros e o carro nao freia por um quadro ruim
V_PARTIDA      = 0.3    # m/s -- (so vale com PARTIDA_LIVRE) a partida livre acaba na 1a vez que o carro passa desta velocidade
T_SEM_CAMINHO  = 0.0    # s -- (so CAMINHO = 'novo', sem ADAS) 0 = desligada. Queda do caminho de ate este tempo: segura o acelerador (u = 0) em vez de frear (u = -1, filtros zerados). O servos.py INTEGRA u: freio de 0,1 s tira 7x o que 0,1 s de u = 0,14 poe, entao 1 quadro sem caminho a cada 10 impedia o carro de sair do lugar (1/12). Passou deste tempo: freia como sempre. Sugestao: 0.5
TEMPO_CORRIDA  = 40.0   # s -- duracao da corrida

########################################
# PARAMETROS [LIMITES] seguranca (usados em varios pontos)
########################################
V_GUARDA       = 5    # m/s -- acima disto u = -1 (None desliga). So protege abaixo do VELMAX 1,5 do car.py: acima dele o car.py zera u e o acelerador congela
ACELERADOR_MAX = 20.0   # graus -- teto do acelerador. So limita abaixo do teto do servos.py (~18 graus). Graus -> m/s muda com bateria e piso
D_SEM_FITA     = 0.6    # m -- andou isto sem ver fita: freia ate ela voltar
T_SEM_FITA     = 1.0    # s -- este tempo sem medida da fita: freia tambem (nao depende do encoder)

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
# PARAMETROS [PARTIDA] lei de partida e baixa velocidade (a chave LEI_PARTIDA esta em CHAVES). th = acelerador do servos.py em GRAUS (car.atuador.th_pwm):
# o servos.py integra u, entao u constante poe 9,46 graus/s por unidade de u. Planta (analise/partida_1dez/): v = G*max(0, th - DB), G ~0,14 m/s por grau, DB ~4 graus
########################################
TH_ARR_INI     = 4.6    # graus -- limiar de arrancada ANTES de aprender (mediana de 100+ partidas de 29-30/10: th reconstruido quando v > 0,05). Depois da 1a partida vale o aprendido
ZONA_LENTA     = 1.0    # graus -- sobe rapido (U_ARR) ate limiar - ZONA_LENTA e devagar (U_BUSCA) dai ate o carro andar
MARGEM_REARR   = 0.5    # graus -- nas partidas depois da 1a (limiar ja aprendido) o acelerador vai direto a limiar + isto
U_ARR          = 0.5    # u da subida rapida (4,7 graus/s). A 1a partida das corridas de 1/12 ja era assim (u = 0,5 por 0,5 s) e arrancou em 4 graus
U_BUSCA        = 0.15   # u da busca do limiar (1,4 graus/s, como a lei antiga: o limiar aprendido sai com o mesmo vies de ~0,7 graus)
V_MOVE         = 0.05   # m/s -- v medido (media movel de 20) acima disto = o carro arrancou
T_ATRASO_DET   = 0.5    # s -- do inicio do movimento ate v > V_MOVE (atraso da planta ~0,2 s + media movel); o limiar aprendido = th da deteccao - 9,46*U_BUSCA*T_ATRASO_DET
V_REPOUSO      = 0.03   # m/s -- abaixo disto por T_REPOUSO s o carro esta parado (volta a arrancada)
T_REPOUSO      = 0.5    # s
TH_ARR_MAX     = 11.0   # graus -- a busca desiste aqui (carro preso / sem tracao: a 061115 e a 060229 passaram de 15 graus sem andar). Abaixo da v ~1 m/s que 11 graus dariam solto
T_PRESO        = 3.0    # s -- solta o acelerador por este tempo e tenta de novo, N_TENTATIVAS vezes (depois fica parado ate o caminho cair por T_PARA)
N_TENTATIVAS   = 3
G_FF           = 0.20   # m/s por grau -- o MAIOR G medido: o alvo de acelerador da subida (limiar + vdes/G_FF) nunca empurra demais
K_TH           = 0.5    # u por grau de erro do acelerador na subida (satura em U_SUBIDA)
K_IN           = 1.0    # (LEI_PARTIDA = 'th') u por grau de erro do acelerador (malha interna: constante de tempo 1/(9,46*K_IN) = 0,1 s)
KI_TH          = 3.0    # (th) graus/s de ajuste do acelerador por m/s de erro de velocidade (malha externa lenta: G*KI_TH = 0,4 rad/s, bem abaixo do atraso 0,8 s da planta)
TRIM_MAX       = 4.0    # (th) graus -- limite do ajuste da malha externa (cobre G de 0,09 a 0,3 com G_FF 0,2 em V_REF 0,7: anti-windup por limite + integra so com a malha interna seguindo)
T_LEAD         = 0.6    # s -- (th) avanco: o alvo de acelerador ganha T_LEAD*dvdes/dt/G_FF (o tau da planta; a velocidade nao fica atras da rampa)
U_SUBIDA       = 0.4    # u maximo na subida (3,8 graus/s)
T_SUBIDA       = 3.0    # s -- a subida acaba aqui, ou quando v > FRACAO_SUBIDA*vdes, e a lei de sempre (PD + FF) assume
FRACAO_SUBIDA  = 0.85
G_NOM          = 0.14   # m/s por grau -- G tipico (1/12 ajustado: 0,14; bateria fraca 0,09; 1/10 ate 0,3): o teto do acelerador e limiar + (vdes + V_FOLGA)/G_NOM
V_FOLGA        = 0.35   # m/s -- folga do teto acima do vdes (com G 0,09 o carro ainda chega a 97% de V_REF)
T_PAUSA        = 0.5    # s -- caminho perdido ate aqui: segura o acelerador e a referencia (u = 0)
T_PARA         = 2.0    # s -- caminho perdido por mais que isto: parada de verdade (u = -1 ate 0, lei zerada). ADAS: parada de verdade na hora
PISO_MARGEM    = 1.5    # graus -- na pausa o acelerador baixa so ate limiar aprendido - isto (abaixo do limiar o motor nao empurra: o carro desacelera igual, e o retorno leva ~0,5 s e nao 3 s)
# largada pelo ultrassom (chave LARGADA_SONAR). Verificacao: analise/verifica_largada.py
D_OBSTACULO_LARGADA = 0.10   # m -- distancia do obstaculo da largada (ajuste no dia da prova)
FOLGA_OBSTACULO = 0.10   # m -- leitura valida ate D_OBSTACULO_LARGADA + isto = obstaculo
D_LIVRE_LARGADA = 0.40   # m -- leitura valida alem disto (ou sem eco) = livre; entre os dois = desconhecido (histerese)
T_ARMA_LARGADA  = 1.0    # s -- obstaculo visto sem interrupcao por este tempo: arma
T_CONFIRMA_LARGADA = 0.3 # s -- (armado) livre sem interrupcao por este tempo: larga. Camada 3 (03/12): latencia p50 0,38 s; largada falsa 0% sem falha, pino preso e thread parada,
                         # 0,2% com 1% de sem-eco (limite de 95% da caixa parada: 0 falhas em ~300 pings). 0,5 s da 0% mas 0,58 s: decisao do dono pelo menor tempo esperado (0,40 x 0,58 s)
IDADE_MAX_SONAR = 0.2    # s -- tentativa do sonar mais velha que isto = desconhecido. TEM de ser < T_CONFIRMA_LARGADA (o main recusa partir)

########################################
# PARAMETROS [ARUCO] leitura do ArUco (chave ARUCO). Verificacao: analise/verifica_aruco.py
########################################
LADO_ARUCO     = 0.13   # m -- lado do quadrado PRETO impresso (o simbolo). Professor, 03/12: caixa 15 x 15 cm, simbolo 13 x 13 cm (a margem branca nao conta).
                        # Confira com regua na pista: x% de erro aqui = x% na distancia. (Os videos de 30/10 tinham marcadores de 4,8 e ~9 cm: nao valem para a prova)
IDS_ARUCO      = (0, 1, 2, 3, 4)   # 0 PARE; prova 1: 1 esquerda, 2 direita; prova 2: 1-4 = saida
ARUCO_A_CADA   = 1      # roda a deteccao a cada N quadros da visao (2 se o Pi nao der conta: proc_ms no lateral.csv)
N_CONFIRMA_ARUCO = 1    # quadros com o ID dentro da janela para confirmar. 1 = o menor N sem confirmacao errada (0 IDs falsos em 0-4 nos videos de 30/10 e em 60295 quadros
                        # simulados) e o unico com P(confirmar) >= 99% a 0,5-0,9 m de lado com LADO 5 cm: N 1/2/3/4 = 100/100/96/90% (sim) e 0/27/35/44% das aparicoes
                        # reais nunca confirmam. Um ID espurio que confirme e desempatado pela contagem de quadros (prova1.decide)
T_JANELA_ARUCO = 1.0    # s (com N 1 nao pesa)

########################################
# PARAMETROS [PROVA1] bifurcacao e parada (chave PROVA = 1). Verificacao: analise/verifica_prova1.py
########################################
RAMO_PADRAO    = 1      # ramo sem NENHUMA leitura do ID 1/2: 1 esquerda, 2 direita
DX_INVERSAO    = 0.6    # m -- vermelho a esquerda de verde a menos disto na frente = divisor do Y. Camada 1: 0,4 perde a ponta com ruido de 5 cm; 0,6 e 0,9 empatam
N_GATILHO      = 2      # quadros SEGUIDOS com o divisor para decidir o ramo. 1 = como era: 3 disparos falsos em 18 corridas sem Y no CAMINHO 'novo', todos de 1 quadro
FOLGA_PARE     = 0.05   # m/s -- parando, acima de v_lim + isto o acelerador e solto (freio por atrito); abaixo, o PD de sempre segue v_lim
FOLGA_CHEGOU   = 0.08   # m -- parando, imovel (v < V_IMOVEL por T_CHEGOU) a menos de D_PARE_ARUCO + isto do ID 0 = chegou: PARADO de vez (o carro
T_CHEGOU       = 0.5    # s    nao anda mais). 03/12: imovel em PARANDO ele voltou a andar sozinho quando o caminho do planejador reapareceu
V_IMOVEL       = 0.02   # m/s  (120839: 34,5 s, chegou a 0,66 m/s). Imovel mais longe que isto e travamento: segue tentando
D_PARE_ARUCO   = 1.40   # m -- MIRA: eixo dianteiro -> face do ID 0 (na regua do ArUco). Area de 03/12 vista nos videos: uma fita transversal a 1,04-1,12 m
                        # do ID 0 (5 medidas, 2 corridas) = borda da frente (dono); area de ~0,8 m para tras (dono) -> centro a 1,45 m. Carro 0,45 m, eixo
                        # 0,08 m atras do para-choque: centrado com o eixo a 1,30 m, folga +-0,175. O freio por atrito passa do ponto 0,09-0,17 m em media
                        # (scratchpad testa_freio_area.py, PARANDO a 2,6-3,0 m): mira 0,10 alem. Se a area for do lado do ArUco da fita: 0,55

########################################
# PARAMETROS [FUZZY] supervisor fuzzy (a chave SUPERVISOR esta em CHAVES)
########################################
F_PARE         = 0.1    # SUPERVISOR 'fuzzy': fator abaixo disto = freia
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
LINHA_HORIZONTE = 130   # pixel -- linha da imagem onde o chao some ao longe: da a inclinacao da camera. 130 = montagem de 24/11 (172 em 19/11)
GUINADA_CAMERA = 4    # graus, + = camera virada para a ESQUERDA do eixo do carro. Era medida com o carro parado e alinhado sobre uma fita reta (corrida de calibracao, removida de main.py em 01/12; analise/mede_guinada.py ficou sem ela). 0 = camera reta (como antes de 26/11).
                        # 5 = estimado no replay de 19/11: zera a discordancia entre memoria e quadro na reta (n = 97 janelas); 24/11 inconclusivo (0 a 6). Erro de 1 grau = 1,7 cm de lado a 1 m e o Stanley esterca 1 grau a mais
RESOLUCAO      = (640, 480)   # (largura, altura) do camera.py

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
JANELA_PERTO   = (2.0, 2.5, 3.0, 4.0, 6.0)   # m -- (JANELA_CRESCENTE) raios do 1o ajuste, do menor ao maior: o 1o que da corredor e o arco de perto. A outra perna do grampo fica a ~2 m de lado (R 1,6)
CONE_MIN_PONTOS = 3     # cones minimos para medir
CONE_MIN_TRECHO = 0.8   # m -- os cones tem que cobrir este trecho em x: 3 ou 4 cones juntos dao inclinacao absurda (visto nos quadros reais)
C_MAX          = 0.6    # 1/m -- teto da meia curvatura medida (raio de 0,8 m)
CONE_MIN_CURVA = 5      # cones e trecho minimos para ajustar a curvatura; menos: mantem a prevista
TRECHO_CONES   = 1.0    # m
CURVA_PRIOR_ZERO = True # True = a curvatura do ajuste e puxada para 0 (reta), nao para a prevista: a prevista realimentava arcos absurdos (arco quase perpendicular ao corredor numa reta, replay 013134). False = puxa para a prevista
PESO_K         = 1.0    # a priori da curvatura (testado junto com CURVA_PRIOR_ZERO; era 0,05, ~ (1 / 0,15 de desvio) / (1 / 0,007 m de erro de 1 px por m^2)). Com CURVA_PRIOR_ZERO = False, volte a 0,05
PORTAO_REINICIO_E = 0.25               # m -- (REINICIA_MAPA) o quadro sozinho "discorda" do mapa acima disto...
PORTAO_REINICIO_PSI = np.deg2rad(15.0) # rad -- ...ou acima disto
LARGURA_CORREDOR = 1.2  # m -- so usado com UMA fileira visivel, ate medir a largura das duas
LARGURA_FILTRO = 0.2    # 0 a 1 -- quanto cada medida nova pesa na largura
LADO_TOL_LARG  = 0.4    # m -- (so com LADO_EVIDENCIA) ajuste de duas cores com largura mais longe que isto da aprendida nao vota no lado (reais de 30/10: a maioria dos votos errados tinha 0,01-0,73 ou 2,6-2,9 m)
PESO_P         = 0.3    # a priori da inclinacao do corredor (p perto da prevista pelo odometro); 0 = so os cones. Pesa contra os cones (peso 1/x^2 cada)
PESO_S         = 1.0    # a priori da posicao do centro (media dos dois s perto da prevista); 0 = so os cones. Simulado: cone desalinhado 6 cm na reta, RMS 6,8 -> 2,0 cm
K_PRIOR_MAX    = 0.05   # 1/m -- os a priori (PESO_P, PESO_S) so valem com a curvatura prevista menor que isto (raio > 20 m): na curva com cones faltando a previsao entorta o ajuste e ele descarta cones bons (simulado)
PERDA_CURVA    = True   # [02/12] sem medida nova, a previsao do corredor curva com a curvatura que o carro EXECUTAVA (k_mem) e anda com o esterco EFETIVO (G_ESTERCO do comandado, SEM_GIRO_TAU s atras).
                        # False = c da ultima medida (~0 na curva: CURVA_PRIOR_ZERO) e esterco comandado agora com ganho 1: a previsao errava psi 25-40 graus para fora e o pp desfazia a curva.
                        # Bancada (sementes 200-211, 0,7 m/s, com as chaves [ESTIMATIVA 02/12]): curva_dir 2 -> 9/12, retorno 1 -> 7/12, hoje_* sem perda. Nao testado no carro real
PERDA_S_FRESCA = 0.15   # m -- medida com menos que isto andado e "fresca": so ai k_mem aprende
PERDA_TAU_K    = 0.3    # s -- filtro de k_mem
PERDA_V_MIN    = 0.45   # m/s -- teto de velocidade perdido numa curva (|k_mem| > PERDA_K_VEL). 0 = sem teto: mais rapido (hoje_dir a 1,0 m/s 16,3 -> 14,7 s) mas menos limpo nas curvas (28 -> 24 de 48)
PERDA_K_VEL    = 0.3    # 1/m -- 0,45 deixaria hoje_dir a 1,0 m/s mais rapido, mas curva_dir cai 28 -> 19 de 36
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
SEM_GIRO_G     = 0.70    # [SEM IMU; ligado em 02/12, era 0] 0 = usa car.w (= v/L*tan(esterco COMANDADO AGORA), ganho 1). >0: sem giroscopio o rumo do mapa integra w = SEM_GIRO_G * v/L * tan(esterco de SEM_GIRO_TAU s atras).
                         # 0,70 = G_ESTERCO medido com giroscopio (23/11); 0,3 s = atraso medido. Simulador (curva_dir, 6 corridas): o rumo do mapa errava 18-32 graus em 3 s na curva com car.w e 2-4 graus com isto,
                         # e os cones guardados giravam junto (0,7-1 m de lado a 2 m). Se a direcao do carro mudar (ganho/atraso), remedir
SEM_GIRO_TAU   = 0.3     # s -- atraso do esterco (medido 0,30-0,36 s)
COR_MIN_CONES  = 2      # [PROPOSTA agente3, 1/12] 0 = desligada. Uma cor so vira fileira com >= este numero de cones; com menos, o corredor sai da OUTRA cor + a largura aprendida, e lado/largura nao sao aprendidos nesse quadro (cone solto, falso positivo ou um verde distante, virava fileira e girava lado e largura)
CONSENSO_MAPA  = True   # [PROPOSTA] True = o portao contra a previsao (MAPA_PORTAO_E/PSI) so descarta a medida do mapa se o quadro SOZINHO nao concorda com ela (PORTAO_REINICIO_*): dois estimadores independentes que concordam valem mais que a previsao do corredor antigo
E_MAX_PERDIDO  = 1.5     # [PROPOSTA] 0 = desligada. |e| maximo aceito quando a previsao ja expirou (sem_fita >= D_SEM_FITA): perdido, nao ha referencia para comparar, e o E_MAX_CONES fixo trava o carro para sempre (parado nada muda)
MAPA_X_MAX_AJUSTE = 5.0  # m -- cones do mapa mais longe que isto nao entram no ajuste do corredor (a curvatura do limite de velocidade continua com todos)
REINICIO_X_PERTO = 3.0   # m -- (REINICIO_POR_CASAMENTO) so os cones do quadro mais perto que isto julgam o mapa (os de 3-5 m podem ser novos de verdade)
MARGEM_FALTA_PX = 30     # px -- (FALTA_POR_PROJECAO) cone a menos disto da borda lateral da imagem nao ganha falta (detecao ruim na borda)
MAPA_MAX_CONES = 40      # cones guardados no mapa (nunca deve chegar a isto num corredor: guarda os mais perto)

########################################
# PARAMETROS [DIRECAO] Stanley
#   delta = psi_e + arctan(K_STANLEY * e / (K_SOFT + v))
#   e     [m]   distancia lateral da fita ao centro do eixo dianteiro (> 0 = fita a esquerda do carro)
#   psi_e [rad] angulo da fita em relacao ao eixo do carro (> 0 = fita aponta para a esquerda)
########################################
K_STANLEY      = 2.33   # 1/s -- taxa de convergencia do erro lateral
K_SOFT         = 0.7    # m/s -- evita K_STANLEY*e/v explodir com v pequeno. Era 0,2: a 0,3-0,5 m/s o ganho efetivo K/(K_SOFT+v) saturava o batente com 8-14 cm de erro. Simulado (analise/ganho_stanley.py): batente 24% -> 9%, inversoes do esterco 1,06 -> 0,74 /s, |e| 5,7 -> 3,6 cm. Nao testado no carro real
# Pure Pursuit ADAPTATIVO (do colega, testado no carro real em 01/12: fez todas as curvas; unico defeito, andava 'rebolando'): Ld longo na reta, encolhe na curva
PP_LD0         = 0.9    # m -- lookahead base na reta. Era 0,65 (do colega, fez todas as curvas mas 'rebolava' na reta). 0,9 -> Ld ~1,07 m a 0,7 m/s na reta
PP_KV          = 0.25   # s -- Ld cresce com v na reta
PP_K_CURV      = 2.0    # -- Ld = Ld_reta / (1 + PP_K_CURV*|kappa|). Era 1,2. Subiu junto com PP_LD0 para o Ld da CURVA ficar igual ao do colega (kappa 0,5: 0,52 -> 0,54 m): so a reta alonga
PP_LD_MIN      = 0.50   # m -- piso em curva fechada
PP_LD_MAX      = 1.15   # m -- teto na reta
PP_CURVA_FATOR = 0.70   # -- fracao do termo de curvatura no alvo (0,25 se cortar por dentro; 0,75 se abrir por fora)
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
# PARAMETROS [VIDEO] taxas e cores do quadro da GUI
#   vermelho/verde = cones | magenta = centro do corredor | branco = eixo do carro | ciano = linha do horizonte da visao (CONE_LINHAS)
########################################
VIDEO_HZ      = 10.0   # Hz -- quadros do video; a compressao so roda com a GUI conectada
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
# CODIGO [VELOCIDADE] controle de velocidade (PD + feedforward), alvo, rampa, chave de direcao do radio, corredor perdido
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

def _th_graus(car):
	# acelerador do servos.py em graus (u integrado, 0 a ~18); 9,46 graus/s por unidade de u
	return float(np.rad2deg(car.atuador.th_pwm))

def _resincroniza_lei(vdes):
	# pausa curta: os filtros ficam na referencia, nao em 0 (o _zera_lei da retomada dava dvdes/dt = 0,6/TAU_VDES -> u = +1: v 1,59 na 063116)
	_vdes_filt.reset(vdes)
	if 'vdes_ma' in _estado:
		_estado['vdes_ma'].reset(vdes)
	for chave in ('derro', 'erro_ant', 'dvdes_ant'):
		_estado.pop(chave, None)

def _u_th(car, vdes, lim, th, piso):
	# LEI_PARTIDA = 'th': controle NO ACELERADOR, que o servos.py integra e o car.atuador.th_pwm mede (sem windup: o estado e medido, nao reconstruido).
	# alvo de acelerador = limiar + (vdes + T_LEAD*dvdes/dt)/G_FF + ajuste lento por erro de velocidade (limitado a +-TRIM_MAX); malha interna u = K_IN*(alvo - th)
	dt = max(car.dt, 1e-3)
	vdes_ant = _estado.get('th_vdes_ant', vdes)
	_estado['th_vdes_ant'] = vdes
	dvdes_dt = (vdes - vdes_ant) / dt
	alvo = lim + (vdes + T_LEAD * dvdes_dt) / G_FF if vdes > 0.05 else piso
	trim = _estado.get('th_trim', 0.0)
	teto = lim + (vdes + V_FOLGA) / G_NOM
	alvo_total = float(np.clip(alvo + trim, piso, max(teto, piso)))
	if vdes > 0.05 and abs(alvo_total - th) < 1.0 and abs(dvdes_dt) < 0.3:   # integra so com a malha interna seguindo (anti-windup)
		trim = float(np.clip(trim + KI_TH * (_estado["vdes_ma"].value - car.v) * dt, -TRIM_MAX, TRIM_MAX))
	elif vdes <= 0.05:
		trim = 0.0
	_estado['th_trim'] = trim
	return float(np.clip(K_IN * (alvo_total - th), -1.0, U_SUBIDA))

def _lei_partida(car, v_alvo, pausa):
	# LEI_PARTIDA: o fim do ciclo de controle. v_alvo = alvo de velocidade SEM o corte da pausa; pausa = o caminho/fuzzy pede parada.
	# fases: PARADO -> KICK (sobe rapido) -> BUSCA (sobe devagar ate andar; aprende o limiar) -> SUBIDA (acelerador alvo) -> ANDANDO (PD + FF com teto), PRESO
	p = _estado.setdefault('part', dict(fase='PARADO', lim=TH_ARR_INI, aprendido=False, t_pausa=None, t_fase=car.t, t_rep=None, tentativas=0))
	th = _th_graus(car)
	vdes_alvo, frear_duro = v_alvo, False
	if ADAS_ON:
		vdes_alvo, frear_duro = _adas(car, v_alvo)
	if not pausa:
		p['t_pausa'] = None
	elif p['t_pausa'] is None:
		p['t_pausa'] = car.t
	t_pausa = 0.0 if p['t_pausa'] is None else car.t - p['t_pausa']

	def muda(fase):
		if p['fase'] != fase:
			print(f"PARTIDA {p['fase']} -> {fase} (t = {car.t:.1f} s, acelerador {th:.1f} graus, limiar {p['lim']:.1f}{' aprendido' if p['aprendido'] else ''}, v {car.v:.2f})", flush=True)
			p['fase'], p['t_fase'] = fase, car.t

	if frear_duro or (pausa and t_pausa > T_PARA):   # PARAR de verdade: acelerador a 0, lei zerada, recomeca pela arrancada
		vdes = _rampa_referencia(car, 0.0)
		_zera_lei()
		_estado['th_trim'] = 0.0
		p['tentativas'] = 0
		muda('PARADO')
		car.vref = vdes
		car.set_u(-1.0)
		return
	piso = max(p['lim'] - PISO_MARGEM, 0.0) if p['aprendido'] else 0.0
	if pausa:
		_estado['th_trim'] = 0.0   # (th) o ajuste lento nao atravessa a pausa
		if t_pausa <= T_PAUSA:   # queda curta: o acelerador e a referencia ficam onde estao
			_estado['t_vdes'] = car.t
			car.vref = _estado.get('vdes', 0.0)
			car.set_u(0.0)
			return
		vdes = _rampa_referencia(car, 0.0)   # pausa longa: a referencia desce e o acelerador so ate o piso (la o carro nao tem empuxo, mas a retomada e rapida)
		_resincroniza_lei(vdes)
		car.vref = vdes
		car.set_u(-1.0 if th > piso else 0.0)
		return

	vdes = _rampa_referencia(car, vdes_alvo)
	car.vref = vdes
	u_pi = controlador_longitudinal(car, vdes)   # roda sempre: os filtros nao ficam velhos
	v, lim = car.v, p['lim']
	if p['fase'] == 'ANDANDO':
		if v >= V_REPOUSO:
			p['t_rep'] = None
		elif p['t_rep'] is None:
			p['t_rep'] = car.t
		elif car.t - p['t_rep'] > T_REPOUSO:
			p['t_rep'] = None
			muda('PARADO')
	if p['fase'] == 'PARADO':
		if vdes > 0.05:
			muda('KICK')
		else:
			car.set_u(-1.0 if th > piso else 0.0)   # sem pedido de velocidade: nao sobe
			return
	if p['fase'] == 'KICK':
		if v >= V_MOVE:   # ja andando (empurrado, ou pausa curta com o carro rolando)
			muda('SUBIDA' if p['aprendido'] and LEI_PARTIDA != 'th' else 'ANDANDO')
		elif th < max(lim + MARGEM_REARR if p['aprendido'] else lim - ZONA_LENTA, 0.0):
			car.set_u(U_ARR)
			return
		else:
			muda('BUSCA')
	if p['fase'] == 'BUSCA':
		if v >= V_MOVE:   # arrancou: o limiar e onde o acelerador estava T_ATRASO_DET antes
			p['lim'] = float(np.clip(th - np.rad2deg(0.4 * 0.08 * 5.16) * U_BUSCA * T_ATRASO_DET, 2.0, TH_ARR_MAX))
			p['aprendido'] = True
			muda('SUBIDA' if LEI_PARTIDA != 'th' else 'ANDANDO')
		elif th >= TH_ARR_MAX:
			p['tentativas'] += 1
			print(f"PARTIDA: o carro NAO arrancou ate {th:.1f} graus (tentativa {p['tentativas']}/{N_TENTATIVAS}): preso, sem tracao ou ESC? sonar livre?", flush=True)
			muda('PRESO')
		else:
			car.set_u(U_BUSCA)
			return
	if p['fase'] == 'PRESO':
		if p['tentativas'] < N_TENTATIVAS and car.t - p['t_fase'] > T_PRESO:
			muda('PARADO')
		car.set_u(-1.0)
		return
	lim = p['lim']
	if LEI_PARTIDA == 'th':
		car.set_u(_u_th(car, vdes, lim, th, piso))
		return
	if p['fase'] == 'SUBIDA':
		if v >= FRACAO_SUBIDA * vdes or car.t - p['t_fase'] > T_SUBIDA:
			muda('ANDANDO')
		else:
			u_th = float(np.clip(K_TH * (lim + vdes / G_FF - th), 0.0, U_SUBIDA))
			u_pi = max(u_pi, u_th)
	if th >= lim + (vdes + V_FOLGA) / G_NOM:   # teto do acelerador: sem windup (carro preso ou segurado)
		u_pi = min(u_pi, 0.0)
	car.set_u(u_pi)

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
	# curvatura [1/m, + = esquerda] para o feedforward e a antecipacao: a do ajuste separado dos cones (a do Stanley e puxada para 0)
	return _kappa_frente_sinal(car)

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
		v_alvo = min(v_alvo, max(np.sqrt(A_LAT_CURVA / max(_kappa_frente(car), 1e-3)), V_CURVA))
	if PERDA_CURVA and PERDA_V_MIN and _estado.get('sem_fita', 0.0) >= PERDA_S_FRESCA and abs(_estado.get('k_mem', 0.0)) > PERDA_K_VEL:   # perdido numa curva: devagar
		v_alvo = min(v_alvo, PERDA_V_MIN)
	return v_alvo

def _rampa_referencia(car, v_alvo):
	# a referencia anda ate o alvo com no maximo TAXA_RAMPA_V: o feedforward deriva duas vezes, degrau vira pico
	# PROVA 1: o limite da parada no ID 0 corta o alvo de TODOS os caminhos aqui (a rampa desce a 0,9 m/s^2, mais que o freio real de 0,5: nao segura a lei de A_PLAN 0,3)
	v_alvo = min(v_alvo, _estado.get('v_lim_pare', np.inf))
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
	# instante do quadro da ultima medida que valeu
	t = _estado['linha'][0]
	# com o mapa a medida e carimbada MAPA_ATRASO_CAMERA antes (instante da captura, para a previsao). "Ha quanto tempo sem medida" conta do carimbo do quadro:
	# sem esta soma o fuzzy via toda medida 0,2 s mais velha (fator mediano 0,72, carro 35% mais lento; analise/sim_curva_mapa.py)
	return t + (MAPA_ATRASO_CAMERA if MAPA_CONES else 0.0)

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
	# sem o EKF (removido em 01/12) o desvio, a inovacao e as medidas ignoradas entram como 0: so contam os pontos vistos e o tempo sem medida
	return fator_confianca(0.0, 0.0, _estado.get('n_rel', 1.0), car.t - _t_medida_valida(), 0)

########################################
# CODIGO [CONTROLE] control_func: o ciclo de controle; chama [VELOCIDADE], [FUZZY], [ADAS]
########################################
def _largada_liberada(car):
	# [LARGADA] regulamento das provas 1 e 2: so anda depois de ver o obstaculo e ver ele sair. Roda a cada ciclo (antes da trava do radio: o cronometro nao para)
	if not LARGADA_SONAR:
		return True
	from fva_car import largada as LG   # aqui, como o caminho: um fva_car antigo no carro so cai com a chave ligada
	if 'largada' not in _estado:
		if IDADE_MAX_SONAR >= T_CONFIRMA_LARGADA:
			raise ValueError(f'IDADE_MAX_SONAR ({IDADE_MAX_SONAR}) tem de ser < T_CONFIRMA_LARGADA ({T_CONFIRMA_LARGADA}): thread do sonar parada largaria sozinha')
		print(f"LARGADA: ESPERA (obstaculo a D_OBSTACULO_LARGADA = {D_OBSTACULO_LARGADA:.2f} m)", flush=True)
	e = _estado.get('largada', LG.INICIO)
	(d, valido), (status, idade) = _estado.get('sonar', (4.0, False)), _estado.get('sonar_status', ('INIT', 0.0))
	if e.fase != LG.LARGOU:
		classe = LG.classifica(d, valido, status, idade, D_OBSTACULO_LARGADA, FOLGA_OBSTACULO, D_LIVRE_LARGADA, IDADE_MAX_SONAR)
		novo = LG.passo(e, classe, car.t, T_ARMA_LARGADA, T_CONFIRMA_LARGADA)
		if novo.fase != e.fase:
			print(f"LARGADA: {LG.NOMES[novo.fase]} em t = {car.t:.2f} s (sonar {d:.2f} m, {status})", flush=True)
			if novo.fase == LG.LARGOU:
				_estado['t_largada'] = car.t
		e = novo
	_estado['largada'] = e
	_estado['largada_cod'] = (LG.codigo_status(status), e.fase)
	return e.fase == LG.LARGOU

def control_func(car):
	if not _largada_liberada(car) or (EXIGE_DIRECAO_AUTO and not _direcao_em_auto(car)):   # largada nao liberada, ou o car.set_steer obedece ao radio: nao anda
		_zera_lei()
		_estado['vdes'], _estado['t_vdes'] = 0.0, car.t   # a rampa recomeca do zero quando a trava soltar
		car.vref = 0.0
		car.set_u(-1.0)
		return
	if PROVA == 1 and _prova1_controle(car):
		return
	if _novo():
		_controle_novo(car)
		return
	v_alvo = _alvo_velocidade(car)
	fuzzy = SUPERVISOR == 'fuzzy'
	fator = _fator_supervisor(car) if fuzzy else 1.0
	_estado['fator'] = fator
	partida = PARTIDA_LIVRE and not _estado.get('partiu')   # 1a partida: o alvo nao cai pelo esterco nem pelo fator (so o freio abaixo de F_PARE)
	if partida and abs(getattr(car, 'v', 0.0)) >= V_PARTIDA:
		_estado['partiu'], partida = True, False
	if LEI_PARTIDA:
		_lei_partida(car, V_REF if partida else v_alvo * fator, (fator < F_PARE) if fuzzy else _fita_perdida(car))
		return
	vdes = _rampa_referencia(car, V_REF if partida else v_alvo * fator)
	frear = False
	if ADAS_ON:
		vdes, frear = _adas(car, vdes)
	if (fator < F_PARE) if fuzzy else _fita_perdida(car):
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
# CODIGO [CONES], arco de circulo. O corredor e um arco de circulo (reta = curvatura 0), escrito como
#   y = s + p*x + k*(x^2 + y^2)      circ = (s, p, k)
# E linear em (s, p, k): minimos quadrados direto, sem singularidade na reta (k = 0).
########################################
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

########################################
# CODIGO [CONES] corredor de cones. Cada cone vira um ponto no chao pelo pe da caixa (no_chao); as duas fileiras sao arcos paralelos
#   y = s_lado + p*x + k*(x^2 + y^2)     (mesmos p e k, s diferente: linear em s_esq, s_dir, p, k)
# e o corredor e o arco do meio: sai (e, psi_e, c), que alimenta a previsao, o Stanley e o freio.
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
	if not (JANELA_CRESCENTE == 1 or (JANELA_CRESCENTE == 2 and previsto is None)):
		return _ajusta_corredor(x, y, verde, k_fixo, previsto, peso_k)
	# [JANELA_CRESCENTE] arco de perto (o 1o raio de JANELA_PERTO que da corredor), depois os cones mais longe, do mais perto ao mais longe, um a um: so entra
	# o que cai a menos de JANELA_CONES do arco atual e continua cabendo depois de reajustar. O U do grampo e a outra perna da pista nao entortam o arco de perto
	d = np.hypot(x, y)
	for r in JANELA_PERTO:
		dentro = d < r
		ajuste = _ajusta_corredor(x[dentro], y[dentro], verde[dentro], k_fixo, previsto, peso_k)
		if ajuste is not None:
			break
	else:
		return None
	usa = dentro.copy()
	for i in np.flatnonzero(~dentro)[np.argsort(d[~dentro])]:
		if (ajuste[0] is None and verde[i]) or (ajuste[1] is None and not verde[i]) or _fora_das_fileiras(x[i:i + 1], y[i:i + 1], verde[i:i + 1], ajuste)[0] >= JANELA_CONES:
			continue   # cor que o arco de perto nao tem (sem s para ela), ou longe dele
		usa[i] = True
		novo = _ajusta_fileiras(x[usa], y[usa], verde[usa], k_fixo, previsto, peso_k)
		if novo is None or (_fora_das_fileiras(x[usa], y[usa], verde[usa], novo) >= JANELA_CONES).any():
			usa[i] = False   # so cabe entortando o arco: fica de fora
			continue
		ajuste = novo
	return ajuste

def _ajusta_corredor(x, y, verde, k_fixo, previsto=None, peso_k=None):
	# duas passadas: a segunda sem os cones longe das fileiras (cone de outro corredor, mancha verde no chao). None se nao ha cones
	if COR_MIN_CONES:   # [PROPOSTA] cor com poucos cones nao e fileira: sai do ajuste (a outra cor, se tem cones de sobra, segura sozinha)
		nv, nr = int(np.count_nonzero(verde)), int(np.count_nonzero(~verde))
		if 0 < nv < COR_MIN_CONES and nr >= CONE_MIN_PONTOS:
			x, y, verde = x[~verde], y[~verde], verde[~verde]
		elif 0 < nr < COR_MIN_CONES and nv >= CONE_MIN_PONTOS:
			x, y, verde = x[verde], y[verde], verde[verde]
	usa = np.ones(len(x), bool)
	if AJUSTE_ROBUSTO:   # tira UM cone por vez (o mais longe da sua fileira) e reajusta, ate todos caberem na JANELA_CONES
		while np.count_nonzero(usa) >= CONE_MIN_PONTOS and np.ptp(x[usa]) >= CONE_MIN_TRECHO:
			ajuste = _ajusta_fileiras(x[usa], y[usa], verde[usa], k_fixo, previsto, peso_k)
			if ajuste is None:
				return None
			d = np.where(usa, _fora_das_fileiras(x, y, verde, ajuste), -1.0)
			pior = int(np.argmax(d))
			if d[pior] < JANELA_CONES:
				return ajuste
			usa[pior] = False
		return None
	for _ in range(2):
		if np.count_nonzero(usa) < CONE_MIN_PONTOS or np.ptp(x[usa]) < CONE_MIN_TRECHO:
			return None
		ajuste = _ajusta_fileiras(x[usa], y[usa], verde[usa], k_fixo, previsto, peso_k)
		if ajuste is None:
			return None
		usa = _fora_das_fileiras(x, y, verde, ajuste) < JANELA_CONES
	return ajuste if np.count_nonzero(usa) >= CONE_MIN_PONTOS and np.ptp(x[usa]) >= CONE_MIN_TRECHO else None

def _arco_do_meio(ajuste, peso=1.0):
	# ((s, p, k) do centro, largura medida ou None). O lado de cada cor sai do ajuste (s_verde > s_vermelho: verde a esquerda) e fica
	# guardado. Com uma cor so: centro a meia largura (a ultima medida) dela, para o lado onde essa cor esteve da ultima vez
	# LADO_EVIDENCIA: o lado e a soma dos votos (peso = cones da cor menos vista) dos ajustes de duas cores com largura compativel, limitada a +-LADO_EVIDENCIA
	# Fileiras CONCENTRICAS (mesmos p, k; s diferente): raio rho = (1/2k)*q, q = sqrt(1 + p^2 - 4*k*s). O centro tem o raio MEDIO, nao o s medio: a media dos s
	# erra k*ds^2/(q_v+q_r)^2 (7 cm a R 2,5 m, corredor de 1,2 m; analise/leitura_local.py). Formas estaveis em k -> 0 (viram a media / a meia largura).
	s_verde, s_vermelho, p, k = ajuste
	q = lambda s: np.sqrt(max(1.0 + p * p - 4.0 * k * s, 1e-6))
	if s_verde is not None and s_vermelho is not None:
		qv, qr = q(s_verde), q(s_vermelho)
		largura = 2.0 * abs(s_verde - s_vermelho) / (qv + qr)
		if LADO_FIXO:
			_estado['verde_esquerda'] = LADO_FIXO > 0
		elif not LADO_EVIDENCIA:
			_estado['verde_esquerda'] = bool(s_verde > s_vermelho)
		elif 'verde_esquerda' not in _estado or (peso >= COR_MIN_CONES and abs(largura - _estado.get('largura', LARGURA_CORREDOR)) < LADO_TOL_LARG):
			peso = max(peso, 1.0)
			ev = float(np.clip(_estado.get('lado_ev', 0.0) + (peso if s_verde > s_vermelho else -peso), -LADO_EVIDENCIA, LADO_EVIDENCIA))
			_estado['lado_ev'] = ev
			if ev != 0.0:
				_estado['verde_esquerda'] = ev > 0.0
		return ((s_verde + s_vermelho) / 2.0 + k * (s_verde - s_vermelho) ** 2 / (qv + qr) ** 2, p, k), largura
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
	x, y, verde = _prova1_filtro(x, y, verde)   # (sem PROVA 1 ou antes da decisao: os mesmos cones)
	if not (VEL_POR_CURVATURA or FF_CURVATURA or ANTECIPA_DIRECAO):
		return
	k = _k_da_frente(x, y, verde)
	if k is not None:   # poucos cones (dentro da curva): a curvatura nao e medida, fica a ultima
		_estado['k_frente'] = k

def _k_da_frente(x, y, verde):
	# curvatura [1/m, com sinal: + = esquerda] da curva que VEM: todos os cones, sem JANELA_CRESCENTE, a priori fraca (PESO_K_FRENTE). None com poucos cones. Sem efeito colateral
	if len(x) < CONE_MIN_CURVA or np.ptp(x) < TRECHO_CONES:
		return None
	ajuste = _ajusta_corredor(x, y, verde, 0.0, None, PESO_K_FRENTE)
	return None if ajuste is None else float(np.clip(2.0 * ajuste[3], -2.0 * C_MAX, 2.0 * C_MAX))

def mede_cones(img, prevista):
	# (e, psi_e, c) do CENTRO do corredor no eixo dianteiro, ou None
	cones = detecta_cones(img)
	_estado['desenho_cones'] = (cones, None)
	x, y, verde = _cones_no_chao(cones)
	_prova1_gatilho(x, y, verde, prevista)
	_curva_a_frente(x, y, verde)
	return _corredor_dos_cones(x, y, verde, prevista, cones)

def _corredor_dos_cones(x, y, verde, prevista, cones):
	# o corredor dos cones (x, y no eixo dianteiro; verde = cor) e as mesmas checagens, para o quadro sozinho ou para o mapa. cones = so o desenho
	x, y, verde = _prova1_filtro(x, y, verde)   # (sem PROVA 1 ou antes da decisao: os mesmos cones)
	previsto = _circulo(*prevista) if prevista is not None else None   # (s, p, k) do centro, pela previsao do odometro
	k_prior = 0.0 if (CURVA_PRIOR_ZERO or previsto is None) else previsto[2]
	if PORTAO_CONES_PREVISTA and previsto is not None:   # so cones que podem ser das fileiras do corredor previsto entram no ajuste
		perto = _distancia(previsto, x, y) < _estado.get('largura', LARGURA_CORREDOR) / 2.0 + MAPA_PORTAO_E
		if (verde[perto].any() or not verde.any()) and ((~verde[perto]).any() or verde.all()):   # nunca tira uma COR inteira: com a previsao do lado errado isso travava nele
			x, y, verde = x[perto], y[perto], verde[perto]
	ajuste = ajusta_corredor(x, y, verde, k_prior, previsto)
	if ajuste is None:
		return None
	if LADO_FIXO:
		_estado['verde_esquerda'] = LADO_FIXO > 0
	peso = 1.0
	if LADO_EVIDENCIA and ajuste[0] is not None and ajuste[1] is not None:   # o voto deste ajuste no lado = cones da cor MENOS vista que o ajuste FINAL encaixou
		dentro = _fora_das_fileiras(x, y, verde, ajuste) < JANELA_CONES      # (o robusto tira cones DEPOIS do COR_MIN_CONES: um verde falso sozinho virava a fileira verde)
		peso = float(min(np.count_nonzero(dentro & verde), np.count_nonzero(dentro & ~verde)))
	if LADO_SO_APRENDIDO and (ajuste[0] is None or ajuste[1] is None) and 'verde_esquerda' not in _estado:
		return None   # uma cor so e o lado dela ainda nao foi visto: o centro pode estar dos dois lados
	arco, largura = _arco_do_meio(ajuste, peso)
	if largura is not None and not 0.4 < largura < 2.5:   # cone de outro corredor ou falso positivo: nao e o corredor
		return None
	e, psi, c = _no_eixo(*arco)
	_atualiza_largura(largura)
	_estado['desenho_cones'] = (cones, arco)
	return float(e), float(psi), float(np.clip(c, -C_MAX, C_MAX))

def mede_guia(img, prevista, t_quadro=None):
	return mede_cones_mapa(img, prevista, t_quadro) if MAPA_CONES and t_quadro is not None else mede_cones(img, prevista)

def _pontos_relativos():
	# 0..1: cones que a ultima medida usou, em relacao a "muitos" (para o supervisor fuzzy)
	n = _estado['n_mapa'] if MAPA_CONES and 'n_mapa' in _estado else len(_estado['desenho_cones'][0])
	return min(n / PTS_REF_CONES, 1.0)

########################################
# CODIGO [MAPA] pose e mapa local de cones. O cone e fixo no mundo: guardado no referencial do odometro, continua valendo quando sai do campo
# da camera (so 1 cone a vista junto da parede, cones laterais fora do quadro). Rumo = integral do giroscopio (analise/testa_estacionaridade.py)
########################################
_trava_pose = threading.Lock()

def _w_giro(car):
	# velocidade de guinada do giroscopio [rad/s, sem tirar o vies]; nan sem IMU ou com USA_GIRO = False
	return getattr(car, 'w_imu', np.nan) if USA_GIRO else np.nan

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
	w_giro = _w_giro(car)
	if np.isfinite(w_giro):
		if abs(car.v) < 0.02 and abs(w_giro - p['bias']) < MAPA_BIAS_MAX:   # parado E sem girar: carro girado na mao nao e vies
			p['bias'] += MAPA_BIAS_ALFA * (w_giro - p['bias'])
		w = w_giro - p['bias']
	else:
		w = getattr(car, 'w', 0.0)
		if SEM_GIRO_G:   # sem IMU: w pelo esterco comandado ATRASADO e com ganho (o car.w usa o comando atual com ganho 1)
			h = p.setdefault('sth', deque(maxlen=200))
			h.append((car.t, getattr(car, 'st_log', car.st)))
			ts_, sts_ = zip(*h)
			w = SEM_GIRO_G * max(car.v, 0.0) / L_CARRO * float(np.tan(np.interp(car.t - SEM_GIRO_TAU, ts_, sts_)))
		if _novo() and EXIGE_GIRO_NOVO and not _estado.get('sem_giro'):   # sem giroscopio o metodo novo nao anda ate o fim da corrida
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
	if not COR_ACUMULADA:
		dist[cor_o[:, None] != cor_m[None, :]] = np.inf
	porta = MAPA_RAIO + MAPA_RAIO_X2 * np.asarray(x, float) ** 2
	casou_obs, casou_mapa = np.zeros(len(obs), bool), np.zeros(len(mapa), bool)
	_estado['mapa_casou'] = casou_obs
	_estado['mapa_res'] = residuos = []   # distancia de cada cone casado ao do mapa: mede o quanto a pose (rumo, atraso) bate (analise/replay_mapa.py)
	while dist.size and np.isfinite(dist).any():   # casamento um a um, o par mais proximo primeiro
		i, j = np.unravel_index(np.argmin(dist), dist.shape)
		if dist[i, j] >= porta[i]:
			break
		residuos.append(float(dist[i, j]))
		w = 1.0 / max(float(x[i]), 0.5) ** 2
		mapa[j, :2] = (mapa[j, :2] * mapa[j, 3] + obs[i] * w) / (mapa[j, 3] + w)
		if COR_ACUMULADA:   # coluna 2 = fracao (ponderada) das vezes em que o cone foi visto verde; cor = maioria (> 0,5)
			mapa[j, 2] = (mapa[j, 2] * mapa[j, 3] + float(cor_o[i]) * w) / (mapa[j, 3] + w)
		mapa[j, 3], mapa[j, 4] = min(mapa[j, 3] + w, MAPA_W_MAX), 0.0
		casou_obs[i], casou_mapa[j] = True, True
		dist[i, :], dist[:, j] = np.inf, np.inf
	xm, ym = _mapa_no_carro(mapa, pose)
	if FALTA_POR_PROJECAO:   # o pe do cone cai DENTRO da faixa da imagem que a visao usa (com margem): so ai nao ver e evidencia de que ele nao existe
		u, v, z = np.linalg.inv(H_CHAO) @ np.vstack([xm, ym, np.ones(len(xm))])
		u, v = u / np.where(np.abs(z) > 1e-9, z, 1e-9), v / np.where(np.abs(z) > 1e-9, z, 1e-9)
		devia_ver = (xm > X_CAMERA + 0.1) & (xm <= MAPA_VISIVEL_X[1]) & (u > MARGEM_FALTA_PX) & (u < RESOLUCAO[0] - MARGEM_FALTA_PX) & (v < CONE_LINHAS[1] - 3)
	else:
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
	_prova1_gatilho(x, y, verde, prevista)   # so o QUADRO: no mapa a perna de volta de uma curva de 180 graus parece divisor (camada 1)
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
		usa = vistos & (xm < MAPA_X_MAX_AJUSTE)
		medida = _corredor_dos_cones(xm[usa], ym[usa], _estado['mapa'][usa, 2] > 0.5, prevista, cones)
		if medida is not None and prevista is not None and (abs(medida[0] - prevista[0]) > MAPA_PORTAO_E or abs(medida[1] - prevista[1]) > MAPA_PORTAO_PSI):
			if CONSENSO_MAPA:   # [PROPOSTA] o quadro sozinho (sem previsao) concorda com o mapa: a previsao e que esta velha
				q = _corredor_dos_cones(x, y, verde, None, cones)
				if q is not None and abs(q[0] - medida[0]) <= PORTAO_REINICIO_E and abs(q[1] - medida[1]) <= PORTAO_REINICIO_PSI:
					return medida
			return None   # o mapa discorda demais do que o carro ja sabia: nao e uma medida, e um mapa torto
		return medida
	if FONTE_UNICA_MAPA:
		medida = do_mapa()
		if REINICIA_MAPA:   # o quadro sozinho (sem previsao) so vigia o mapa: insistindo em discordar, o mapa e que esta errado e recomeca deste quadro
			if REINICIO_POR_CASAMENTO:   # o mapa esta errado se os cones de PERTO do quadro nao casam com os do mapa (compara nos CONES, nao no e/psi extrapolado ate x = 0)
				perto = x < REINICIO_X_PERTO
				casou = _estado.get('mapa_casou', np.zeros(len(x), bool))
				discorda = np.count_nonzero(perto) >= CONE_MIN_PONTOS and np.count_nonzero(casou & perto) < 0.5 * np.count_nonzero(perto)
			else:
				q = _corredor_dos_cones(x, y, verde, None, cones)
				discorda = q is not None and (medida is None or abs(q[0] - medida[0]) > PORTAO_REINICIO_E or abs(q[1] - medida[1]) > PORTAO_REINICIO_PSI)
			_estado['n_discorda'] = _estado.get('n_discorda', 0) + 1 if discorda else 0
			if _estado['n_discorda'] >= REINICIA_MAPA:
				_estado['mapa'] = np.zeros((0, 5))
				_estado['mapa'] = _mapa_integra(x, y, verde, pose)
				_estado['n_discorda'] = 0
				_estado['n_reinicios'] = _estado.get('n_reinicios', 0) + 1
				_estado['fonte_mapa'] = 0
				return _corredor_dos_cones(x, y, verde, None, cones) if REINICIO_POR_CASAMENTO else q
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
# CODIGO [QUADRO] um quadro da camera -> medida do corredor (a thread de visao chama processa_quadro)
########################################
def processa_quadro(img, t_quadro):
	# corredor primeiro (a medida nao espera o ArUco); o ArUco entra no proc_ms
	medida = _processa_guia(img, t_quadro)
	if ARUCO:
		_processa_aruco(img, t_quadro)
	return medida

def _processa_aruco(img, t_quadro):
	# thread da visao: detecta, mede e vota (fva_car/aruco.py). Erro aqui nunca derruba a visao; OpenCV sem cv2.aruco avisa uma vez e desliga so o ArUco
	n = _estado['n_quadro_aruco'] = _estado.get('n_quadro_aruco', -1) + 1
	if n % ARUCO_A_CADA or _estado.get('aruco_off'):
		return
	if 'aruco_mod' not in _estado:
		try:
			from fva_car import aruco as AR
			det = AR.detector()
		except (ImportError, AttributeError) as erro:
			_estado['aruco_off'] = True
			print(f"ARUCO DESLIGADO (OpenCV sem o modulo aruco?): {erro!r}", flush=True)
			return
		cam = AR.camera(RESOLUCAO, FOV_HORIZONTAL, LINHA_HORIZONTE, GUINADA_CAMERA)
		_estado['aruco_mod'] = (AR, det, cam)
		_estado['aruco_voto'] = AR.Votacao(N_CONFIRMA_ARUCO, T_JANELA_ARUCO, IDS_ARUCO)
	try:
		AR, det, cam = _estado['aruco_mod']
		voto = _estado['aruco_voto']
		medidas = [(i, AR.mede(c, cam, LADO_ARUCO, X_CAMERA), c.mean(0)) for i, c in AR.detecta(det, img, IDS_ARUCO)]
		novos = voto.atualiza(t_quadro, [(i, med) for i, med, _ in medidas])
		if PROVA == 1:
			_prova1_id0(AR, t_quadro, medidas)
		log = _estado.setdefault('aruco_log', [])
		for i, (d, rumo, lado), (cx, cy) in medidas:
			log.append((t_quadro, i, lado, d, rumo, cx, cy, int(voto.confirmado(i))))
		_estado['aruco'] = voto.resumo()
		for i in novos:
			_, d, rumo, *_ = _estado['aruco'][i]
			print(f"ARUCO: id {i} CONFIRMADO em t = {t_quadro:.2f} s a {d:.2f} m, rumo {np.degrees(rumo):+.0f} graus", flush=True)
		if voto.conflito and not _estado.get('aruco_conflito'):
			print(f"ARUCO: CONFLITO, dois ids de direcao confirmados: {sorted(i for i in voto.t_conf if 1 <= i <= 4)}", flush=True)
		_estado['aruco_conflito'] = voto.conflito
	except Exception as erro:   # nao usa _avisa_erro: a mensagem dele ("CAMINHO NOVO ... freando") seria falsa aqui
		if _estado.get('erro_aruco') != repr(erro):
			_estado['erro_aruco'] = repr(erro)
			print(f"ARUCO, erro (a visao segue): {erro!r}", flush=True)

def _processa_guia(img, t_quadro):
	# mede o corredor perto da prevista (ou do zero, se faz tempo que nao ve) e guarda em _estado['linha']
	if _novo():
		return _quadro_novo(img, t_quadro)
	_estado['t_img'] = t_quadro   # so para o painel BEV: o mapa tem de ser desenhado na pose em que o quadro foi captado, nao na de agora
	recente = _estado.get('visto') and _estado.get('sem_fita', 0.0) < D_SEM_FITA
	if recente and PREVISTA_EXPIRA_T and t_quadro - _estado['linha'][0] > PREVISTA_EXPIRA_T:   # parado o sem_fita nao cresce: a previsao tambem vence pelo tempo
		recente = False
	medida = mede_guia(img, _estado.get('fita') if recente else None, t_quadro)
	if medida is not None and abs(medida[0]) > (E_MAX_PERDIDO if (E_MAX_PERDIDO and not recente) else E_MAX_CONES):   # corredor longe demais (E_MAX_PERDIDO: perdido ha D_SEM_FITA, sem previsao para comparar)
		medida = None
	if medida is not None:
		t_medida = t_quadro - MAPA_ATRASO_CAMERA if MAPA_CONES else t_quadro   # a medida vale para o instante em que o quadro foi captado
		_estado['linha'], _estado['visto'] = (t_medida, *medida), True
		_estado['n_linha'] = _estado.get('n_linha', 0) + 1
		_estado['n_rel'] = _pontos_relativos()
	return medida

########################################
# CODIGO [PROVA1] bifurcacao e parada no ID 0 (chave PROVA = 1; logica em fva_car/prova1.py; SPEC_PROVA1.md)
#   visao: _prova1_gatilho (so cones do QUADRO) decide e trava o ramo no 1o quadro com o divisor; _prova1_filtro tira os cones do outro ramo (quadro e mapa);
#          _prova1_id0 vota o ID 0 do nosso corredor. controle: _prova1_controle (fase da parada, limite de velocidade, parado de vez)
########################################
def _prova1_gatilho(x, y, verde, prevista):
	# o divisor = par invertido DENTRO do corredor previsto (prova1.gatilho); sem previsao (perdido) nao decide
	if PROVA != 1:
		return
	from fva_car import prova1 as P1
	p = _estado.setdefault('prova1', dict(ramo=None, origem='', t=None, fase=P1.DESARMADA))
	if p['ramo'] is not None:
		return
	visto = False
	if prevista is not None and len(x) >= 2:
		c = _estado.get('k_frente_p1' if _novo() else 'k_frente', 0.0) / 2.0   # a curvatura MEDIDA a frente: a da previsao ('atual', CURVA_PRIOR_ZERO) e a do caminho no carro ('novo') sao ~0 na entrada da curva
		visto = P1.gatilho(x, y, verde, DX_INVERSAO, _distancia(_circulo(prevista[0], prevista[1], c), x, y), _estado.get('largura', LARGURA_CORREDOR) / 2.0)
	p['seguidos'] = p.get('seguidos', 0) + 1 if visto else 0
	if p['seguidos'] < N_GATILHO:   # todo falso das pistas sem Y durou 1 quadro (bancada 03/12: 3 no 'novo', 0 no 'atual'); o Y fica dezenas de quadros a vista
		return
	voto = _estado.get('aruco_voto')
	conf = {i for i in (1, 2) if voto is not None and voto.confirmado(i)}
	quadros = {i: voto.total.get(i, 0) for i in (1, 2)} if voto is not None else {}
	ramo, origem = P1.decide(conf, quadros, RAMO_PADRAO)
	p.update(origem=origem, t=_estado.get('t_img'))
	p['ramo'] = ramo   # por ultimo: a thread de controle arma a parada quando ve o ramo
	print(f"PROVA1: ramo {'ESQUERDO' if ramo == 1 else 'DIREITO'} ({origem}; quadros id1 {quadros.get(1, 0)}, id2 {quadros.get(2, 0)})", flush=True)

def _prova1_filtro(x, y, verde):
	p = _estado.get('prova1') if PROVA == 1 else None
	if not p or p['ramo'] is None:
		return x, y, verde
	from fva_car import prova1 as P1
	usa = P1.filtra_ramo(x, y, verde, p['ramo'], DX_INVERSAO)
	return x[usa], y[usa], verde[usa]

def _prova1_filtra_mapa(planejador, pose, caminho):
	# CAMINHO 'novo': o Planejador guarda os cones num mapa; os do outro ramo vistos ANTES da decisao continuariam la. Tira pela mesma regra, no referencial do carro
	p = _estado.get('prova1') if PROVA == 1 else None
	if not p or p['ramo'] is None or not len(planejador.mapa):
		return
	from fva_car import prova1 as P1
	c = caminho.para_carro(pose, planejador.mapa[:, :2])
	planejador.mapa = planejador.mapa[P1.filtra_ramo(c[:, 0], c[:, 1], planejador.mapa[:, caminho.VERDE] > 0.5, p['ramo'], DX_INVERSAO)]

def _prova1_id0(AR, t_quadro, medidas):
	# so depois da decisao: o ID 0 mais perto do centro do NOSSO corredor (o _estado['linha'] deste quadro), a menos de meia largura dele
	p = _estado.get('prova1')
	if not p or p['ramo'] is None:
		return
	voto = _estado.setdefault('pare_voto', AR.Votacao(N_CONFIRMA_ARUCO, T_JANELA_ARUCO, (0,)))
	centro = _circulo(*_estado['linha'][1:])
	meia = _estado.get('largura', LARGURA_CORREDOR) / 2.0
	aceitos = []
	for i, (d, rumo, lado), _ in medidas:
		if i == 0:
			desvio = float(_distancia(centro, np.array([d * np.cos(rumo)]), np.array([d * np.sin(rumo)]))[0])
			if desvio < meia:
				aceitos.append((desvio, d, rumo, lado))
	if aceitos:
		_, d, rumo, lado = min(aceitos)
		voto.atualiza(t_quadro, [(0, (d, rumo, lado))])
		t_med = t_quadro - MAPA_ATRASO_CAMERA if MAPA_CONES else t_quadro   # o instante da captura (como a medida do corredor)
		_estado['pare_medida'] = (t_med, d, voto.confirmado(0))   # uma atribuicao: a thread de controle le inteira

def _prova1_controle(car):
	# thread de controle: odometro, fase da parada e limite de velocidade. True = parado de vez (o control_func nao segue)
	from fva_car import prova1 as P1
	p = _estado.get('prova1')
	h = _estado.setdefault('odo', deque(maxlen=400))   # (t, s): s = distancia andada (car.v integrado)
	s = h[-1][1] + max(car.v, 0.0) * max(car.t - h[-1][0], 0.0) if h else 0.0
	h.append((car.t, s))
	fase = p['fase'] if p else P1.DESARMADA
	med = _estado.get('pare_medida')
	d = None
	if med is not None:
		ts, ss = zip(*h)
		d = med[1] - (s - float(np.interp(med[0], ts, ss)))   # o carro andou desde o quadro
	if abs(car.v) >= V_IMOVEL or fase != P1.PARANDO:
		_estado['t_movendo'] = car.t
	chegou = d is not None and d <= D_PARE_ARUCO + FOLGA_CHEGOU and car.t - _estado.get('t_movendo', car.t) >= T_CHEGOU
	nova = P1.passo_pare(fase, p is not None and p['ramo'] is not None, bool(med and med[2]), d, D_PARE_ARUCO, chegou)
	if p is not None and nova != fase:
		p['fase'] = nova
		print(f"PROVA1: {P1.NOMES[nova]} em t = {car.t:.2f} s" + (f", d ArUco {d:.2f} m" if d is not None else ''), flush=True)
	v_lim = P1.v_limite(d, D_PARE_ARUCO, A_PLAN) if nova == P1.PARANDO and d is not None else np.inf
	_estado['v_lim_pare'] = v_lim
	_estado.setdefault('prova1_log', []).append((car.t, p['ramo'] if p and p['ramo'] else 0, ('', 'confirmado', 'visto', 'padrao').index(p['origem']) if p else 0,
	                                             nova, d if d is not None else np.nan, v_lim if np.isfinite(v_lim) else np.nan))
	if nova == P1.PARADO:
		_zera_lei()
		_estado['vdes'], _estado['t_vdes'] = 0.0, car.t
		car.vref = 0.0
		car.set_u(-1.0)
		return True
	if nova == P1.PARANDO and car.v > v_lim + FOLGA_PARE:
		# acima da curva: solta o acelerador (u integra o PWM: com u ~ 0 ele fica onde esta e o carro nao desacelera; 03/12, 4 de 5 corridas
		# chegaram ao ID 0 a 0,4-0,74 m/s). Solto, o atrito freia ~0,5 m/s^2 > A_PLAN 0,3: volta para baixo da curva e o PD retoma do zero
		_zera_lei()
		_estado['vdes'], _estado['t_vdes'] = min(_estado.get('vdes', 0.0), v_lim), car.t
		car.vref = v_lim
		car.set_u(-1.0)
		return True
	return False

########################################
# CODIGO [DIRECAO] Stanley e previsao do corredor entre quadros
########################################
def stanley(e, psi, v):
	return psi + np.arctan2(K_STANLEY * e, K_SOFT + max(v, 0.0))

def pure_pursuit(e, psi, v, kappa=0.0):
	# esterco [rad] que leva o eixo traseiro ao ponto da fita a Ld a frente (arco y = e + x*tan(psi) + kappa*x^2/2); /G_ESTERCO: o carro faz so G do comandado.
	# Ld adaptativo: longo na reta, curto na curva. A curvatura so entra acima de FF_KAPPA_MIN (zona morta: ruido na reta)
	ld_reta = PP_LD0 + PP_KV * max(v, 0.0)
	ld = float(np.clip(ld_reta / (1.0 + PP_K_CURV * abs(kappa)), PP_LD_MIN, PP_LD_MAX))
	k_eff = float(np.sign(kappa) * max(abs(kappa) - FF_KAPPA_MIN, 0.0))
	y = e + ld * np.tan(np.clip(psi, -1.2, 1.2)) + 0.5 * (PP_CURVA_FATOR * k_eff) * ld * ld
	dist2 = max(ld * ld + y * y, 1e-4)
	return float(np.arctan(2.0 * L_CARRO * y / dist2) / G_ESTERCO)

def _anda_fita(e, psi, c, ds, delta):
	# a fita vista depois de o carro andar ds com esterco delta (> 0 = esquerda)
	tan_psi = np.tan(psi)
	tan_delta = np.tan(delta)
	deslocamento = ds * (tan_psi - tan_delta) + c * ds * ds   # a fita em x = ds vira o novo x = 0; a roda anda de lado
	e_novo = e + deslocamento
	giro_fita = np.arctan(tan_psi + 2.0 * c * ds)           # a fita vira (curva)
	giro_carro = ds * tan_delta / L_CARRO                   # o carro gira
	return e_novo, giro_fita - giro_carro

def _esterco_efetivo(car):
	# esterco [rad, + = esquerda] que move a previsao entre quadros: o comandado, ou (PROPAGA_COM_GIRO) o que o giroscopio diz que o carro faz: w = v*tan(delta)/L
	w = _w_giro(car)
	if PROPAGA_COM_GIRO and car.v > V_GIRO_MIN and np.isfinite(w) and 'pose' in _estado:
		return float(np.clip(np.arctan(L_CARRO * (w - _estado['pose']['bias']) / car.v), -1.5 * BATENTE, 1.5 * BATENTE))
	if PERDA_CURVA:   # sem giroscopio: o carro faz G_ESTERCO do comandado, SEM_GIRO_TAU s depois (o mesmo modelo do SEM_GIRO_G do mapa)
		h = _estado.setdefault('hist_st', deque(maxlen=100))
		if not h or h[-1][0] != car.t:
			h.append((car.t, car.st))
		ts, sts = zip(*h)
		return float(np.arctan(G_ESTERCO * np.tan(SINAL_DIRECAO * np.interp(car.t - SEM_GIRO_TAU, ts, sts))))
	return SINAL_DIRECAO * car.st

def fita_prevista(car):
	# parte da ultima medida e anda com o carro desde aquele quadro: cobre o atraso da camera e os vaos da fita.
	# _estado['sem_fita'] = metros andados sem medida nova
	t_quadro, e, psi, c = _estado['linha']
	n_linha = _estado.get('n_linha', 0)
	if _estado.get('n_usada') != n_linha:   # medida nova (pelo contador: o 1o quadro pode ter o mesmo t)
		_estado['n_usada'] = n_linha
		_estado['t_fita'], _estado['sem_fita'], _estado['fita'] = t_quadro, 0.0, (e, psi, c)
	e, psi, c = _estado['fita']
	dt = max(car.t - _estado['t_fita'], 0.0)
	ds = max(car.v, 0.0) * dt
	delta = _esterco_efetivo(car)
	c_anda = c
	if PERDA_CURVA:   # o corredor curva como o carro curvava enquanto a medida era fresca. So a previsao usa: o c guardado (a priori do ajuste, K_PRIOR_MAX) fica o medido
		if _estado['sem_fita'] < PERDA_S_FRESCA:
			k = _estado.get('k_mem', 0.0)
			_estado['k_mem'] = k + dt / (PERDA_TAU_K + dt) * (np.tan(delta) / L_CARRO - k)
		c_anda = 0.5 * _estado.get('k_mem', 0.0)
	e, psi = _anda_fita(e, psi, c_anda, ds, delta)
	_estado['t_fita'], _estado['fita'], _estado['sem_fita'] = car.t, (e, psi, c), _estado['sem_fita'] + ds
	return e, psi

def direcao(car):
	# esterco [rad] para o car.set_steer
	if _novo():
		return _direcao_nova(car)
	e, psi = fita_prevista(car)
	if CONTROLADOR == 'pp':   # sem ANTECIPA_DIRECAO: o pp ja olha Ld a frente, antecipar duas vezes corta a curva por dentro
		kappa = _curvatura_frente(car)
		return SINAL_DIRECAO * float(np.clip(pure_pursuit(e, psi, car.v, kappa if np.isfinite(kappa) else 0.0), -BATENTE, BATENTE))
	if ANTECIPA_DIRECAO > 0 and car.v > 0:   # o Stanley olha onde o carro vai estar quando a roda obedecer: anda o corredor ANTECIPA_DIRECAO s com o esterco atual, na curvatura vista a frente
		e, psi = _anda_fita(e, psi, _curvatura_frente(car) / 2.0, car.v * ANTECIPA_DIRECAO, _esterco_efetivo(car))
	return SINAL_DIRECAO * (stanley(e, psi, car.v) + ff_curvatura(car))

########################################
# CODIGO [CAMINHO] metodo novo (CAMINHO = 'novo'): fileiras de cones, fva_car/caminho.py. A visao publica um Resultado em
# _estado['caminho']; o controle le uma referencia por ciclo. Freia com caminho velho ou ausente, erro, sem giroscopio ou depois de buraco no odometro
########################################
def _novo():
	return CAMINHO == 'novo'

def _metodo_novo():
	# (modulo, Planejador, Condutor), criados no 1o uso e de novo quando o _estado e limpo. O import fica aqui: com 'atual' um fva_car antigo no carro nao derruba o programa
	if 'novo' not in _estado:
		from fva_car import caminho
		p = dict(caminho.P, TENT=int(PLANEJADOR_NOVO == 'arcos'), A_LAT=A_LAT_CURVA, V_CURVA=V_CURVA, X_CAMERA=X_CAMERA, GUINADA=np.deg2rad(GUINADA_CAMERA))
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
		if PROVA == 1:   # o gatilho no caminho anterior (linha = caminho na pose do quadro passado, com a curvatura dele); depois, so os cones do ramo
			linha, k = _estado.get('linha'), _k_da_frente(x, y, verde)
			if k is not None:   # a do 'atual' (k_frente) e do limite de velocidade: aqui fica separada, o caminho 'novo' nao muda
				_estado['k_frente_p1'] = k
			_prova1_gatilho(x, y, verde, linha[1:] if linha is not None and _estado.get('caminho') is not None else None)
			x, y, verde = _prova1_filtro(x, y, verde)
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
		_prova1_filtra_mapa(planejador, pose, caminho)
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
			w = _w_giro(car) - odometro['bias']
			w = w if np.isfinite(w) else getattr(car, 'w', 0.0)   # sem giroscopio: o modelo do esterco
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
	if v_max > 0.0:
		_estado['t_caminho_ok'] = car.t
	elif T_SEM_CAMINHO and not ADAS_ON and not LEI_PARTIDA and car.t - _estado.get('t_caminho_ok', -1e9) <= T_SEM_CAMINHO:
		car.set_u(0.0)   # queda curta do caminho: o acelerador fica onde esta (sem zerar a referencia nem os filtros)
		return
	partida = PARTIDA_LIVRE and not _estado.get('partiu')
	if partida and abs(getattr(car, 'v', 0.0)) >= V_PARTIDA:
		_estado['partiu'], partida = True, False
	if LEI_PARTIDA:   # v_max = 0 e a pausa (a Leitura pede parada); v_max > 0 so limita o alvo
		alvo = V_REF if partida else _alvo_velocidade(car)
		_lei_partida(car, alvo if v_max <= 0.0 else min(alvo, v_max), v_max <= 0.0)
		return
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
# CODIGO [VIDEO] o quadro com o que a visao fez, para a aba Camera da GUI
# vermelho/verde = cones | magenta = centro do corredor | branco = eixo do carro | ciano = linha do horizonte da visao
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
	if 'fita' in _estado:
		_curva_bev(painel, _circulo(*_estado['fita']), COR_FAIXA)
	f = max(altura // painel.shape[0], 1)
	painel = np.repeat(np.repeat(painel, f, axis=0), f, axis=1)
	return np.vstack([np.full((max(altura - painel.shape[0], 0), painel.shape[1], 3), 40, np.uint8), painel])[-altura:]

def quadro_visao(img, car):
	import cv2   # o camera.py ja depende dele; os testes no PC nao
	vis = img.copy()
	xs =np.arange(0.3, X_MAX_CONES, 0.05)
	_desenha_pontos(vis, xs, np.zeros(len(xs)), COR_EIXO)
	vis[[CONE_LINHAS[0]]] = COR_FAIXA
	_desenha_cones(vis, *_estado.get('desenho_cones', ([], None)), xs)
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
	# t [s], d [m], valid (0 = a ultima tentativa falhou), alvo [m] (sempre nan), adas (0 livre, 1 limitando a referencia, 2 emergencia),
	# status (0 DETECTED, 1 OUT_OF_RANGE, 2 NO_ECHO, 3 INCOMPLETE_ECHO, 4 ECHO_STUCK_HIGH, 5 BELOW_MIN_RANGE, 6 STALE, 7 INIT/outro; nan sem LARGADA_SONAR),
	# largada (0 ESPERA, 1 ARMADO, 2 LARGOU)
	np.savetxt(os.path.join(car.logfile, 'sonar.csv'), np.array(linhas, float).reshape(-1, 7), delimiter=',',
	           header='t,d,valid,alvo,adas,status,largada', comments='', fmt='%.4f')

def _salva_aruco(car):
	# uma linha por deteccao: t_quadro [s], id, lado_px (maior lado, px), d [m] e rumo [rad, + = esquerda] do centro do marcador no eixo dianteiro,
	# cx, cy [px], confirmado (0/1, ja contando este quadro)
	np.savetxt(os.path.join(car.logfile, 'aruco.csv'), np.array(_estado.get('aruco_log', []), float).reshape(-1, 8), delimiter=',',
	           header='t_quadro,id,lado_px,d,rumo,cx,cy,confirmado', comments='', fmt='%.4f')

def _salva_prova1(car):
	# uma linha por ciclo de controle: t [s], ramo (0 antes da decisao, 1 esq, 2 dir), origem (1 confirmado, 2 visto, 3 padrao),
	# fase (0 DESARMADA, 1 ARMADA, 2 PARANDO, 3 PARADO), d_pare [m] (ID 0 do ramo, andado pelo odometro desde o quadro; nan sem medida), v_lim [m/s] (nan sem limite)
	np.savetxt(os.path.join(car.logfile, 'prova1.csv'), np.array(_estado.get('prova1_log', []), float).reshape(-1, 6), delimiter=',',
	           header='t,ramo,origem,fase,d_pare,v_lim', comments='', fmt='%.4f')

def _salva_lateral(car, linhas):
	# t [s], t_quadro [s] (t - t_quadro = idade da medida), e_med e psi_e_med (a medida desse quadro),
	# e e psi_e (o corredor previsto agora, que o Stanley usa) [m, rad], st [rad], sem_fita [m], busca (sempre 0: a busca da fita saiu em 01/12),
	# dir_auto (1 = chave de DIRECAO em AUTO; 0 = RC: o st desta linha veio do radio), rc_direcao (-1 a 1; -1 fixo = radio sem sinal),
	# sigma_e, nis, n_rej (sempre 0: o EKF saiu em 01/12; as colunas ficam para os leitores dos logs antigos),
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

def _registra_ciclo(car, dist, valid, sonar_log, lateral_log):
	sonar_log.append((car.t, dist, int(valid), np.nan, _estado.get('adas_cod', 0), *_estado.get('largada_cod', (np.nan, np.nan))))
	t_quadro, e_med, psi_med, _ = _estado['linha']
	e, psi, _ = _estado['fita']
	lateral_log.append((car.t, t_quadro, e_med, psi_med, e, psi, car.st, _estado['sem_fita'], 0,
	                    int(_direcao_em_auto(car)), getattr(car, 'rc_direcao', 0.0),
	                    0.0, 0.0, 0, _estado.get('fator', 1.0), LINHA_HORIZONTE,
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
	print(f"CAMINHO {CAMINHO}, V_REF {V_REF} m/s, {TEMPO_CORRIDA:.0f} s, PD + FF (KP {KP}, TD {TD}, TAU_VDES {TAU_VDES}, K_FF {K_FF}, TAU_FF {TAU_FF}), "
	      f"Stanley (K {K_STANLEY}, K_SOFT {K_SOFT}, sinal {SINAL_DIRECAO:+.0f}, trim {TRIM_DIRECAO} graus), "
	      f"acelerador max {ACELERADOR_MAX} graus, ADAS {'ligado' if ADAS_ON else 'DESLIGADO'}, "
	      f"grava quadros {'sim' if GRAVA_QUADROS else 'nao'}, mp4 {'sim' if GRAVA_VIDEO else 'nao'}, supervisor {SUPERVISOR}, "
	      f"mapa de cones {'LIGADO (atraso da camera ' + str(MAPA_ATRASO_CAMERA) + ' s)' if MAPA_CONES else 'desligado'}, "
	      f"ArUco {f'LIGADO (lado {LADO_ARUCO} m, N {N_CONFIRMA_ARUCO} em {T_JANELA_ARUCO} s, a cada {ARUCO_A_CADA} quadro)' if ARUCO else 'desligado'}, "
	      f"PROVA {PROVA}{f' (ramo padrao {RAMO_PADRAO}, para a {D_PARE_ARUCO} m do ID 0)' if PROVA == 1 else ''}", flush=True)
	if PROVA == 1 and not ARUCO:
		raise ValueError("PROVA = 1 exige ARUCO = True")
	if _novo():
		print("CAMINHO NOVO (fva_car/caminho.py): sem o mapa acima nem o supervisor; a velocidade e limitada pelo caminho a vista", flush=True)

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
	car.atuador.watchdog_s = WATCHDOG_S   # (so com o servos.py patcheado) None = desligado
	return car

def _status_sonar(car):
	# (status, idade da ultima tentativa [s]) do driver. Sem car.us (simuladores): o status sai do valid e a idade e 0
	us = getattr(car, 'us', None)
	if us is None:
		return ('DETECTED' if _estado.get('sonar', (4.0, False))[1] else 'NO_ECHO'), 0.0
	return us.get_status(), time.monotonic() - getattr(us, 't_tentativa', time.monotonic())

def _t_corrida(car):
	# com LARGADA_SONAR o TEMPO_CORRIDA conta da largada: a espera pelo obstaculo (decidida pela organizacao) nao gasta a corrida
	return car.t - _estado.get('t_largada', car.t) if LARGADA_SONAR else car.t

def _laco_de_controle(car, sonar_log, lateral_log):
	while _t_corrida(car) < TEMPO_CORRIDA:
		if not car.step():
			break
		_atualiza_pose(car)
		_avisa_modo_direcao(car)
		car.set_steer(direcao(car))
		dist, valid = car.get_distance()
		_estado['sonar'] = (dist, valid)
		_estado['sonar_status'] = _status_sonar(car)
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
	if ARUCO:
		_salva_aruco(car)
	if PROVA == 1:
		_salva_prova1(car)
	if lateral_log:
		_salva_lateral(car, lateral_log)
	if _novo():
		try:
			_salva_caminho(car)
		except Exception as erro:   # o resto da gravacao e o car.close() nao podem cair por causa disto
			print(f"caminho.csv / caminho_quadros.npz NAO salvos: {erro!r}", flush=True)

def corrida(car):
	global MAPA_ATRASO_CAMERA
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
