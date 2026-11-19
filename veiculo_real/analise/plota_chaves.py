# -*- coding: utf-8 -*-
"""Figuras das chaves novas do main.py (17/11): mascara/classificador, RMS, horizonte automatico, regra da parede, resumo.
Rodar de veiculo_real/analise:  python plota_chaves.py [1 2 3 4 5]   -> figuras_chaves/*.png
Tudo sobre os quadros rotulados (analise/rotulos); o classificador de cada quadro foi treinado SEM a corrida dele (leave-one-run-out)."""
import json
import os
import pickle
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

import compara_controle as C
import replay_video as RV

OUT = 'figuras_chaves'
os.makedirs(OUT, exist_ok=True)
AZUL, LARANJA, AQUA, CINZA, TINTA = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984', '#0b0b0b'
plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': CINZA, 'text.color': TINTA, 'axes.labelcolor': '#52514e'})
A = 'rotulos/'
M = {m['id']: m for m in json.load(open(A + 'manifesto.json', encoding='utf-8'))}
R = {k: v for k, v in json.load(open(A + 'rotulos.json', encoding='utf-8')).items() if v['feito'] and not v['descartado']}
quais = [a for a in sys.argv[1:]] or ['1', '2', '3', '4', '5']


def imagem(k):
    return C.carrega_bgr(str(C.ROXO / M[k]['run'] / 'quadros' / k.split('/')[1]))


########################################################################
# 1. mascara: regra antiga x filtro relativo x classificador (+ RMS)
########################################################################
def fig_mascara():
    import classif_fita as K
    idx = [0, 1, 2, 6, 7, 8]
    tem = {k: v for k, v in R.items() if (not v['sem_fita']) and len(v['fita']) >= 2}
    sem = {k: v for k, v in R.items() if v['sem_fita']}
    cache_modelo = {}

    def modelo(run):
        if run not in cache_modelo:
            tr = [q for q in K.runs if q != run]
            cache_modelo[run] = K.treina(np.vstack([K.X[q] for q in tr])[:, idx], np.concatenate([K.Y[q] for q in tr]))
        return cache_modelo[run]

    def mascara_clf(run):
        mod = modelo(run)

        def f(img):
            F = K.feats(img)
            cand = K.candidatos(F)
            p = np.zeros(cand.shape)
            vv, uu = np.nonzero(cand)
            if len(vv):
                p[vv, uu] = K.prob(mod, F[vv, uu][:, idx])
            return K.m._sem_pixels_isolados(p >= 0.9)
        return f

    cfgs = [('regra antiga\n(S >= 75)', dict(CLASSIFICADOR_COR=False, FILTRO_RELATIVO=False, RMS_MAX_FITA=0.0), False),
            ('filtro relativo\n(sem RMS)', dict(CLASSIFICADOR_COR=False, FILTRO_RELATIVO=True, RMS_MAX_FITA=0.0), False),
            ('classificador + RMS 1 cm\n(como esta no main.py)', dict(RMS_MAX_FITA=0.010), True)]
    mods = [RV.modulo('fita', ch) for _, ch, _ in cfgs]

    def roda(k):
        img = imagem(k)
        saidas = []
        for mm, (_, _, clf) in zip(mods, cfgs):
            if clf:
                mm.mascara_amarela = mascara_clf(M[k]['run'])
            me = mm.mede_fita(img, None)
            d = mm._estado.get('desenho')
            pix = (d[0], d[1]) if d is not None else (np.zeros(0), np.zeros(0))
            curva = RV.curva_em_pixels(mm, *me) if me else None
            err = RV.erro_fita_px(mm, me, R[k]['fita']) if (me and k in tem) else np.nan
            saidas.append((pix, curva, me is not None, err))
            mm._estado.clear()
            mm._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
        return img, saidas

    pontuacao = {}
    for k in list(tem) + list(sem):
        _, s = roda(k)
        pontuacao[k] = [x[3] if k in tem else (1.0 if x[2] else 0.0) for x in s]
    # escolha dos quadros
    def melhor(cond):
        cs = [k for k in tem if cond(pontuacao[k])]
        return sorted(cs, key=lambda k: -(np.nan_to_num(pontuacao[k][0], nan=500) - np.nan_to_num(pontuacao[k][2], nan=500)))[:1]
    escolha = []
    escolha += melhor(lambda e: np.isnan(e[0]) and e[2] < 15)                  # a regra antiga nao achou, o classificador acha
    escolha += [k for k in melhor(lambda e: e[0] > 40 and e[2] < 15) if k not in escolha]   # a regra antiga achou outra coisa
    escolha += [k for k in melhor(lambda e: e[1] > 40 and e[2] < 15) if k not in escolha]   # o relativo sozinho errou
    sem_com_medida = [k for k in sem if pontuacao[k][1] == 1.0]
    escolha += [k for k in sem_com_medida if any(a['classe'] == 'porta' for a in R[k]['amostras'])][:1] or sem_com_medida[:1]   # porta/etc., sem fita
    ja = {M[k]['run'] for k in escolha}
    escolha += [k for k in tem if all(abs(x) < 8 for x in pontuacao[k] if not np.isnan(x)) and M[k]['run'] not in ja][:1]       # caso facil
    escolha = escolha[:5]
    fig, ax = plt.subplots(len(escolha), 4, figsize=(17, 3.6 * len(escolha)))
    ax = np.atleast_2d(ax)
    for i, k in enumerate(escolha):
        img, saidas = roda(k)
        rgb = img[..., ::-1]
        a = ax[i, 0]
        a.imshow(rgb)
        if k in tem:
            P = np.array(sorted(R[k]['fita'], key=lambda q: q[1]))
            a.plot(P[:, 0], P[:, 1], color='white', lw=2.5, ls='--')
            a.plot(P[:, 0], P[:, 1], color=TINTA, lw=0.8, ls='--')
        a.set_ylabel(f"{M[k]['run'][9:]}\n" + ('fita rotulada (tracejado)' if k in tem else 'SEM fita neste quadro'), fontsize=9)
        a.set_title('quadro + rotulo' if i == 0 else '', fontsize=10)
        for j, ((titulo, _, _), (pix, curva, achou, err)) in enumerate(zip(cfgs, saidas), start=1):
            a = ax[i, j]
            a.imshow(rgb * 0.45 + 120 * 0.55 if False else (rgb * 0.55).astype(np.uint8))
            a.scatter(pix[0], pix[1], s=2, color=AQUA, alpha=0.8, linewidths=0)
            if curva is not None:
                a.plot(curva[0], curva[1], color=LARANJA, lw=2.4)
            if k in tem:
                msg = 'sem medida' if not achou else (f'erro {err:.0f} px' if err < 999 else 'erro > 999 px (ajuste degenerado)')
                cor = '#b3261e' if (not achou or err > 15) else '#0f7a4d'
            else:
                msg = 'MEDIU (e nao ha fita)' if achou else 'sem medida (correto)'
                cor = '#b3261e' if achou else '#0f7a4d'
            a.text(8, 24, msg, color='white', fontsize=10, bbox=dict(facecolor=cor, edgecolor='none', pad=3))
            if i == 0:
                a.set_title(titulo, fontsize=10)
        for a in ax[i]:
            a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 640); a.set_ylim(480, 60)
    fig.suptitle('Mascara da fita nas chaves do main.py: verde-agua = pixels aceitos como fita; laranja = fita medida (arco ajustado)', y=0.995, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/1_mascara.png', dpi=110)
    print('1_mascara.png:', [(M[k]['run'][9:], np.round(pontuacao[k], 1).tolist()) for k in escolha])


########################################################################
# 2. RMS
########################################################################
def fig_rms():
    linhas = pickle.load(open(A + 'geom_ajuste.pkl', 'rb'))
    ordem = [('certo', 'fita certa\n(erro < 15 px)', AZUL), ('meio', 'meio\n(15-40 px)', CINZA), ('errado', 'errado\n(> 40 px)', LARANJA), ('sem_fita', 'sem fita,\nmas mediu', LARANJA)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    rng = np.random.default_rng(1)
    for i, (c, nome, cor) in enumerate(ordem):
        y = np.array([l[4] for l in linhas if l[0] == c])
        a.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=26, color=cor, alpha=0.8, linewidths=0.4, edgecolors='#fcfcfb')
        a.text(i, 0.1, f'n = {len(y)}', ha='center', fontsize=9, color='#52514e')
    a.axhline(1.0, color=TINTA, lw=1.2, ls='--')
    a.text(3.45, 1.03, 'RMS_MAX_FITA = 1,0 cm', ha='right', fontsize=9)
    a.set_xticks(range(4)); a.set_xticklabels([o[1] for o in ordem])
    a.set_ylabel('desvio dos pixels em torno da curva ajustada [cm RMS]')
    a.set_ylim(0, 1.9)
    a.set_title('A fita fina deixa os pixels colados na curva', loc='left', fontsize=11)
    lim = np.array([0.0, 1.2, 1.1, 1.0, 0.9, 0.8])
    achou = np.array([99, 94, 91, 90, 90, 88]); maior40 = np.array([6, 3, 1, 1, 1, 1]); fp = np.array([100, 0, 0, 0, 0, 0])
    x = np.arange(len(lim))
    b.plot(x, achou, color=AZUL, lw=2, marker='o', ms=6, label='quadros com fita em que mediu [%]')
    b.plot(x, [88, 88, 88, 88, 88, 87], color=AQUA, lw=2, marker='o', ms=6, label='erro < 15 px [%]')
    b.plot(x, maior40, color=LARANJA, lw=2, marker='o', ms=6, label='erro > 40 px [%]')
    b.plot(x, fp, color=CINZA, lw=2, marker='s', ms=6, ls=':', label='quadros SEM fita com medida falsa [%]\n(0 -> 0/3, desligado -> 3/3)')
    b.set_xticks(x); b.set_xticklabels(['off', '1,2', '1,1', '1,0', '0,9', '0,8'])
    b.axvline(3, color=TINTA, lw=1, ls='--')
    b.set_xlabel('limite RMS_MAX_FITA [cm]'); b.set_ylim(-3, 108)
    b.legend(frameon=False, fontsize=8.5, loc='center right')
    b.set_title('O limite de 1 cm corta os ruins e mantem os bons', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/2_rms.png', dpi=120)


########################################################################
# 3. horizonte
########################################################################
def fig_horizonte():
    cones = json.load(open(A + 'horizonte_por_corrida.json'))
    fita = json.load(open(A + 'horizonte_fita_por_corrida.json'))
    runs = sorted(set(cones) | {r for r in fita if 80 < fita[r] < 330})
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1, 1.15]))
    a = ax[0]
    x = np.arange(len(runs))
    a.axhline(100, color=TINTA, ls='--', lw=1.2)
    a.text(len(runs) - 0.5, 104, 'LINHA_HORIZONTE fixa = 100', ha='right', fontsize=9)
    a.scatter(x[[r in cones for r in runs]], [cones[r] for r in runs if r in cones], s=46, color=AZUL, label='ponto de fuga dos cones', zorder=3)
    a.scatter(x[[r in fita and 80 < fita[r] < 330 for r in runs]], [fita[r] for r in runs if r in fita and 80 < fita[r] < 330], s=46, marker='D', color=LARANJA, label='largura da fita x linha', zorder=3)
    a.set_xticks(x); a.set_xticklabels(runs, rotation=75, fontsize=7.5)
    a.set_ylabel('linha do horizonte na imagem [px]'); a.legend(frameon=False, fontsize=9, loc='upper left')
    a.set_title('Horizonte por corrida: 100 fixo erra de 30 a 160 linhas', loc='left', fontsize=11)
    b = ax[1]
    largura = {'194700': (1.07, 1.06), '205440': (1.58, 1.12), '205609': (1.01, 1.12), '205713': (1.27, 1.17), '205832': (1.30, 1.43), '222228': (0.70, 0.92), '222803': (0.61, 1.20),
               '222857': (0.58, 1.34), '223019': (0.68, 0.84), '223551': (0.77, 1.04), '223840': (0.75, 1.14), '224503': (0.76, 1.13), '224610': (0.78, 1.17), '224828': (0.74, 1.07),
               '225200': (0.76, 1.08), '225403': (0.75, 1.14)}
    for r, (u, v) in largura.items():
        b.plot([0, 1], [u, v], color=CINZA, lw=1, alpha=0.7)
    b.scatter(np.zeros(len(largura)), [v[0] for v in largura.values()], s=34, color=LARANJA, zorder=3)
    b.scatter(np.ones(len(largura)), [v[1] for v in largura.values()], s=34, color=AZUL, zorder=3)
    b.axhline(1.19, color=TINTA, ls='--', lw=1.2); b.text(0.5, 1.21, 'largura real ~ 1,19 m', ha='center', fontsize=9)
    b.set_xticks([0, 1]); b.set_xticklabels(['horizonte fixo (100)', 'horizonte estimado'])
    b.set_xlim(-0.35, 1.35); b.set_ylabel('largura do corredor medida [m]')
    b.set_title('Largura do corredor entre corridas: 31% -> 12% de variacao', loc='left', fontsize=11)
    c = ax[2]
    escolhidas = [('214805', 266, 'horizonte ~ 262'), ('225403', 130, 'horizonte ~ 130'), ('205713', 94, 'horizonte ~ 100')]
    cores = [LARANJA, AZUL, AQUA]
    for (suf, ref, nome), cor in zip(escolhidas, cores):
        run = next(m['run'] for m in M.values() if m['run'].endswith(suf))
        traj = trajetoria(run)
        c.plot(np.arange(len(traj)) * 0.1, traj, color=cor, lw=2.2, label=f'{suf} ({nome})')
        c.axhline(ref, color=cor, lw=0.8, ls=':')
    c.axhline(100, color=TINTA, ls='--', lw=1)
    c.set_xlabel('tempo de corrida [s] (quadros a 10 Hz)'); c.set_ylabel('LINHA_HORIZONTE em uso [px]')
    c.legend(frameon=False, fontsize=9, loc='center right')
    c.set_title('Aprendendo online: troca em ~1 s e fica a 5-10 linhas', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/3_horizonte.png', dpi=115)


def trajetoria(run):
    import av
    pasta, car, lat, ts = RV.le_corrida(run)
    m = RV.modulo('cones', dict(HORIZONTE_AUTO=True))
    traj = []
    for i, f in enumerate(av.open(str(pasta / 'camera.mp4')).decode(video=0)):
        m.processa_quadro(f.to_ndarray(format='bgr24'), float(ts['t'][i]) if i < len(ts['t']) else i * 0.1)
        traj.append(m.LINHA_HORIZONTE)
    return np.array(traj)


########################################################################
# 4. parede
########################################################################
def fig_parede():
    hc = json.load(open(A + 'horizonte_por_corrida.json'))
    hf = json.load(open(A + 'horizonte_fita_por_corrida.json'))

    def LH(run):
        r = run[9:]
        return hc[r] if r in hc else (hf[r] if r in hf and 80 < hf[r] < 330 else 100.0)
    m = RV.modulo('fita', {})
    V0, margem = 20, 15
    def removidos(k):
        im = imagem(k); lh_ = LH(M[k]['run'])
        mk_ = m.mascara_amarela(im[V0:470])
        lab_, n_ = ndimage.label(ndimage.binary_closing(mk_, np.ones((5, 5))), structure=np.ones((3, 3)))
        tot = 0
        for i in range(1, n_ + 1):
            vv_, uu_ = np.nonzero(lab_ == i)
            if vv_.min() + V0 < lh_ - margem and len(vv_) >= 30:
                tot += int(((lab_ == i) & mk_).sum())
        return tot
    tem = [k for k, v in R.items() if not v['sem_fita'] and len(v['fita']) >= 2]
    k = max(tem[::2], key=removidos)
    run = M[k]['run']; lh = LH(run)
    img = imagem(k)
    mk = m.mascara_amarela(img[V0:470])
    lab, n = ndimage.label(ndimage.binary_closing(mk, np.ones((5, 5))), structure=np.ones((3, 3)))
    parede = np.zeros(mk.shape, bool)
    for i in range(1, n + 1):
        vv, uu = np.nonzero(lab == i)
        if vv.min() + V0 < lh - margem and len(vv) >= 30:
            parede |= (lab == i) & mk
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a.imshow((img[..., ::-1] * 0.6).astype(np.uint8))
    vv, uu = np.nonzero(mk & ~parede); a.scatter(uu, vv + V0, s=2, color=AQUA, linewidths=0, label='fica como candidata a fita')
    vv, uu = np.nonzero(parede); a.scatter(uu, vv + V0, s=2, color=LARANJA, linewidths=0, label='sobe acima do horizonte - 15: parede, removida')
    a.axhline(lh, color='white', lw=1.6); a.axhline(lh - margem, color='white', lw=1, ls='--')
    a.text(8, lh - margem - 6, f'horizonte {lh:.0f} (tracejado = margem de 15)', color='white', fontsize=9)
    if len(R[k]['fita']) >= 2:
        P = np.array(sorted(R[k]['fita'], key=lambda q: q[1])); a.plot(P[:, 0], P[:, 1], color='white', lw=2, ls=':')
    a.set_xlim(0, 640); a.set_ylim(480, 0); a.set_xticks([]); a.set_yticks([])
    a.legend(loc='lower left', fontsize=8.5, frameon=True, facecolor='#fcfcfb', markerscale=5)
    a.set_title(f'Corrida {run[9:]}: o quadro com mais pixels que a regra removeria (fita rotulada pontilhada)', loc='left', fontsize=10)
    classes = [('rotulo "porta" (1a\nopcao do rotulador)', 83), ('tenis/pessoa', 46), ('outras manchas\nsem rotulo', 57), ('fita', 0)]
    b.barh(range(len(classes)), [c[1] for c in classes], color=[LARANJA, LARANJA, CINZA, AZUL], height=0.55)
    for i, c in enumerate(classes):
        b.text(c[1] + 1.5, i, f'{c[1]}%', va='center', fontsize=10)
    b.set_yticks(range(len(classes))); b.set_yticklabels([c[0] for c in classes]); b.invert_yaxis()
    b.set_xlim(0, 100); b.set_xlabel('% das manchas que sobem acima do horizonte (- margem de 10)')
    b.set_title('Separa manchas altas da fita, mas nao muda a medida: desligada', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/4_parede.png', dpi=115)


########################################################################
# 5. resumo
########################################################################
def fig_resumo():
    nomes = ['S>=75 (antiga)', 'relativo', 'relativo +RMS', 'classif.', 'classif. +RMS (main.py)']
    nomes = [n.replace(' ', chr(10), 1) if len(n) > 9 else n for n in nomes]
    achou = [69, 99, 90, 99, 99]; ate15 = [51, 88, 88, 99, 99]; maior40 = [12, 6, 1, 0, 0]; falsos = [2, 3, 0, 2, 0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    x = np.arange(len(nomes)); w = 0.34
    a = ax[0]
    a.bar(x - w / 2, achou, w, color=CINZA, label='achou a fita'); a.bar(x + w / 2, ate15, w, color=AZUL, label='erro < 15 px')
    for xi, v, u in zip(x, ate15, achou):
        a.text(xi + w / 2, v + 1.5, f'{v}', ha='center', fontsize=9); a.text(xi - w / 2, u + 1.5, f'{u}', ha='center', fontsize=9, color='#52514e')
    a.set_xticks(x); a.set_xticklabels(nomes, fontsize=9); a.set_ylim(0, 122); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel('% dos 68 quadros com fita')
    a.legend(frameon=False, fontsize=9, loc='upper left', ncol=2)
    a.set_title('achados e acertos', loc='left', fontsize=10)
    b = ax[1]
    b.bar(x, maior40, 0.55, color=LARANJA)
    for xi, v in zip(x, maior40):
        b.text(xi, v + 0.3, f'{v}%', ha='center', fontsize=9)
    b.set_xticks(x); b.set_xticklabels(nomes, fontsize=9); b.set_ylim(0, 14); b.set_ylabel('% dos achados'); b.set_title('erro > 40 px (seguiria outra coisa)', loc='left', fontsize=10)
    c = ax[2]
    c.bar(x, falsos, 0.55, color=LARANJA)
    for xi, v in zip(x, falsos):
        c.text(xi, v + 0.06, f'{v}/3', ha='center', fontsize=9)
    c.set_ylim(0, 3.6); c.set_yticks([0, 1, 2, 3]); c.set_xticks(x); c.set_xticklabels(nomes, fontsize=9); c.set_ylabel('quadros sem fita (de 3)'); c.set_title('mediu onde nao ha fita', loc='left', fontsize=10)
    fig.text(0.01, 0.97, 'Detector da fita sozinho nos quadros rotulados (so 3 sem fita; classificador validado deixando cada corrida de fora)', fontsize=11, va='top')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f'{OUT}/5_resumo.png', dpi=115)


if __name__ == '__main__':
    for q, f in (('1', fig_mascara), ('2', fig_rms), ('3', fig_horizonte), ('4', fig_parede), ('5', fig_resumo)):
        if q in quais:
            f()
            print('feito', q, flush=True)
