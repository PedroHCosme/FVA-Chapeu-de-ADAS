import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
import sys, time
import numpy as np
import classif_fita as K   # monta os dados (imgs, X, Y, runs, m, R, M, treina, prob)
from classif_fita import *
import replay_video as RV

SUBCONJ = {'9 atributos': list(range(9)), '6 sem Lab': [0, 1, 2, 6, 7, 8]}
THR = (0.5, 0.8, 0.9)

def mascara_clf(modelo, idx, thr):
    def f(img):
        F = feats(img); cand = candidatos(F)
        p = np.zeros(cand.shape)
        vv, uu = np.nonzero(cand)
        if len(vv):
            p[vv, uu] = prob(modelo, F[vv, uu][:, idx])
        return m._sem_pixels_isolados(p >= thr)
    return f

mods = {}
for nome, idx in SUBCONJ.items():
    for r in runs:
        tr = [q for q in runs if q != r]
        mods[(nome, r)] = treina(np.vstack([X[q] for q in tr])[:, idx], np.concatenate([Y[q] for q in tr]))
print('modelos treinados', flush=True)

def avalia(nome, idx, thr, rms):
    mm = RV.modulo('fita', dict(RMS_MAX_FITA=rms))
    e, fp, nsem = [], 0, 0
    for k, v in R.items():
        run = M[k]['run']
        mm.mascara_amarela = mascara_clf(mods[(nome, run)], idx, thr) if nome else (lambda img, mm=mm: mm.__class__ and K.m.mascara_amarela(img))
        me = mm.mede_fita(imgs[k], None); mm._estado.clear(); mm._estado['linha'] = (0, 0, 0, 0)
        if v['sem_fita']:
            nsem += 1; fp += me is not None
        elif len(v['fita']) >= 2:
            e.append(RV.erro_fita_px(mm, me, v['fita']) if me else np.nan)
    e = np.array(e)
    return f'achou {100*np.mean(~np.isnan(e)):3.0f}% | <15px {100*np.mean(e<15):3.0f}% | >40px {100*np.mean(e>40):3.0f}% | sem fita c/ medida {fp}/{nsem}'

for rms in (0.0, 0.010):
    print(f'--- RMS_MAX_FITA = {rms}')
    print(f'{"filtro relativo atual":28s}: ' + avalia(None, None, None, rms), flush=True)
    for nome, idx in SUBCONJ.items():
        for thr in THR:
            print(f'{nome + " p>=" + str(thr):28s}: ' + avalia(nome, idx, thr, rms), flush=True)
