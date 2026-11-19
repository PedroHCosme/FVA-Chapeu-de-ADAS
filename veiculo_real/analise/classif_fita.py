import os, sys, json, collections, time
os.chdir('C:/Users/Usuario/pedrocosme/dev/ufmg/FVA/fundamentos_veiculos_autonomos/veiculo_real/analise')
sys.path.insert(0, '.')
import numpy as np
import compara_controle as C
import replay_video as RV

A = 'rotulos/'
M = {m['id']: m for m in json.load(open(A + 'manifesto.json', encoding='utf-8'))}
R = {k: v for k, v in json.load(open(A + 'rotulos.json', encoding='utf-8')).items() if v['feito'] and not v['descartado']}
m = RV.modulo('fita', {})
INI, FIM = int(480 * m.FAIXA_VISAO[0]), int(480 * m.FAIXA_VISAO[1])
NOMES = ['rel', 'amar', 'R-G', 'L', 'a', 'b', 'S', 'V', 'H']

def feats(img):
    arr = img.astype(np.float32); bl, gr, rd = arr[..., 0], arr[..., 1], arr[..., 2]
    amar = np.minimum(rd, gr) - bl
    rel = amar - np.median(amar, axis=1, keepdims=True)
    L, a, b = m._lab(img)
    H, S, V, _ = m._hsv(img)
    return np.stack([rel, amar, rd - gr, L, a, b, S, V, H], -1)

def candidatos(F):
    return (F[..., 0] >= 10) & (F[..., 7] >= m.V_MIN)

imgs, dados = {}, collections.defaultdict(lambda: ([], []))
for k, v in R.items():
    run = M[k]['run']
    img = C.carrega_bgr(str(C.ROXO / run / 'quadros' / k.split('/')[1])); imgs[k] = img
    fx = img[INI:FIM]
    F = feats(fx); cand = candidatos(F)
    vv, uu = np.nonzero(cand); vr = vv + INI
    lab = np.zeros(len(uu), int) - 1   # -1 = ignorar
    tem = (not v['sem_fita']) and len(v['fita']) >= 2
    if tem:
        P = np.array(sorted(v['fita'], key=lambda q: q[1]), float); coef = np.polyfit(P[:, 1], P[:, 0], min(2, len(P) - 1))
        d = np.abs(uu - np.polyval(coef, vr)); no_trecho = (vr >= P[0, 1] - 10) & (vr <= P[-1, 1] + 10)
        lab[(d < 6 + 0.02 * (vr - 150)) & no_trecho] = 1
        lab[d > 14 + 0.05 * (vr - 150)] = 0
    else:
        lab[:] = 0
    # cliques de amostra (porta, tenis, outro) sao negativos
    for a_ in v['amostras']:
        lab[(np.abs(uu - a_['u']) < 5) & (np.abs(vr - a_['v']) < 5)] = 0
    ok = lab >= 0
    x = F[vv[ok], uu[ok]]; y = lab[ok]
    # equilibra: no maximo 2500 negativos por quadro
    neg = np.nonzero(y == 0)[0]
    if len(neg) > 2500:
        neg = np.random.default_rng(0).choice(neg, 2500, replace=False)
    sel = np.concatenate([np.nonzero(y == 1)[0], neg])
    dados[run][0].append(x[sel]); dados[run][1].append(y[sel])
runs = sorted(dados)
X = {r: np.vstack(dados[r][0]) for r in runs}; Y = {r: np.concatenate(dados[r][1]) for r in runs}
print('pixels candidatos de treino:', sum(len(Y[r]) for r in runs), '| positivos', sum(int(Y[r].sum()) for r in runs))

def expande(X):
    return np.hstack([X, X[:, [6, 8, 0]] ** 2, X[:, [4]] * X[:, [5]]])   # + S^2, H^2, rel^2, a*b

def treina(X, y, l2=1.0, it=25):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))]); w = np.zeros(Z.shape[1])
    peso = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1)) * len(y)   # classes equilibradas
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (peso * (p - y)) + l2 * np.r_[w[:-1], 0]
        Hs = (Z * (peso * p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hs, g)
    return mu, sd, w

def prob(modelo, X):
    mu, sd, w = modelo
    return 1 / (1 + np.exp(-np.clip(np.hstack([(X - mu) / sd, np.ones((len(X), 1))]) @ w, -30, 30)))

import pickle
if __name__ == '__main__':
    # (1) nivel de pixel, leave-one-run-out
    res = {'quad': [], 'lin': []}
    for nome, f in (('lin', lambda X: X), ('quad', expande)):
        pr, yy = [], []
        for r in runs:
            tr = [q for q in runs if q != r]
            modelo = treina(f(np.vstack([X[q] for q in tr])), np.concatenate([Y[q] for q in tr]))
            pr.append(prob(modelo, f(X[r]))); yy.append(Y[r])
        pr, yy = np.concatenate(pr), np.concatenate(yy)
        # AUC por ranks
        o = np.argsort(pr); rk = np.empty(len(pr)); rk[o] = np.arange(len(pr))
        auc = (rk[yy == 1].sum() - (yy == 1).sum() * ((yy == 1).sum() - 1) / 2) / ((yy == 1).sum() * (yy == 0).sum())
        print(f'{nome}: AUC (leave-one-run-out) = {auc:.3f}')
        res[nome] = (pr, yy)
    # regra atual no mesmo conjunto: rel>=22, H em 15..45, V>=60
    Xa = np.vstack([X[r] for r in runs]); ya = np.concatenate([Y[r] for r in runs])
    regra = (Xa[:, 0] >= m.AMARELO_REL_MIN) & (Xa[:, 8] >= m.H_MIN) & (Xa[:, 8] <= m.H_MAX_REL)
    print(f'regra atual: recall {100*regra[ya==1].mean():.0f}%, falso-positivo (pixels negativos que passam) {100*regra[ya==0].mean():.0f}%')
    pr, yy = res['quad']
    for thr in (0.5, 0.7, 0.8, 0.9, 0.95):
        s = pr >= thr
        print(f'classificador quad p>={thr}: recall {100*s[yy==1].mean():.0f}%, falso-positivo {100*s[yy==0].mean():.0f}%')
    # coeficientes do modelo linear treinado em tudo
    modelo = treina(Xa, ya); print('pesos (padronizados):', {n: round(float(w), 2) for n, w in zip(NOMES, modelo[2][:-1])})
    pickle.dump(dict(runs=runs), open('rotulos/classif_info.pkl', 'wb'))
