import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
import sys
import numpy as np
from classif_fita import *
idx = [0, 1, 2, 6, 7, 8]
mu, sd, w = treina(np.vstack([X[r] for r in runs])[:, idx], np.concatenate([Y[r] for r in runs]))
np.set_printoptions(precision=5, suppress=True, linewidth=200)
print('CLF_MU =', repr([round(float(x), 4) for x in mu]))
print('CLF_SD =', repr([round(float(x), 4) for x in sd]))
print('CLF_W  =', repr([round(float(x), 4) for x in w]))
json_ = dict(mu=[float(x) for x in mu], sd=[float(x) for x in sd], w=[float(x) for x in w])
import json; json.dump(json_, open('rotulos/clf_fita_modelo.json', 'w'))
