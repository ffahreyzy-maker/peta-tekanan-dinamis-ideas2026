"""Simulasi federasi tiga regional sintetis (regresi residual linear, satu proses).

Bukan federasi RF/XGBoost, tanpa agregasi aman maupun privasi diferensial.
Dipakai untuk menunjukkan jalur replikasi, bukan klaim peningkatan akurasi.
"""
import numpy as np
import pandas as pd

from . import konstanta_tetap as K
from .fisika import bangun_sumur, prior_fisika

OFFSET_KOMPAKSI_SG = [-0.055, 0.015, 0.075]  # perbedaan regional sintetis pada 2.500 m


def _basis(d):
    z = d.depth_m.to_numpy() / 2500
    x, y = d.x_m.to_numpy() / 5000, d.y_m.to_numpy() / 5000
    t = d.time_day.to_numpy() / 2190
    pasir = d.is_sand.to_numpy()
    delta = d.delta_prod_prior_sg.to_numpy() + d.delta_inj_prior_sg.to_numpy()
    return np.column_stack([np.ones(len(d)), z, z * z, x, y, t, pasir, delta, z * delta, pasir * z,
                            np.sin(np.pi * x) * pasir])


def jalankan(cfg, putaran=3000, langkah_lokal=5, laju=0.08, lam=1e-4):
    rng = np.random.default_rng(K.SEED_FEDERASI)
    klien = []
    for r in range(3):
        profil = []
        for i, t in enumerate(np.linspace(180, 2190, 18), 1):
            x, y = rng.uniform(300, 4700, 2)
            n = len(K.KEDALAMAN_M)
            d = bangun_sumur(cfg, np.full(n, x), np.full(n, y), K.KEDALAMAN_M, np.full(n, t), rng)
            d['pp_true_sg'] += OFFSET_KOMPAKSI_SG[r] * (d.depth_m / 2500) ** 2
            d['regional_order'] = i
            profil.append(d)
        data = pd.concat(profil, ignore_index=True)
        latih, uji = data[data.regional_order <= 12], data[data.regional_order > 12]
        klien.append(dict(region=f'R{r + 1}', x=_basis(latih),
                          y=latih.pp_true_sg.to_numpy() - prior_fisika(cfg, latih)[:, 0],
                          xt=_basis(uji), yt=uji.pp_true_sg.to_numpy(), prior=prior_fisika(cfg, uji)[:, 0]))
    X = np.vstack([c['x'] for c in klien])
    Y = np.concatenate([c['y'] for c in klien])
    w = np.array([len(c['y']) for c in klien], float)
    w /= w.sum()
    terpusat = np.linalg.solve(X.T @ X / len(Y) + lam * np.eye(X.shape[1]), X.T @ Y / len(Y))
    Z = np.hstack([X, np.repeat(np.eye(3), [len(c['y']) for c in klien], axis=0)])
    penalti = np.r_[np.full(X.shape[1], lam), lam * w]
    terpusat_personal = np.linalg.solve(Z.T @ Z / len(Y) + np.diag(penalti), Z.T @ Y / len(Y))
    bersama, personal, intersep = np.zeros(X.shape[1]), np.zeros(X.shape[1]), np.zeros(3)
    for _ in range(putaran):
        lokal_b, lokal_p = [], []
        for ri, c in enumerate(klien):
            a, b, i0 = bersama.copy(), personal.copy(), intersep[ri]
            for _ in range(langkah_lokal):
                a -= laju * (2 * c['x'].T @ (c['x'] @ a - c['y']) / len(c['y']) + 2 * lam * a)
                e = c['x'] @ b + i0 - c['y']
                gw = 2 * c['x'].T @ e / len(e) + 2 * lam * b
                gb = 2 * e.mean() + 2 * lam * i0
                b -= laju * gw
                i0 -= laju * gb
            lokal_b.append(a)
            lokal_p.append(b)
            intersep[ri] = i0
        bersama = np.average(lokal_b, axis=0, weights=w)
        personal = np.average(lokal_p, axis=0, weights=w)
    baris = []
    for ri, c in enumerate(klien):
        lokal = np.linalg.solve(c['x'].T @ c['x'] / len(c['y']) + lam * np.eye(X.shape[1]), c['x'].T @ c['y'] / len(c['y']))
        for model, koef, b in [('Lokal', lokal, 0), ('Terpusat', terpusat, 0), ('FedAvg', bersama, 0),
                               ('Personalized_FedAvg', personal, intersep[ri]),
                               ('Terpusat_personalized', terpusat_personal[:X.shape[1]], terpusat_personal[X.shape[1] + ri])]:
            pp = c['prior'] + c['xt'] @ koef + b
            baris.append(dict(region=c['region'], model=model, mae_sg=float(np.mean(np.abs(pp - c['yt']))),
                              train_wells=12, test_wells=6, local_intercept_sg=float(b)))
    return pd.DataFrame(baris)
