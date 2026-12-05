#!/usr/bin/env python3
"""
Alelyani (2026) 的 VM 類型分類器（改編）：
  1. k-means（k=3）以「整段」特徵替工作貼標籤（論文：依最大使用率與總執行時間）
     類型對應：平均 CPU 最高的群 = 類型 2（CPU 密集）；其餘中記憶體最小的群 = 類型 3；剩下 = 類型 1
  2. autoencoder 抽 5 個潛在特徵（論文 16-12-5-12-16；我們的輸入是 12 維 → 12-12-5-12-12），ReLU、Adam、500 epoch、batch 64
  3. RBF-SVM 以潛在特徵分類，C、gamma 用交叉驗證選
輸入只用到達後前 k 格（論文：前 5 分鐘 = Azure 的 1 格）。
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


class Labeler:
    def __init__(self, seed=0):
        self.sc, self.km, self.seed = StandardScaler(), KMeans(3, n_init=20, random_state=seed), seed

    def fit(self, F):
        self.km.fit(self.sc.fit_transform(F))
        c = self.sc.inverse_transform(self.km.cluster_centers_)           # 欄位：max, mean, p95, mem, log_len
        t2 = int(np.argmax(c[:, 1]))
        rest = [i for i in range(3) if i != t2]
        t3 = min(rest, key=lambda i: c[i, 3])
        t1 = [i for i in rest if i != t3][0]
        self.map = {t1: 1, t2: 2, t3: 3}
        self.centers = {self.map[i]: c[i] for i in range(3)}
        return self

    def predict(self, F):
        return np.array([self.map[i] for i in self.km.predict(self.sc.transform(F))])


class AESVM:
    def __init__(self, latent=5, seed=0, use_ae=True):
        self.latent, self.seed, self.use_ae = latent, seed, use_ae
        self.scaler = MinMaxScaler()

    def _encode(self, X):
        h = X
        for W, b in zip(self.ae.coefs_[:2], self.ae.intercepts_[:2]):
            h = np.maximum(h @ W + b, 0)
        return h

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        if self.use_ae:
            d = X.shape[1]
            self.ae = MLPRegressor(hidden_layer_sizes=(12, self.latent, 12), activation="relu", solver="adam",
                                   batch_size=64, max_iter=500, random_state=self.seed, tol=1e-6,
                                   n_iter_no_change=50).fit(Xs, Xs)
            self.recon_r2 = self.ae.score(Xs, Xs)
            Z = self._encode(Xs)
        else:
            Z = Xs
        self.zs = StandardScaler().fit(Z)
        grid = {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}
        self.svm = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"), grid, cv=5, scoring="f1_macro",
                                n_jobs=1).fit(self.zs.transform(Z), y)
        return self

    def predict(self, X):
        Xs = np.clip(self.scaler.transform(X), -0.5, 1.5)
        Z = self._encode(Xs) if self.use_ae else Xs
        return self.svm.predict(self.zs.transform(Z))
