# GalaxySpectra-VAE

**DESI DR1 近傍銀河スペクトルの 6 次元潜在表現と物理的解釈**

[English](README.md) | **日本語 (Japanese)**

> **論文へのクイックアクセス:** [**論文 PDF を開く (`manuscript/desi-galaxy-manifold/manuscript.pdf`)**](manuscript/desi-galaxy-manifold/manuscript.pdf) · [LaTeX 原稿 (`manuscript/desi-galaxy-manifold/manuscript.tex`)](manuscript/desi-galaxy-manifold/manuscript.tex) · [ソース一式 (`.zip`)](manuscript/desi-galaxy-manifold-source.zip) · [原稿ビルド・再現手順](manuscript/desi-galaxy-manifold/README.md) · [先行 SDSS 論文 (arXiv:2311.17414)](https://arxiv.org/abs/2311.17414)

![6次元 DESI 分光 VAE の PC1-PC2 平面における D_n(4000)・Hα+[N II] EW・[O III] 5007 EW の中央値マップ](manuscript/desi-galaxy-manifold/figures/latent_diagnostics.png)

---

## 使用データ

- **DESI DR1 Bright Galaxy Survey (BGS) 可視光スペクトル**：$0.03 \le z < 0.15$ の近傍銀河 **307,276 天体**（BGS Bright 153,638・BGS Faint 153,638 の同数標本、`ZWARN=0`）。静止系 $3650$–$7300\,\mathrm{\AA}$ を対数等間隔 4,096 ビンへ再ビニング（有効ビン率 $\ge 95\%$、平均 99.61%、$5400$–$5600\,\mathrm{\AA}$ 中央値で規格化し逆分散も伝播）。
- **空域非重複 HEALPix 分割**：学習 **246,822**・検証 **29,830**・独立テスト **30,624** 銀河。物理解釈用に DESI BGS 群カタログ（検証 5,858 / テスト 6,088）および FastSpecFit（検証 1,072 / テスト 1,279）を照合。
- **先行 SDSS 資産**：[Iwasaki, Cooray & Takeuchi (2023)](https://arxiv.org/abs/2311.17414) の SDSS VAE/CVAE 学習スクリプト・Notebook・保存済み潜在座標（`Data/`）も同梱。

## 手法

- **誤差・マスク対応 1D 畳み込み VAE**：規格化フラックス・$\log(1+s_i^{-2})/3$・有効マスクを入力とし、潜在次元 $d \in \{3, 4, 6, 8, 16\}$（$d=6$ で 405,877 パラメータ）へ圧縮。観測分散 $s_i^2$ に学習バンド分散 $\tau_{b(i)}^2$ を加えた条件付きガウス尤度で学習。
- **予測対数尤度（LPD）による次元選択**：85:15 混合ガウスからの重要度サンプリング（$K=1,024$）で検証・テスト各 4,096 銀河の LPD を評価し、16 次元基準に対する 400 回 HEALPix ブロックブートストラップ片側 95% 上限が $0.005$ nat/bin 以下となる最小次元を選定。線形 PPCA（AIC/BIC）および 5 輝線の等価幅再構成誤差も別途比較。
- **物理解釈と寄与度分解**：2 つの独立シードで学習した 6 次元潜在平均に PCA を適用し、デコーダ応答スペクトル・偏 Spearman 相関・96 波長帯（各約 $38\,\mathrm{\AA}$）グループ化 Shapley 値（SHAP）・ノイズ注入感度（S/N 半減試験）を解析。

## 主な成果

![6つの PCA 整列潜在軸それぞれに沿ったデコーダのスペクトル変化（弱ブレーク・強ブレーク銀河別）](manuscript/desi-galaxy-manifold/figures/axis_spectra.png)

- **6 次元で予測対数尤度基準を達成**：検証・テスト双方で $0.005$ nat/bin 許容幅を満たす最小次元は **$d=6$**。16 次元基準に対するテスト差は **0.00024 nat/bin**（片側 95% 上限 **0.00055**）で、第 2 シード（上限 **0.00180**）および全 BGS クラス・赤方偏移帯でも再現。線形 PPCA は 57〜3,641 次元（制限時は 16 次元）を要する。
- **輝線再構成における 6 次元と 8 次元の境界**：全 5 輝線の等価幅基準を同時に満たす最小次元は 8 次元であり、29,371 テスト銀河における $[\mathrm{O\,II}]$ 等価幅の中央値絶対誤差は 6→8 次元で **6.10 → 5.74 $\mathrm{\AA}$** へ改善。
- **再現性のある物理軸と波長帯 SHAP**：シード間のテスト軸 Spearman 相関は **0.55〜0.96**（正準相関 **0.852〜0.999**）。PC1 が色・$D_{\mathrm{n}}(4000)$・sSFR を追跡し、後続軸が $\mathrm{H}\alpha+[\mathrm{N\,II}]$ 強度や電離励起比を捉える。グループ化 SHAP では PC5 が $[\mathrm{O\,III}]$ 帯、PC6 が $[\mathrm{O\,II}]$ 帯へ再現性高く応答することを確認。
- **ノイズ感度限界の特定**：1,200 テストスペクトルの S/N を半減させるノイズ注入試験で PC6 が最大の応答を示し、高次座標の解釈が観測ノイズと初期化に敏感になる境界を定量化。

## リポジトリ構成と再現手順

| パス | 内容 |
| --- | --- |
| [`manuscript/desi-galaxy-manifold/`](manuscript/desi-galaxy-manifold/) | 論文 PDF（`manuscript.pdf`）、LaTeX 原稿、図表、集計表、[英文・図レビュー記録](manuscript/desi-galaxy-manifold/EDITORIAL_REVIEW.md) |
| [`scripts/`](scripts/) | DESI カタログ構築・空域分割（`prepare_desi_vae_splits.py`）、VAE/PPCA 学習・評価（`train_desi_predictive.py`, `evaluate_desi_predictive.py`）、物理解釈・SHAP・ノイズ検証 |
| `train_spectra.py`・`0-`〜`4-*.ipynb` | SDSS VAE/CVAE の学習スクリプトおよび元解析 Notebook |

論文 PDF・図・集計表の再現手順は [`manuscript/desi-galaxy-manifold/README.md`](manuscript/desi-galaxy-manifold/README.md) を参照してください。
