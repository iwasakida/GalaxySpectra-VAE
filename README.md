# GalaxySpectra-VAE

SDSS 銀河の可視光スペクトルを VAE / CVAE で低次元に圧縮する研究コード。 [Iwasaki, Cooray & Takeuchi (2023)](https://arxiv.org/abs/2311.17414)

## 保存済みの潜在空間を描く

リポジトリのルートで実行する。Python 3.14 で実行確認済み。

```sh
uv run --python 3.14 scripts/plot_latent_space.py
```

`Data/` の CSV と NumPy 配列から `outputs/latent/` に以下を生成する。

- `latent_space_fig1.pdf` と `.png` — 論文 Figure 1 に対応する恒星質量、SFR、sSFR、T-Type の D1–D2 マップ。
- `latent_space_morphology.pdf` — T-Type を含む形態 9 指標のマップ。
- `latent_spearman.csv` — 物理量 9 列と形態 9 列について、D1〜D4 との Spearman ρ および組ごとの有限値の行数。

図は D1 が −2.5〜2.5、D2 が −2.5〜3.5。論文図を参考に表示域を決め、各軸を既定で 50 分割し、有限値が 5 行以上のビンの中央値を描く。相関には表示域外も含める。出力先は `--output-dir`、解像度と行数の閾値は `--bins`、`--min-count` で指定できる。CSV と配列は既存 Notebook と同じく行順で対応させる。 `mophology` は GitHub 上の既存ファイル名。

## スペクトル配列から学習する

前処理済みの実数 NumPy 配列 `(N, 4000)` が必要。学習用と検証用は別の銀河に分ける。CVAE はそれぞれの配列と同じ行順で、同じ方法でスケールした条件値 `(N,)` または `(N, 1)` を渡す。スペクトルの正規化と分割は入力前に行う。条件値のスケールを調整する場合は学習集合で推定したパラメータを検証・テストにも適用する。

```sh
uv run --python 3.14 train_spectra.py \
  --train /path/to/train.npy --validation /path/to/validation.npy \
  --latent-dim 4 --output-dir outputs/vae4
```

CVAE では `--train-condition /path/to/train_condition.npy` と `--validation-condition /path/to/validation_condition.npy` を追加する。短い試行には `--epochs 2 --batch-size 16 --device cpu` を指定できる。`--init-weights` は同じモデル構造の既存 `state_dict` からの初期化に使う。実行ごとに新しいディレクトリに `config.json`、`history.csv`、検証損失が最良の `best.pth` を保存する。

新しい学習コマンドでは当時の MSE + KL の損失と同じ既定重み（1000、0.1）を使う。Adam の状態をエポック間で保持し、損失を観測行数で重みづけし、検証損失で早期終了する。既存の `3-0-train-VAE.py` と `3-1-train-CVAE.py` も、依存ライブラリを導入済みの Python 環境で同じ引数を使える。公開リポジトリに元の学習用・検証用スペクトル、条件配列、モデル重みは含まれていない。CPU での合成データによる実行確認と、保存済み実データの再作図まで実施。

## Notebook と入出力

| 段階 | 既存ファイル | 復元に必要なもの |
| --- | --- | --- |
| SDSS の FITS 取得 | `0-Download-spectra.ipynb` | 当時採用した銀河 ID と対象 FITS の一覧 |
| 静止系・再サンプル | `1-Make_spectra_Data-Rest-Copy2.ipynb` | 実際に使った波長グリッド、品質マスクの対応、入出力先 |
| 欠損補完・正規化 | `2-Itrative-PCA.ipynb` | スペクトル、マスク、対応表、正規化手順、train/validation/test の分割記録 |
| 学習 | `3-0-train-VAE.py`、`3-1-train-CVAE.py` | 前処理済み配列、CVAE の条件ラベル。当時の学習を再現するには重みと学習設定も必要 |
| 潜在空間 | `4-0-Plot-Latent-Space.ipynb` | 保存済み CSV と潜在座標で図を再生成済み。旧 Notebook が呼ぶ `Plot.py` は未収録 |
| 再構成と条件操作 | `4-1-Plot-Recon-Spectra.ipynb` | モデル重み、サンプルスペクトル、条件のスケーラー、波長配列 |
| SHAP の作図 | `4-2-Shap-values-plot.ipynb` | `shap_values.npy`、説明対象と背景データ、計算手順、波長配列 |
