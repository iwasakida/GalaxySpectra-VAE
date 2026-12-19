# GalaxySpectra-VAE

SDSS と DESI の銀河可視光スペクトルを VAE / CVAE で低次元に圧縮し、潜在座標を解釈する研究コード。 [Iwasaki, Cooray & Takeuchi (2023)](https://arxiv.org/abs/2311.17414)

## DESI DR1 の論文と解析コード

[A Six-Dimensional Representation of Nearby Galaxy Spectra with DESI（PDF）](manuscript/desi-galaxy-manifold/manuscript.pdf) は、BGS Bright・Faint の計307,276銀河で行った次元比較、6次元表現の分光診断、波長帯別 SHAP、ノイズ検証をまとめた原稿です。

- [LaTeX・図・集計表のZIP](manuscript/desi-galaxy-manifold-source.zip)
- [原稿のビルド・図と集計の再現手順](manuscript/desi-galaxy-manifold/README.md)
- [英文と図のレビュー記録](manuscript/desi-galaxy-manifold/EDITORIAL_REVIEW.md)

| 工程 | スクリプト |
| --- | --- |
| 銀河カタログと前処理 | [全空域カタログ](scripts/build_desi_allsky_catalog.py)、[BGS 同数サンプル](scripts/prepare_desi_bgs_balanced.py)、[空域分割](scripts/prepare_desi_vae_splits.py) |
| 次元比較 | [VAE の学習](scripts/train_desi_predictive.py)、[予測対数尤度・輝線の評価](scripts/evaluate_desi_predictive.py)、[PPCA](scripts/compare_desi_ppca.py) |
| 6次元の解釈 | [符号化・PCA](scripts/encode_desi_interpretation.py)、[カタログ照合](scripts/join_desi_interpretation_catalogs.py)、[分光診断](scripts/analyze_desi_interpretation.py)、[ノイズ感度](scripts/check_desi_latent_noise.py) |
| 波長帯別 SHAP | [SHAP の計算](scripts/attribute_desi_latent.py)、[集計](scripts/summarize_desi_shap.py) |
| 付録Aの局所変動とノイズ検証 | [拡散幾何の計算](scripts/analyze_desi_mdg.py)、[付録図・集計](manuscript/desi-galaxy-manifold/summarize_mdg_appendix.py) |

論文の集計表と図は `manuscript/` に収録しています。生スペクトル、前処理済み配列、学習済みチェックポイントはローカルの `outputs/` に生成されます。

## DESI DR1 Growing SOM

[Growing Self-Organizing Maps of DESI Galaxy Spectra（PDF）](manuscript/desi-growing-som/manuscript.pdf) は、1,200銀河と全246,822訓練銀河で学習したマップを同じテスト標本で比較した原稿です。全307,276銀河の恒星質量・星形成の分布、テスト誤差、空域ブートストラップ区間を掲載しています。[図・集計表・再現手順](manuscript/desi-growing-som/README.md)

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

## DESI DR1 で取得から再学習する

2026年12月14日に確認した一般公開の DESI 分光データは DR1。元研究との比較用に、近傍の BGS Bright を選びます。Redrock と coadd は [DESI 公開アーカイブ](https://data.desi.lbl.gov/doc/releases/dr1/) の `iron/main/bright` を使います。

```sh
run=outputs/desi-dr1-pilot
uv run --python 3.14 scripts/prepare_desi_dr1.py \
  --raw "$run/raw" --output-dir "$run/prepared" \
  --train-pix 31542 --validation-pix 23040 --test-pix 10080

uv run --python 3.14 train_spectra.py \
  --train "$run/prepared/train.npy" --train-mask "$run/prepared/train_mask.npy" \
  --validation "$run/prepared/validation.npy" --validation-mask "$run/prepared/validation_mask.npy" \
  --test "$run/prepared/test.npy" --test-mask "$run/prepared/test_mask.npy" \
  --latent-dim 4 --epochs 3 --batch-size 16 --device cpu --output-dir "$run/vae4"
```

生データは約1.05 GB。再実行時は `--raw` を共有して、前処理と学習の出力先に新しいディレクトリを指定できます。元 FITS は公開チェックサムで検証します。`provenance.json` に入力の URL と SHA-256、`objects.csv` に分割ごとの行番号・TARGETID・HEALPix・赤方偏移を保存します。

- BGS Bright、`GALAXY`、`ZWARN=0`、`DELTACHI2>40`、`0.01<z<0.1` を採用。分割ごとに異なる HEALPix を指定し、分割をまたぐ TARGETID の重複を検出します。この小標本は代表性を評価する用途を想定していません。
- B/R/Z の重なりでは、`MASK=0` かつ有効な逆分散を持つ画素を逆分散で合成します。静止系の線形 3700–8350 Å を4,000点に分け、有効画素が出力ビン全体を覆う場合だけ観測扱いにします。波長、逆分散、マスクを別に保存します。逆分散は画素間共分散を無視した近似値です。
- 5000–5500 Å の有効なフラックスの中央値で規格化し、測定誤差にも同じ倍率を適用します。学習損失には観測済みのビンだけを含め、各銀河の平均二乗誤差を使います。入力の欠損ビンはゼロで表し、逆分散は保存します。本試行の損失には逆分散そのものを重みとして使っていません。
- 検証損失でチェックポイントを選んだ後、別の空域のデータを `test_metrics.json` に記録します。規模を増やすときは、サンプル表を先に作り、空域単位のファイル処理と GPU 上の学習に分けると、全サーベイの coadd をローカルに保存せずに進められます。

実データの試行では学習70・検証33・テスト13本が得られました。上のコマンドの学習設定を `--epochs 30 --patience 8` に変更すると、同じ設定・CPU環境では21エポックで停止し、検証損失が最良だった13エポック目を採用しました。テストのマスク付き MSE は約0.217、学習集合の平均スペクトルを用いた基準は約0.275でした。これは取得から評価までの動作を確認する小規模試行で、潜在次元の選択や輝線再現性の評価には使っていません。

## DESI DR1 BGS Bright の前処理済みデータ

9空域分の公開 FITS を検証し、`outputs/desi-dr1-prepared-v1/` に432銀河を保存しました。区分は `train` 296・`validation` 79・`test` 57で、各区分の HEALPix は互いに重なりません。区分名はデータの用途を表します。この処理はスペクトルの取得と前処理で完結します。

```sh
uv run --python 3.14 scripts/prepare_desi_dr1.py \
  --raw outputs/desi-dr1-pilot/raw \
  --output-dir outputs/desi-dr1-prepared-v1 \
  --train-pix 31542 31540 31545 16050 27555 \
  --validation-pix 23040 23044 \
  --test-pix 10081 10084
```

出力先がすでに存在する状態で再作成するときは、新しい `--output-dir` を使います。使った18本の FITS は合計約3.83 GBで、全ファイルを公開 SHA-256 と照合しました。再取得するときの保存先は `--raw` で指定します。

- `wavelength_angstrom.npy` は静止系3700–8350 Åの線形4,000点。
- 各区分の `<split>.npy`、`<split>_ivar.npy`、`<split>_mask.npy` は、フラックス、逆分散、有効マスクを同じ行順・波長順で収録します。無効なビンのゼロは欠損の表現なので、使用時はマスクを参照してください。
- `objects.csv` は `row`（区分内の0始まり行番号）、TARGETID、座標、赤方偏移、観測被覆率、連続光S/Nの目安、おもな輝線と4000 Åブレーク周辺の被覆率を収録します。
- `selection_counts.csv` の件数は左から順に条件を適用した累積値です。この9空域では8,566件から BGS Bright 3,307件、銀河として分類されたもの3,226件、赤方偏移の品質条件を満たすもの3,167件を経て、指定の赤方偏移範囲に432件が入りました。全432件が波長被覆と正規化の条件も満たしました。
- `provenance.json` に各ファイルの出典URL・チェックサム、選択条件、品質確認に使った波長窓を保存します。

## DESI DR1 全空域の銀河カタログ

`scripts/build_desi_allsky_catalog.py` は、NOIRLab Astro Data Lab の `desi_dr1.zpix` から `ZCAT_PRIMARY` が真で `SPECTYPE='GALAXY'` の全対象を取得します。空域・観測プログラム・赤方偏移・恒星質量で絞りません。赤方偏移に警告がある銀河も保存し、集計では全件と `ZWARN=0` の件数を併記します。 [DESI DR1 のデータベース](https://data.desi.lbl.gov/doc/access/database/)

```sh
uv run --python 3.14 scripts/build_desi_allsky_catalog.py \
  --output-dir outputs/desi-dr1-allsky
```

公開データベースから必要な列だけを取得します。生 FITS や途中の CSV は保存せず、HEALPix の範囲ごとに圧縮 Parquet を作ります。再開時は同じコマンドを実行すると、公式カタログの件数と行数が一致する完了済みファイルを再利用します。

- `catalog/` は公式の代表スペクトル1本につき1行のカタログです。TARGETID、HEALPix、ファイバーの平均位置、赤方偏移・警告・ターゲットフラグ、観測プログラム、おもな輝線のフラグを保存します。
- `counts_by_redshift.csv` は赤方偏移ビンごとの全件数と品質別・輝線別の件数です。区間 `[a,b)` は下限を含み、上限を含みません。欠測と負の赤方偏移は別に数え、総件数に含めます。
- `healpix_counts.csv` は公式カタログで先に数えた件数です。出力側は全体の行数とユニーク TARGETID 数をこの合計と照合します。`catalog_query.sql` と `metadata.json` から集計条件を確認できます。

輝線は [DESI DR1 の AGN/Galaxy 輝線カタログ](https://data.desi.lbl.gov/doc/releases/dr1/vac/agngal/) と代表スペクトルの `TARGETID`・`SURVEY`・`PROGRAM`・`HEALPIX` で結合します。3種類のビットマスクは同じビット割り当てで、0から順に [O II]、Hβ、[O III]、Hα、[N II]、[S II] です。

| フラグ | 判定 |
| --- | --- |
| `nominal_coverage_mask` | 輝線の中心が DESI の公称観測範囲 3600–9800 Å に入る |
| `measured_mask` | 公称範囲内で、対応する代表スペクトルの公開輝線フィットに有限のフラックスと正の有限逆分散がある |
| `detected_mask` | 測定値があり、正のフラックスで S/N が3以上 |

[O II] と [S II] は二重線の両成分に測定値があり、少なくとも一方が S/N 3以上の場合を検出とします。輝線カタログに対応行がない対象は母数に残し、測定・検出には数えません。個別の FITS 画素マスクは、この集計では読み込んでいません。 [DESI の観測波長域](https://iopscience.iop.org/article/10.3847/1538-3881/ae4c43)

容量を節約するため、取得済み試行の生 FITS は削除し、前処理済み配列と出典・チェックサムを保持しています。再実行時は必要な生 FITS が再取得されます。

全空域の取得結果は45個の Parquet に分かれており、合計734,049,609バイトです。15,858,900個の TARGETID が一意で、18,075個の HEALPix すべてで出力件数と公式集計が一致しました。赤方偏移の警告なしは14,179,871件、代表スペクトルの輝線カタログ一致は15,621,788件です。赤方偏移別の集計は `counts_by_redshift.csv`、警告なしの集計を `0 ≤ z < 2` で表示した図は `redshift_and_line_coverage.png` にあります。
