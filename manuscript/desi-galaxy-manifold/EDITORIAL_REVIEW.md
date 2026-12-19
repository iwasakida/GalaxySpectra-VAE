# 英語原稿の改稿記録

対象は既存のLaTeX原稿全体。天文学の原著論文として、投稿誌固有の書式は設定せずに改稿した。実装と保存済みの数値を照合し、科学的な結論の範囲を保った。本文の執筆・図の確認はローカルで行った。

## 参照した編集手順

- [K-Dense Scientific Writing](https://github.com/K-Dense-AI/claude-scientific-writer/blob/main/skills/scientific-writing/SKILL.md) の構成、数値・方法の照合、図表ガイドを使用した。原稿末尾に手順の文献を記載した。
- [fmschulz/omics-skills の Scientific Writing](https://github.com/fmschulz/omics-skills/blob/bf5afd6aa3eae7d0b8018bd30ec8e0d3521d9b75/skills/scientific-writing/SKILL.md) の全体レビューを使用した。現行ブランチでは指定パスが移動していたため、この手順が残るコミットを参照した。

## レビューの主な指摘と対応

| 箇所 | 確認項目 | 対応 |
| --- | --- | --- |
| 要旨・序論 | 冗長さ、文構造 | 研究の問いと評価設計を先に示し、主要な推定値と片側上限を要旨に記載した。 |
| 方法 | 数値・実装との一致 | 旧稿は、重要度サンプリングにエンコーダの事後分布をそのまま用いると記述していた。実装に合わせ、同じ平均を持つ分散の異なる二つのガウス分布を85対15で混ぜた提案分布に、本文と式を修正した。 |
| 方法・表1 | 定義と表記 | 6次元の採用に使った予測対数密度の許容差と、サンプル数を変えたときのモンテカルロ誤差の許容差を区別した。二つの分割で同じ比較対象を使うことと、各4,096銀河の分母を明示した。 |
| 結果 | 用語・数値 | 対応を揃えた座標間のSpearman順位相関、共変量を調整した偏Spearman順位相関、順位回帰の座標寄与のPearson相関を区別した。[O II]等価幅の比較対象は共通の29,371銀河と明記した。 |
| 結果・考察 | 文の役割 | 観測結果と物理的解釈を分け、PPCAの方法を方法節に移した。6次元の圧縮結果と、6個の独立した物理的自由度を検証する条件を区別した。 |
| 参考文献 | 一次資料 | SDSSの6座標と波長帰属の引用をそれぞれの主張に対応させ、確認できた出版版のDOIを記載した。 |

## 図の出典と説明

図は既存のVAE解析出力からベクターPDFに描画した。静止系波長・輝線の位置・4000 Å帯を分光図間で揃え、種別は色と線種で識別できるようにした。

中央値とばらつきを同じ座標面に並べる構成は [Cooray et al., Fig. 4](https://arxiv.org/pdf/2210.05862) を参照した。比較対象のプロファイルと差分を分ける構成、および差分の基準線は [Uchida et al., Figs. 5–6](https://arxiv.org/pdf/2505.06815) を参照した。

| 図 | 解析配列と照合資料 | 図の読み取り |
| --- | --- | --- |
| 1 | `latent_coordinates.parquet` のテスト座標と観測分光指標 | PC1–PC2平面上の4000 Åブレークと2種の線等価幅。上段はセル中央値、下段は四分位範囲。 |
| 2 | `axis_spectra.npz` と `axis_spectral_effects.csv` | 6パネルは座標ごとの復元フラックスの差。帯は各波長における銀河アンカーの16–84パーセンタイル。 |
| 3 | `shap_grouped.npz` と `seed_alignment.json` | 6パネルの階段線は、波長帯ごとの平均絶対SHAP値の比率。 |
| 4 | 図3と同じ配列、対象の選定は `shap_verification.json` | 1銀河のPC3とPC4の符号付きSHAP値と、座標を揃えた後のシード間差。 |
| 5 | `mdg_noise_overlap.csv` と `mdg_halpha_ew_matching.csv` | ノイズ注入後の重なりの分布、観測フラックスからのペア差と空域ブートストラップ区間、等価幅を調整した比較。 |

## 照合資料

- 選択とカバレッジは tables/sample_coverage.csv と前処理のREADME。予測対数密度と等価幅は tables/paired_dimension_comparison.csv、tables/seed_confirmation_test.csv および評価コードの importance・cluster_interval 関数。
- 相関と物理量は tables/axis_associations.csv、tables/association_beyond_pc1.csv、tables/physical_readout.csv。ノイズ感度と波長帰属は tables/noise_injection.csv、tables/precision_only.csv、tables/shap_signed_agreement.csv および元のSHAP配列。
- 投稿誌の体裁・所属・投稿時の開示文は未確定。後半の座標の物理的同定とDESI BGS外への一般化には、独立したデータによる検証が必要。
