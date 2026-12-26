# Figure 1（学習の成立と未学習語への汎化）作成報告

作成日: 2026-12-23  
作業場所: 自宅 Mac、Dropbox 上の分析フォルダ  
追加学習・追加推論: なし（保存済みの分析表と項目別出力のみ使用）  
既存ファイルの変更: なし（作業後に、本ディレクトリ外で更新されたファイルがないことを確認した）

追記（2026-12-23、職場 Mac mini）: 凡例の Baseline 表記を `Baseline (untrained model)` から `Baseline (no fine-tuning)` に変更した。デザインと数値は変更していない。作図用 CSV のハッシュは変更前と同一である。

## 1. 対象

| 項目 | 内容 |
|---|---|
| seed | Phase 2B 確認用 s2–s5（s1 は含めない） |
| チェックポイント | iteration 1500 |
| 評価語 | Test 200語（`items == test`） |
| 評定課題 | 各条件固有の課題（`subset == own`, `target == true`）。共通11次元の転移評価は使っていない |
| Baseline | Phase 2A 共有 Baseline（iteration 0）。各グループの評定課題の値を1つだけ使った |

| グループ | 学習条件 | 評定課題（prompt） | 学習対象次元 |
|---|---|---|---|
| Sensorimotor (4 dimensions) | SM reduced / Shuffled reduced | `sm4` | Gustatory, Visual, Head, Torso |
| Sensorimotor (11 dimensions) | SM full / Shuffled full | `sm11` | 感覚運動11次元 |
| Control A (4 dimensions) | Control A | `ctrl_a` | AoA, Prevalence, LDT_RT, LDT_ACC |
| Control B (4 dimensions) | Control B | `ctrl_b` | Zipf, NLett, PhonN, NMorph |

入力表:

- `phase2b/analysis/s2〜s5/rating/metrics_summary.csv`（と、相関が未定義の次元を特定するための `metrics_per_dim.csv`）
- `phase2a/analysis/s1/rating/metrics_summary.csv`（`model == baseline`）
- 再計算による照合用: 各 `items_long.csv`、`phase2b/data/splits/train.csv`

## 2. 指標の定義（既存分析と同じ）

- **相関**: 次元ごとの Pearson r を、学習対象次元で平均した値。
- **MAE / RMSE**: 有効セル全体（語 × 次元）で計算。
- **定数予測（constant predictor）**: 学習データ（`train.csv`）の次元別平均を、すべての Test 語の予測値とする。MAE はグループ内のすべての seed・条件と Baseline 行で同じ値だった（スクリプト内で一致を確認）。定数予測の相関は未定義なので、Panel A には描いていない。
- **seed 平均と SD**: s2–s5 の4値の平均と標本 SD（ddof = 1）。

## 3. 図の設計

- 学習条件ごとに、各 seed の値を点で示し、その右に平均（太い横線）と ±SD（ひげ）を描いた。棒グラフは使っていない。
- seed の色は既存の Phase 2B の図と同じ Okabe–Ito 配色（s2 #0072B2、s3 #D55E00、s4 #009E73、s5 #CC79A7）。フォントも既存の図と同じ DejaVu Sans。
- Baseline は、グループの幅いっぱいに引いた黒の点線1本で示した。4 seed 分の観測値としては描いていない。
- 定数予測は Panel B にだけ、灰色の破線で示した。
- 4グループは別々の小パネルに分け、間隔を空けた。各グループの見出しには学習対象の次元数を書き、次元数の異なるグループを横並びで比べるような配置は避けた。縦軸の範囲は同じパネルの中で統一した（A: −0.2〜0.9、B: 0〜1.6）。Panel A は負の値も表示でき、r = 0 には細い灰色の線を引いた。
- 有意差のアスタリスクは付けていない。
- 図の大きさは 7.4 × 8.6 インチ（両段組の幅を想定）。目盛りは 12 pt、パネル見出しは 13.5 pt。PNG は 600 dpi。PDF と SVG ではフォントを埋め込みまたはテキストのまま保持しており、文字を編集できる。

## 4. 図に使った数値（s2–s5、Test、iteration 1500）

| 条件 | r 平均 (SD) | MAE 平均 (SD) | RMSE 平均 (SD) | 有効セル数 / seed |
|---|---|---|---|---|
| SM reduced | 0.450 (0.041) | 0.516 (0.021) | 0.730 (0.020) | 800 / 800 |
| Shuffled reduced | 0.054 (0.034) | 0.621 (0.012) | 0.866 (0.013) | 800 / 800 |
| SM full | 0.509 (0.020) | 0.622 (0.019) | 0.870 (0.024) | 2200 / 2200 |
| Shuffled full | 0.046 (0.058) | 0.851 (0.046) | 1.176 (0.052) | 2200 / 2200 |
| Control A | 0.518 (0.046) | 0.744 (0.046) | 1.016 (0.077) | 800 / 800 |
| Control B | 0.769 (0.029) | 0.559 (0.051) | 0.893 (0.053) | 800 / 800 |

| グループ | Baseline r | Baseline MAE | Baseline RMSE | 定数予測 MAE | 定数予測 RMSE |
|---|---|---|---|---|---|
| Sensorimotor (4) | 0.110 | 1.478 | 1.897 | 0.556 | 0.739 |
| Sensorimotor (11) | 0.123 | 1.293 | 1.688 | 0.630 | 0.822 |
| Control A | 0.081 | 1.495 | 1.838 | 0.917 | 1.109 |
| Control B | −0.058 | 1.477 | 1.932 | 1.060 | 1.324 |

seed ごとの値は `tables/figure1_seed_metrics.csv` にある。学習条件では、すべての seed で有効セル率が 1.0 だった。

## 5. 数値の監査

1. **既存の `manuscript_audit` との照合**（`tables/figure1_manuscript_audit_check.csv`）: **41/41 項目が一致**。
   - `results_audit.csv` の R01–R11 と R55（相関、MAE、SM 4次元の定数予測 MAE、RMSE、有効セル数、Baseline の r と MAE）とは、許容誤差 1e-9 で一致した。
   - 報告書本文の値とも一致した。対象は、SM full の定数予測 0.6298、Control A 0.518、Control B 0.769、Control A/B の Baseline（0.081 / −0.058）、修正案に記載された定数予測 MAE（0.63 / 0.56 / 0.92 / 1.06）。
   - 次の記述も確認した。SM full の MAE が定数予測を下回らないのは s3 と s5。Shuffled 条件の MAE は4 seed すべてで定数予測を上回る。
2. **項目別出力からの再計算**（`tables/figure1_recompute_check.csv`）: **168/168 項目が一致**（差 < 1e-9）。`items_long.csv` から、相関、MAE、RMSE、有効セル数、セル総数（200語 × 次元数）を計算し直した。定数予測 MAE は `train.csv` の次元別平均から計算し直した。

## 6. 注意点（本文・凡例に反映を推奨）

- **Shuffled 条件の相関は、一部の次元を除いた平均である。** 4 seed すべてで、Shuffled reduced は Gustatory を、Shuffled full は Gustatory と Olfactory を、全200語で 0 と出力した。予測が一定なので、その次元の相関は定義できない。既存分析（と原稿の .05）は、残りの次元（それぞれ 3/4、9/11）の平均である。0 として平均に含めてはいない。凡例か Methods に明記することを推奨する。
- Panel B で、SM reduced と SM full の MAE は定数予測とほぼ同じ高さにある。SM full の平均 MAE（0.622）は定数予測（0.630）をわずかに下回るが、s3 と s5 では下回らない。MAE だけを根拠に「定数予測より正確」とは書かない方がよい。
- Control A/B の定数予測 MAE は、感覚運動グループより大きい。これは評定尺度と次元の分布が違うためで、図はグループ間で絶対値を比べるためのものではない。

## 7. 凡例案（英語）

> **Figure 1.** Learning of the trained dimensions and generalization to untrained words. Ratings of the 200 test words at the final checkpoint (iteration 1500) on each condition's own rating task, for the four confirmatory training seeds (s2–s5). (A) Pearson correlation between model and human ratings, computed per dimension and averaged across the trained dimensions. (B) Mean absolute error across all valid word × dimension cells. Coloured points are individual seeds; black horizontal bars and whiskers show the mean ± SD across seeds. Dotted lines show the untrained model (Baseline) on the same rating task, evaluated once. Dashed lines in (B) show a constant predictor that assigns each dimension's training-set mean to every test word; its correlation is undefined and is not shown in (A). Groups differ in their trained dimensions and rating scales, so absolute values should be compared only within a group. In the shuffled conditions, the model gave the same rating to every word on Gustatory (and on Olfactory for Shuffled full) in all seeds; these dimensions have undefined correlations and are excluded from the averages in (A).

## 8. 成果物

```text
manuscript_figures/figure1_learning_generalization/
  scripts/make_figure1.py
  figures/figure1_learning_generalization.{pdf,svg,png}
  tables/figure1_plot_values.csv              図に描いた全数値（seed 値、平均、SD、Baseline、定数予測）
  tables/figure1_condition_summary.csv        条件別の平均・SD・最小・最大（r、MAE、RMSE）と参照値
  tables/figure1_seed_metrics.csv             seed 別の値（RMSE、有効セル数、相関が未定義の次元を含む）と Baseline 行
  tables/figure1_manuscript_audit_check.csv   manuscript_audit との照合（41/41 一致）
  tables/figure1_recompute_check.csv          items_long からの再計算（168/168 一致）
  report_ja.md
```

## 9. 再現方法

この Mac のシステム Python には pandas と matplotlib がないため、Dropbox の外の `/tmp/fig1_venv` に `env/requirements-freeze.txt` と同じ版（pandas 3.1.1、matplotlib 3.11.2、numpy 2.5.4、scipy 1.18.1）の環境を作って実行した。

```bash
python3 -m venv /tmp/fig1_venv
/tmp/fig1_venv/bin/pip install pandas==3.1.1 matplotlib==3.11.2 numpy==2.5.4 scipy==1.18.1
cd B_analysis/gemma-lora-analysis/manuscript_figures/figure1_learning_generalization
/tmp/fig1_venv/bin/python scripts/make_figure1.py
```

スクリプトは、照合で不一致が1件でもあると終了コード 1 で停止する。書き込み先は本ディレクトリだけである。
