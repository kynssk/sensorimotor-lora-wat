# Figure 4（Surprise の相対的位置）作成報告

作成日: 2026-12-23  
作業場所: 職場 Mac mini、Dropbox 上の分析フォルダ  
追加学習・追加推論: なし（保存済みの分析表のみ使用）  
既存ファイルの変更: なし（`phase2b/` の分析結果と図など242ファイル（`analysis/` の s2–s5 の WAT 試行表、`experimental/`、`figures/` を含む）、および Figure 3 の作図用 CSV 9ファイルについて、作業前後のハッシュが同一であることを確認した。s1 の試行表 `phase2a/analysis/s1/wat/trials.csv` は読み取りのみ）

## 1. 対象と指標

| 項目 | 内容 |
|---|---|
| 本文図の seed | Phase 2B 確認用 s2–s5 |
| 補足図の seed | 探索段階の s1 を白抜きの点で追加。平均・SD は s2–s5 のまま |
| チェックポイント | iteration 1500 |
| WAT 基準 | 緩和基準（relaxed）の有効試行 |
| 分母閾値 | 0.01（\|y_Joy − y_Sadness\| < 0.01 の試行は R_y を未定義とする） |
| Baseline | 共有 Baseline（iteration 0）。各パネルの実測値を点線1本で示し、4 seed の観測値としては描いていない |

定義（Phase 2A.2 の `phase2a2/scripts/analyze_wat_detail.py` と同じ）:

\[
R_y = \frac{y_\text{Surprise} - y_\text{Sadness}}{y_\text{Joy} - y_\text{Sadness}}
\]

R_y = 0 は Surprise が Sadness と同じ高さ、R_y = 1 は Joy と同じ高さ、R_y = 0.5 は両者の y の中点である。1 を超えると Surprise は Joy より上、0 未満なら Sadness より下にある。

この報告では、次の3つの指標を区別する。図に描いたのは 1 と 2 だけである。

1. **平均座標 R_y**（Panel A、`R_y_from_mean_coords`）: seed ごとに、有効試行の Joy・Surprise・Sadness の y を先に平均し、その平均座標から R_y を1つ計算した値。
2. **trial 中央値 R_y**（Panel B、`R_y_trial_median`）: seed ごとに試行単位で R_y を計算し（分母が閾値未満の試行は除く）、その中央値をとった値。
3. **Surprise が Joy と Sadness のあいだに厳密に入る試行の割合**（`prop_Surprise_strictly_between_y`）: 図には描いていない。`results_audit.csv` R32 の指標であり、R_y の値とは別物である。

入力表:

- 作図: `phase2b/analysis/experimental/wat_relative.csv`（`criterion == relaxed`、`threshold == 0.01`、iteration 1500 と Baseline の iteration 0）
- 再計算照合: `phase2b/analysis/s{2,3,4,5}/wat/trials.csv`、`phase2a/analysis/s1/wat/trials.csv`
- 指標3の照合: `phase2b/analysis/experimental/wat_pairwise.csv`

参考にした既存図: `phase2b/figures/main/surprise_Ry_it1500`（変更していない）

## 2. 図の設計

- 2段構成。上段が Panel A（平均座標 R_y）、下段が Panel B（trial 中央値 R_y）。
- 条件の順序、4グループの配置、配色（Okabe–Ito）、フォント（DejaVu Sans）、seed の点と平均 ± SD の描き方は Figure 1–3 と同じにした。横軸ラベルの間隔は、修正後の Figure 3 と同じ設定にした。
- **縦軸**: 両パネルとも −0.1〜1.3 に統一した。R_y を 0〜1 に切り詰めておらず、全観測値（s1 を含む）と平均 ± SD がこの範囲に収まる。最大は s4 の Control B の trial 中央値 1.143、平均 + SD の最大は Control B の trial 中央値 1.19 である。
- **R_y = 0 と 1 の意味**: 縦軸の目盛りを `Sadness 0`、`Joy 1` と表記し、0 と 1 に薄い灰色の実線を引いた。縦軸名は "Relative y position of Surprise (R_y)"。
- **Baseline**: 各パネル固有の実測値を点線で示した（Panel A 0.981、Panel B 0.760）。
- **中点 R_y = 0.5**: Baseline の点線と区別するため、灰色の一点鎖線にした。凡例は "Midpoint between Joy and Sadness (R_y = 0.5)" で、数学的な参照位置として示しているだけである。ヒトの値や目標値としては扱っておらず、図にも凡例にもそうした表現は入れていない。
- 有意差のアスタリスク、検定、新しい対比は加えていない。
- 本文用は s2–s5。補足用は s1 を白抜きの点で加え、凡例を "Mean ± SD (s2–s5)" とした。
- 図の大きさは約 7.6 × 8.4 インチ（書き出し時の余白を含む）。PNG は 600 dpi。

## 3. 図に使った数値（iteration 1500、緩和基準、閾値 0.01）

### Panel A: 平均座標 R_y

| 条件 | s2 | s3 | s4 | s5 | s2–s5 平均 (SD) | s1（補足図のみ） |
|---|---:|---:|---:|---:|---|---:|
| SM reduced | 0.848 | 0.876 | 0.928 | 0.845 | 0.874 (0.039) | 0.826 |
| Shuffled reduced | 0.888 | 0.831 | 0.820 | 0.840 | 0.845 (0.030) | 0.728 |
| SM full | 0.837 | 0.775 | 0.885 | 0.814 | 0.828 (0.046) | 0.892 |
| Shuffled full | 0.764 | 0.787 | 0.825 | 0.722 | 0.775 (0.043) | 0.736 |
| Control A | 0.847 | 0.857 | 0.937 | 0.885 | 0.882 (0.041) | 0.943 |
| Control B | 0.964 | 0.951 | 0.993 | 0.951 | 0.965 (0.020) | 0.941 |
| Baseline（参照線） | | | | | 0.981 | |

### Panel B: trial 中央値 R_y

| 条件 | s2 | s3 | s4 | s5 | s2–s5 平均 (SD) | s1（補足図のみ） |
|---|---:|---:|---:|---:|---|---:|
| SM reduced | 0.793 | 0.833 | 0.845 | 0.812 | 0.821 (0.023) | 0.750 |
| Shuffled reduced | 0.750 | 0.812 | 0.700 | 0.714 | 0.744 (0.050) | 0.683 |
| SM full | 0.786 | 0.667 | 0.800 | 0.833 | 0.771 (0.073) | 0.750 |
| Shuffled full | 0.750 | 0.771 | 0.733 | 0.667 | 0.730 (0.045) | 0.750 |
| Control A | 0.769 | 0.769 | 0.739 | 0.818 | 0.774 (0.033) | 0.818 |
| Control B | 1.077 | 1.111 | 1.143 | 0.812 | 1.036 (0.151) | 0.913 |
| Baseline（参照線） | | | | | 0.760 | |

有効試行数は seed・条件ごとに 113–120（s1 は 112–120）。分母が閾値未満で R_y が未定義になった試行は 0–14 件で、最大は s2 の Shuffled reduced（14 / 116）である。Baseline は 120 試行中 6 件が未定義だった。平均座標 R_y は有効試行すべての平均座標から計算しており、未定義試行も含む。trial 中央値は未定義試行を除いて計算している。

## 4. 数値の照合

### 4.1 再計算照合（`tables/figure4_recompute_check.csv`）: 175/175 項目が一致

s1–s5 の6条件と Baseline について、`trials.csv` の緩和基準の有効試行から、有効試行数、未定義試行数、平均座標 R_y、trial 中央値 R_y、0〜1 に入る試行割合を計算し直し、`wat_relative.csv` の値と照合した（許容誤差 1e-12）。Baseline は5つの `trials.csv` それぞれに同じ試行が入っており、どれから計算しても同じ値になった。`wat_relative.csv` で seed ごとに複製されている Baseline 行もすべて同じ値であることを確認し、1値だけを参照線に使った。

### 4.2 監査値・報告書との照合（`tables/figure4_manuscript_audit_check.csv`）: 27/27 項目（既知の丸め問題3件を含む）

| 出典 | 内容 | 結果 |
|---|---|---|
| `results_audit.csv` R33 | Baseline の平均座標 R_y 0.9806 | 一致（許容誤差 1e-9） |
| R34-（6条件） | 平均座標 R_y の s2–s5 平均 | 6/6 一致 |
| R35-（6条件） | trial 中央値 R_y の s2–s5 平均 | 6/6 一致 |
| Phase 2B 最終報告 5.2節 | 2桁表示（Baseline と6条件、2指標） | 11/14 が直接の四捨五入で一致。残り3件は下記の既知の丸め問題 |

### 4.3 既知の丸め問題（平均座標 R_y）

Phase 2B 最終報告と原稿は、平均座標 R_y の s2–s5 平均を次のように書いている。3条件では、正確値を小数第2位へ直接四捨五入した値と 0.01 ずれる。

| 条件 | 報告書・原稿 | 正確値 | 直接の四捨五入 |
|---|---:|---:|---:|
| Shuffled reduced | 0.85 | 0.8449 | 0.84 |
| Control B | 0.97 | 0.9647 | 0.96 |
| Shuffled full | 0.78 | 0.7745 | 0.77 |

これは `manuscript_audit` で「研究者判断が必要」とされている項目（R34）と同じであり、今回新たに見つかったものではない。スクリプトでは、監査表にこの3件が同じ内容で記録されている場合に限って照合済みとして扱い、それ以外の不一致は停止するようにした。図は正確値で描いており、丸めの影響を受けない。原稿の表記をどちらにそろえるかは研究者の判断に残る。いずれの値でも、「Surprise が中点付近に配置される傾向は観察されなかった」という結論は変わらない。

### 4.4 Baseline の2つの値の区別

Baseline は、平均座標 R_y が 0.98、trial 中央値が 0.76 である。両者が大きく違うのは、Baseline では Surprise が Joy の近くに置かれる試行が多く、R_y が 1 を超える試行が 44%（定義された114試行中）ある一方、0.5–0.8 付近の試行もあるためである（試行単位の四分位範囲は 0.67–1.27）。平均座標から作る R_y は、試行ごとの R_y の中央値と一致する必要はない。原稿で Baseline の値を引用するときは、どちらの指標かを明記する必要がある。

### 4.5 Surprise が厳密にあいだに入る試行の割合（図には描いていない）

`wat_pairwise.csv` の `prop_Surprise_strictly_between_y` を `results_audit.csv` R32 と照合し、7/7 が小数第4位で一致した（`tables/figure4_strictly_between_not_plotted.csv`）。

| Baseline | SM reduced | Shuffled reduced | SM full | Shuffled full | Control A | Control B |
|---:|---:|---:|---:|---:|---:|---:|
| 0.533 | 0.479 | 0.510 | 0.523 | 0.397 | 0.463 | 0.464 |

（学習条件は s2–s5 の平均。）これは「Surprise が Joy と Sadness のあいだに入るかどうか」の割合であり、あいだのどこに入るかを示す R_y とは別の指標である。R_y の値（0.87 など）を「あいだに入る割合」と読んだり、逆にこの割合（0.53 など）を R_y と読んだりしないよう注意が必要である。

## 5. 図から読み取れること（記述のみ）

- Panel A では、6条件すべてで平均座標 R_y の seed 値が 0.72–0.99 にあり、中点 0.5 から離れている。多くの条件で Baseline（0.98）より下がっているが、Joy 寄りの位置にとどまる。
- Panel B では、Control B 以外の条件の trial 中央値が Baseline（0.76）付近の 0.67–0.85 にある。Control B は s2–s4 が 1.08–1.14（Surprise が Joy より上）で、s5 だけが 0.81 のため、SD が大きい。
- どちらの指標でも、学習後に Surprise が中点付近へ移る傾向は見られない。中点は数学的な参照位置であり、ここから人間らしさを評価するものではない。

## 6. 凡例案（英語）

> **Figure 4.** Relative vertical position of Surprise between Joy and Sadness. Word-association task (WAT) responses at the final checkpoint (iteration 1500), relaxed criterion, for the four confirmatory training seeds (s2–s5). The relative position is defined as R_y = (y_Surprise − y_Sadness) / (y_Joy − y_Sadness); R_y = 0 corresponds to the height of Sadness and R_y = 1 to the height of Joy (grey solid lines). Trials with |y_Joy − y_Sadness| < 0.01 were treated as undefined. (A) R_y computed from each seed's mean coordinates of the three words. (B) Median of trial-level R_y within each seed. Coloured points are individual seeds; black horizontal bars and whiskers show the mean ± SD across seeds. Dotted lines show the Baseline model with no fine-tuning, evaluated once (A: 0.98; B: 0.76). The dash-dotted line marks R_y = 0.5, the arithmetic midpoint between Joy and Sadness, shown as a geometric reference only. Both panels share the same y-axis range, and values are not truncated to the 0–1 interval.

補足図用（追加する一文）:

> Open circles show the exploratory seed s1, which is not included in the mean ± SD.

## 7. 成果物

```text
manuscript_figures/figure4_surprise_relative_position/
  scripts/make_figure4.py
  figures/figure4_surprise_relative_position.{pdf,svg,png}          本文用（s2–s5）
  figures/figure4_surprise_relative_position_with_s1.{pdf,svg,png}  補足用（s1 を追加）
  tables/figure4_seed_values.csv                       seed × 条件の R_y（s1 を含む）、有効・未定義試行数、四分位
  tables/figure4_baseline.csv                          Baseline（共有、1行）
  tables/figure4_condition_summary.csv                 s2–s5 の平均・SD・最小・最大
  tables/figure4_condition_summary_s1_s5_not_plotted.csv  s1–s5 の要約（参考、図には使っていない）
  tables/figure4_plot_values.csv                       本文用の作図値（参照線 0 / 0.5 / 1 を含む）
  tables/figure4_plot_values_with_s1.csv               補足用の作図値
  tables/figure4_recompute_check.csv                   trials.csv からの再計算照合（175/175）
  tables/figure4_manuscript_audit_check.csv            監査値・報告書との照合（27/27、うち既知の丸め問題3件）
  tables/figure4_strictly_between_not_plotted.csv      厳密にあいだに入る試行の割合（R32、図には描いていない）
  report_ja.md
```

## 8. 再現方法

```bash
cd B_analysis/gemma-lora-analysis/manuscript_figures/figure4_surprise_relative_position
[LOCAL_PATH] scripts/make_figure4.py
```

照合で想定外の不一致が1件でもあると終了コード 1 で停止する。書き込み先は本ディレクトリだけである。
