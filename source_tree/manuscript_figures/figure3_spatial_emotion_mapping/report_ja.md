# Figure 3（ファインチューニングが空間と感情の対応づけに与える効果）作成報告

作成日: 2026-12-23  
作業場所: 職場 Mac mini、Dropbox 上の分析フォルダ  
追加学習・追加推論: なし（保存済みの分析表のみ使用）  
既存ファイルの変更: なし（`phase2b/analysis/experimental/` と `phase2b/figures/` の全185ファイルについて、作業前後のハッシュが同一であることを確認した）

## 1. 対象

| 項目 | 内容 |
|---|---|
| 本文図の seed | Phase 2B 確認用 s2–s5 |
| 補足図の seed | 探索段階の s1 を白抜きの点で追加。平均・SD・CI・検定は s2–s5 のまま |
| チェックポイント | iteration 1500 |
| WAT 基準 | 緩和基準（relaxed）、全有効試行（all_valid） |
| Baseline | 共有 Baseline（iteration 0）。各参照値を点線1本で示し、4 seed の観測値としては描いていない |
| 推測統計の単位 | 学習 seed（n = 4）。試行は seed 内で平均してから比較している |

入力表（いずれも `phase2b/analysis/experimental/`）:

- `wat_words.csv`（Panel A。`axis == y`、`criterion == relaxed`、Joy / Surprise / Sadness）
- `primary_metrics_it1500.csv`（Panel B。`dataset == all_valid`）
- `differences_confirmatory_s2_s5.csv`（Panel C の seed 別対応差）
- `tests_confirmatory_s2_s5.csv`（Panel C の平均差、未補正95% CI、Holm 補正後 p）
- `primary_differences.csv`（補足図の s1 の対応差のみ）

参考にした既存図: `phase2b/figures/main/emotion_y_it1500`、`contrasts_confirmatory_it1500`（変更していない）

## 2. 図の設計

- 条件の順序、4グループの配置、配色（Okabe–Ito）、フォント（DejaVu Sans）、seed の描き方は Figure 1・2 と同じにした。
- **Panel A**: Joy、Surprise、Sadness を3段に分け、縦軸範囲を −6〜6 に統一した。各段に、その感情語の Baseline を点線で示した。
- **Panel B**: Joy − Sadness の y 座標差（主指標）。Baseline 9.47 を点線で示した。縦軸は 0〜12。
- **Panel C**: 主要4対比の横向きフォレストプロット。色付きの点が seed ごとの対応差、黒の菱形と太線が平均差と未補正95% CI。差 0 に灰色の縦線を引いた。右側に平均差、95% CI、Holm 補正後 p を数値で示した。
- **SD と CI の区別**: Panel A・B は「横棒＋キャップ付きのひげ」で平均 ± SD を示した。Panel C は「菱形＋キャップなしの太線」で平均差と95% CI を示した。凡例でも分けている。
- 有意差のアスタリスクは使っていない。p 値は Holm 補正後の値を小数第3位まで示した。
- 統合図は 7.4 × 約12.9 インチで、1ページ全体に載せることを想定している。縮小すると文字が小さくなるため、各パネルの単独版も保存した。PNG は 600 dpi。
- 1ページに収めるコンパクト版（約 7.5 × 9.7 インチ、余白込みの書き出し寸法）も別に保存した（第2.1節）。

### 2.1 2回目の修正（ラベル間隔とコンパクト版）

- **横軸ラベルの接触**: Panel A・B で `SM reduced` と `Shuffled reduced` のラベルが接していた。4グループの幅比を 2.35 : 2.35 : 1.45 : 1.45 に変え、2条件グループの目盛り位置を左右に 0.03 ずつ外へずらし、横軸ラベルを 11.5 pt にした。点の位置（seed のずらし幅、平均 ± SD の位置）は変えていない。
- **グループ見出しの接触**: 幅比を変えると `Control A (4 dimensions)` と `Control B (4 dimensions)` の見出しが接したため、グループ間の余白を一律ではなく、Control A と Control B のあいだだけ広げた。
- **コンパクト版**: 幅 7.4 インチ、高さ約 9.7 インチ（書き出し時の余白を含む）。文字サイズは本版と同じで、Panel A の各段を低くし、パネル間の余白を詰めた。Panel A の横軸ラベルは Panel B と同じなので、Panel A では省いて Panel B の下にだけ表示した。縦軸の目盛りは Panel A を −6 / 0 / 6、Panel B を 0 / 4 / 8 / 12 にした。表示する情報（seed の点、平均 ± SD、Baseline、対比の数値と Holm 補正後 p）は削っていない。目標の約 9 インチより 0.7 インチ高いが、これ以上詰めると Panel C の数値の行どうしが接するため、この高さにとどめた。
- **補足図の凡例**: s1 を加えた版で凡例が1行に収まらず図幅が 9 インチに広がっていたため、凡例を3行に分け、幅 7.6 インチに収めた。
- 数値・統計・seed の扱いは変えていない。再出力後も再計算照合 109/109、監査照合 44/44 で一致し、作図用 CSV のハッシュも変わっていない。

## 3. 図に使った数値（s2–s5、iteration 1500、緩和基準・全有効試行）

### Panel A: 平均 y 座標（平均 (SD)）

| 条件 | Joy | Surprise | Sadness |
|---|---|---|---|
| SM reduced | 4.90 (0.32) | 3.82 (0.45) | −3.60 (0.40) |
| Shuffled reduced | 3.91 (0.81) | 2.80 (0.51) | −3.11 (0.70) |
| SM full | 4.42 (0.17) | 3.10 (0.35) | −3.36 (0.65) |
| Shuffled full | 2.88 (0.48) | 1.89 (0.28) | −1.47 (0.34) |
| Control A | 4.20 (0.16) | 3.32 (0.23) | −3.30 (0.77) |
| Control B | 5.08 (0.16) | 4.74 (0.07) | −4.72 (0.55) |
| Baseline（参照線） | 4.68 | 4.50 | −4.78 |

### Panel B: Joy − Sadness の y 座標差

| 条件 | 平均 (SD) | seed あたりの有効試行数 |
|---|---|---|
| SM reduced | 8.49 (0.24) | 113–118 |
| Shuffled reduced | 7.03 (1.46) | 114–119 |
| SM full | 7.78 (0.79) | 117–120 |
| Shuffled full | 4.35 (0.78) | 117–120 |
| Control A | 7.50 (0.84) | 120 |
| Control B | 9.80 (0.64) | 118–120 |
| Baseline（参照線） | 9.47 | 120 |

### Panel C: 主要4対比（対応のある t、df = 3、Holm は4対比で補正）

| 対比 | 平均差 | 未補正95% CI | t | Holm 補正後 p | dz |
|---|---:|---|---:|---:|---:|
| SM reduced − Shuffled reduced | 1.47 | [−1.03, 3.96] | 1.87 | .159 | 0.93 |
| SM reduced − Control A | 0.99 | [−0.19, 2.17] | 2.66 | .152 | 1.33 |
| SM reduced − Control B | −1.31 | [−2.10, −0.51] | −5.23 | .041 | −2.62 |
| SM full − Shuffled full | 3.43 | [2.16, 4.69] | 8.64 | .013 | 4.32 |

## 4. 数値の照合

1. **監査値との照合**（`tables/figure3_manuscript_audit_check.csv`）: **44/44 項目が一致**（許容誤差 1e-9）。
   - `results_audit.csv` R21（Baseline 9.4667）
   - R22（6条件の Joy − Sadness の平均と SD）
   - R23（主要4対比の平均差、95% CI の上下限、Holm 補正後 p、t、dz）
   - R24（Baseline の Joy / Surprise / Sadness の y）
   - R25（Shuffled full と SM reduced の Joy / Sadness の y）
2. **入力表どうしの再計算照合**（`tables/figure3_recompute_check.csv`）: **109/109 項目が一致**。
   - seed ごとの主指標が、`wat_words.csv` の Joy y − Sadness y、および有効試行数と一致すること
   - 対応差が、主指標の条件間の差と一致すること
   - 対応差から計算し直した平均、SD、t、未補正 p、95% CI、dz、Holm 補正後 p が `tests_confirmatory_s2_s5.csv` と一致すること

## 5. 注意点

- Panel C の CI は未補正であり、Holm 補正は p 値にだけ適用されている。CI が 0 を含むかどうかと Holm 補正後 p の判定は、必ずしも対応しない。SM reduced − Control A は、未補正 CI が 0 をわずかに含み、Holm 補正後 p は .152 である。
- SM reduced − Shuffled reduced は4 seed すべてで正だが、s2 の差（3.77）が大きく、CI は 0 を含む。
- Baseline は iteration 0 の共有評価であり、表では seed ごとに同じ値が複製されている。スクリプト内で複製値が一致することを確認し、1値だけを参照線に使った。
- 補足図の s1 は表示のみで、平均・SD・CI・検定には含めていない。

## 6. 凡例案（英語）

> **Figure 3.** Effects of fine-tuning on spatial–emotion mappings. Word-association task (WAT) responses at the final checkpoint (iteration 1500), relaxed criterion, all valid trials, for the four confirmatory training seeds (s2–s5). (A) Mean y coordinate of Joy, Surprise, and Sadness. (B) Vertical separation between Joy and Sadness (Joy y − Sadness y), the primary outcome. In (A) and (B), coloured points are individual seeds, black horizontal bars and whiskers show the mean ± SD across seeds, and dotted lines show the Baseline model with no fine-tuning, evaluated once. (C) Planned contrasts in Joy − Sadness separation. Coloured points are paired differences for each seed; black diamonds and horizontal lines show the mean difference and its uncorrected 95% confidence interval. Values on the right give the mean difference, 95% CI, and Holm-corrected p value (paired t test across seeds, df = 3; Holm correction across the four contrasts). The vertical line marks zero difference.

## 7. 成果物

```text
manuscript_figures/figure3_spatial_emotion_mapping/
  scripts/make_figure3.py
  figures/figure3_spatial_emotion_mapping.{pdf,svg,png}           本文用統合図（s2–s5）
  figures/figure3_spatial_emotion_mapping_with_s1.{pdf,svg,png}   補足用統合図（s1 を追加）
  figures/figure3_spatial_emotion_mapping_compact.{pdf,svg,png}   1ページ用コンパクト版（s2–s5）
  figures/figure3_spatial_emotion_mapping_compact_with_s1.{pdf,svg,png}  コンパクト版の補足用
  figures/figure3_panelA_emotion_y.{pdf,svg,png}                  Panel A 単独
  figures/figure3_panelB_joy_sadness.{pdf,svg,png}                Panel B 単独
  figures/figure3_panelC_contrasts.{pdf,svg,png}                  Panel C 単独
  tables/figure3_panelA_emotion_y_seed.csv                        Panel A の seed 別値（s1 を含む）
  tables/figure3_panelA_emotion_y_summary.csv                     Panel A の平均・SD と Baseline
  tables/figure3_panelA_baseline.csv
  tables/figure3_panelB_joy_sadness_seed.csv
  tables/figure3_panelB_joy_sadness_summary.csv
  tables/figure3_panelC_paired_differences.csv                    seed 別対応差（s1 は補足図のみ）
  tables/figure3_panelC_contrast_tests.csv                        平均差、CI、t、p、Holm p、dz
  tables/figure3_manuscript_audit_check.csv                       監査値との照合（44/44）
  tables/figure3_recompute_check.csv                              再計算照合（109/109）
  report_ja.md
```

## 8. 再現方法

```bash
cd B_analysis/gemma-lora-analysis/manuscript_figures/figure3_spatial_emotion_mapping
[LOCAL_PATH] scripts/make_figure3.py
```

照合で不一致が1件でもあると終了コード 1 で停止する。書き込み先は本ディレクトリだけである。
