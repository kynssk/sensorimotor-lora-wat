# Figure 2（未選択の感覚運動次元への転移）作成報告

作成日: 2026-12-23  
作業場所: 職場 Mac mini、Dropbox 上の分析フォルダ  
追加学習・追加推論: なし（保存済みの `rating_old_new_sm11_test.csv` のみ使用）  
既存ファイルの変更: Phase 2B の実験データ・分析表・既存図は変更していない

## 1. 対象

| 項目 | 内容 |
|---|---|
| 本文図の seed | Phase 2B 確認用 s2–s5 |
| 補足図の seed | 探索段階の s1 を追加表示。平均 ± SD は本文図と同じく s2–s5 |
| チェックポイント | iteration 1500 |
| 評価語 | Test 200語 |
| 評定 | 共通11次元。Panel A は統一プロンプト（`new`）、Panel B は従来プロンプト（`old`） |
| 縦軸 | SM reduced の学習対象に含まれなかった7次元（Auditory, Haptic, Interoceptive, Olfactory, Foot_leg, Hand_arm, Mouth）の平均 Pearson r（`subset == unsel7`） |
| Baseline | 共有 Baseline（iteration 0）の未選択7次元の値。各パネルに点線1本。4 seed の観測値としては描いていない |

入力表: `phase2b/analysis/experimental/rating_old_new_sm11_test.csv`  
ベースにした既存図: `phase2b/figures/main/rating_unsel7_it1500`（既存図自体は変更していない）

未選択7次元の Baseline と、11次元全体の Baseline は別の値である。図に使ったのは未選択7次元の値だけである。

| プロンプト | 未選択7次元 Baseline（図に使用） | 11次元全体 Baseline（図には未使用） |
|---|---:|---:|
| 統一 | 0.1401 | 0.1229 |
| 従来 | 0.4189 | 0.3991 |

## 2. 図の設計

- 条件の提示順序、配色、フォント、個別 seed と平均 ± SD の描き方は Figure 1 に合わせた。
- 6条件すべてを、Figure 1 と同じ4グループ（SM reduced / Shuffled reduced、SM full / Shuffled full、Control A、Control B）で示した。グループ見出しの次元数は学習条件の区別であり、縦軸の次元数ではない。
- Panel A と Panel B の縦軸範囲は共通（−0.1〜0.6）。
- 有意差のアスタリスクは付けていない。
- 補足図では s1 を白抜きの点で示した。平均 ± SD は確認用4 seed のままである。
- PNG は 600 dpi。PDF / SVG も保存した。

## 3. 図に使った数値（s2–s5、Test、iteration 1500、未選択7次元）

| 条件 | 統一プロンプト r 平均 (SD) | 従来プロンプト r 平均 (SD) |
|---|---|---|
| SM reduced | 0.245 (0.046) | 0.438 (0.017) |
| Shuffled reduced | 0.193 (0.020) | 0.405 (0.014) |
| SM full | 0.542 (0.012) | 0.543 (0.008) |
| Shuffled full | 0.053 (0.068) | 0.290 (0.053) |
| Control A | 0.006 (0.019) | 0.335 (0.019) |
| Control B | 0.052 (0.047) | 0.309 (0.038) |
| Baseline（参照線） | 0.140 | 0.419 |

監査指定値との対応（小数第4位）:

| プロンプト | Baseline | SM reduced | Shuffled reduced |
|---|---:|---:|---:|
| 統一 | 0.1401 | 0.2448 | 0.1932 |
| 従来 | 0.4189 | 0.4383 | 0.4052 |

`tables/figure2_manuscript_audit_check.csv` で 17/17 項目が一致した。

## 4. 注意点

- 統一プロンプトでは、一部 seed で未選択次元の相関が未定義である。既存分析と同じく、定義できた次元の平均を使っている。s2–s5 では、Shuffled reduced は Auditory、Shuffled full は Olfactory が全 seed で未定義、SM reduced は s2 のみ Auditory が未定義だった。
- 従来プロンプトでは、未選択7次元の有効セル率が 1.0 ではない seed がある。相関は有効セルから計算された既存値をそのまま使った。
- s1 では、統一プロンプトの未選択7次元で Shuffled reduced（0.258）が SM reduced（0.250）を上回る。本文図の s2–s5 ではこの大小は逆である。
- グループ間で学習対象次元は異なるが、本図の縦軸はすべて同じ未選択7次元である。

## 5. 凡例案（英語）

> **Figure 2.** Transfer to sensorimotor dimensions that were not trained in SM reduced. Mean Pearson correlation on the 7 unselected dimensions for the 200 test words at iteration 1500. (A) Unified rating prompt. (B) Original rating prompt. All six training conditions are shown. Coloured points are the four confirmatory seeds (s2–s5); black bars and whiskers show the mean ± SD. The dotted line is the shared Baseline with no fine-tuning, evaluated once on the same 7 dimensions. The two panels use the same y-axis range. No significance asterisks are shown.

## 6. 成果物

```text
manuscript_figures/figure2_transfer_unselected/
  scripts/make_figure2.py
  figures/figure2_transfer_unselected.{pdf,svg,png}            本文用（s2–s5）
  figures/figure2_transfer_unselected_with_s1.{pdf,svg,png}    補足用（s1 を追加）
  tables/figure2_plot_values.csv
  tables/figure2_plot_values_with_s1.csv
  tables/figure2_condition_summary.csv
  tables/figure2_seed_metrics.csv
  tables/figure2_baseline_unsel7.csv
  tables/figure2_baseline_all11_not_plotted.csv
  tables/figure2_manuscript_audit_check.csv
  tables/figure2_condition_summary_s1_s5_not_plotted.csv
  report_ja.md
```

## 7. 再現方法

```bash
cd B_analysis/gemma-lora-analysis/manuscript_figures/figure2_transfer_unselected
[LOCAL_PATH] scripts/make_figure2.py
```

照合で不一致が1件でもあると終了コード 1 で停止する。書き込み先は本ディレクトリだけである。
