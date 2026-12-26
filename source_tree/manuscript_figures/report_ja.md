# 論文用図（Figure 1–4）の作業報告

作成日: 2026-12-23  
作業場所: 職場 Mac mini  
追加学習・追加推論: なし  
既存の実験データ・分析結果・Phase 2B の既存図: 変更なし

## 1. 引き継いだ Figure 1 の保存場所

自宅 Mac で作成された Figure 1 は、作業開始時点で次の場所にあり、いずれもローカルで読めた。

| 種類 | パス |
|---|---|
| 作図スクリプト | `manuscript_figures/figure1_learning_generalization/scripts/make_figure1.py` |
| 作図用 CSV | `manuscript_figures/figure1_learning_generalization/tables/figure1_plot_values.csv` ほか |
| 報告書 | `manuscript_figures/figure1_learning_generalization/report_ja.md` |
| 図ファイル | `manuscript_figures/figure1_learning_generalization/figures/figure1_learning_generalization.{pdf,svg,png}` |

Dropbox アプリは起動しており、上記ファイル、Figure 2 の入力表 `phase2b/analysis/experimental/rating_old_new_sm11_test.csv`、既存図 `phase2b/figures/main/rating_unsel7_it1500.{pdf,svg,png}` は、オンライン専用のプレースホルダではなくローカル実体として利用できた。必要なファイルでローカル利用できないものはなかった。

## 2. Figure 1 の修正

凡例の `Baseline (untrained model)` を `Baseline (no fine-tuning)` に変更し、図を再出力した。デザインと数値は変更していない。作図用 CSV 5 ファイルのハッシュは再出力の前後で同一だった。再計算照合は 168/168、監査照合は 41/41 で一致した。

## 3. Figure 2 の作成

既存図 `rating_unsel7_it1500` をベースに、論文用 Figure 2 を作成した。

- Panel A: Unified rating prompt
- Panel B: Original rating prompt
- 縦軸は、SM reduced の学習対象に含まれなかった7次元の平均 Pearson r
- 6条件すべてを表示し、提示順序・配色・フォント・seed と平均 ± SD の描き方を Figure 1 に合わせた
- 両パネルの縦軸範囲を統一した
- 各パネルに、未選択7次元の Baseline 平均相関を点線で示した
- Baseline は独立した4 seed としては描いていない
- 有意差のアスタリスクは付けていない
- 本文用は s2–s5、補足用は s1 を追加した図を別保存した

監査指定値との一致（未選択7次元、小数第4位）:

| プロンプト | Baseline | SM reduced | Shuffled reduced |
|---|---:|---:|---:|
| 統一 | 0.1401 | 0.2448 | 0.1932 |
| 従来 | 0.4189 | 0.4383 | 0.4052 |

11次元全体の Baseline（統一 0.1229、従来 0.3991）は参照線に使っていない。詳細は `figure2_transfer_unselected/report_ja.md` にある。

## 4. 成果物の保存場所

論文用ディレクトリ `manuscript_figures/` にまとめた。

```text
manuscript_figures/
  report_ja.md                                          本報告
  figure1_learning_generalization/                      修正済み Figure 1
  figure2_transfer_unselected/                          Figure 2（本文用・補足用）
  figure3_spatial_emotion_mapping/                      Figure 3（統合図、コンパクト版、各パネル単独、補足用）
  figure4_surprise_relative_position/                   Figure 4（本文用・補足用）
```

Figure 3 の詳細は `figure3_spatial_emotion_mapping/report_ja.md` にある。

Figure 2 の PDF / SVG / PNG（600 dpi）、作図スクリプト、作図用 CSV、日本語報告は `figure2_transfer_unselected/` にある。

## 5. Figure 3 の修正（2回目）

追加学習・追加推論、数値・統計・seed の扱いの変更はしていない。

- Panel A・B で接していた `SM reduced` と `Shuffled reduced` の横軸ラベルを離した。グループの幅比、2条件グループの目盛り位置、横軸ラベルの大きさ（11.5 pt）を調整した。
- 幅比の調整で `Control A` と `Control B` の見出しが接したため、この2グループのあいだの余白だけを広げた。
- 1ページ用のコンパクト版（7.4 インチ幅、高さ約 9.7 インチ）を追加した。目標の約 9 インチより 0.7 インチ高い。Panel C の数値の行が接しない範囲でこの高さにとどめた。文字サイズは本版と同じで、表示する情報は削っていない。Panel A の横軸ラベルは Panel B と共通なので、Panel B の下にだけ表示した。
- 従来の統合図と各パネルの単独版は残し、同じ修正を反映して再出力した。補足用（s1 入り）の凡例は3行に分け、図幅が広がらないようにした。
- 再計算照合 109/109、監査照合 44/44 で一致した。作図用 CSV のハッシュは変わっていない。

## 6. Figure 4 の作成

既存図 `phase2b/figures/main/surprise_Ry_it1500` をもとに、Surprise の相対的位置 R_y = (y_Surprise − y_Sadness) / (y_Joy − y_Sadness) の図を作成した。設定は iteration 1500、緩和基準、分母閾値 0.01。

- Panel A: seed ごとの平均座標から計算した R_y
- Panel B: seed ごとの trial 単位 R_y の中央値
- 6条件を Figure 1–3 と同じ順序・グループ・配色・フォントで表示した。本文用は s2–s5 と平均 ± SD、補足用は s1 を白抜きで追加した（平均・SD は s2–s5 のまま）。
- 両パネルの縦軸は −0.1〜1.3 に統一した。R_y を 0〜1 に切り詰めていない。
- 縦軸の目盛りを `Sadness 0`、`Joy 1` とし、0 と 1 に薄い灰色の線を引いた。
- Baseline は各パネルの実測値を点線で示した（A 0.98、B 0.76）。中点 R_y = 0.5 は一点鎖線で示した。中点は数学的な参照位置であり、ヒトの値や目標値としては扱っていない。
- 有意差の検定、アスタリスク、新しい対比は加えていない。

照合の結果:

- `trials.csv` からの再計算と `wat_relative.csv` の値は、175/175 項目で一致した。
- `results_audit.csv` R33（Baseline の平均座標 R_y 0.98）、R34（6条件の平均座標 R_y）、R35（6条件の trial 中央値 R_y）は、いずれも許容誤差 1e-9 で一致した。
- Phase 2B 最終報告 5.2節の2桁表示は、14項目中11項目が直接の四捨五入と一致した。残り3項目は平均座標 R_y の既知の丸め問題である。報告書と原稿の 0.85 / 0.97 / 0.78 は、直接丸めると 0.84 / 0.96 / 0.77 になる。これは `manuscript_audit` で「研究者判断が必要」とされている項目（R34）と同じで、新しい不一致ではない。図は正確値で描いている。
- 平均座標 R_y、trial 中央値 R_y、Surprise が厳密にあいだに入る試行の割合は、別の指標として扱った。最後の割合（R32。Baseline 0.533、学習後 0.397–0.523）は図に描かず、照合のみ行った（7/7 一致）。

詳細と英語の凡例案は `figure4_surprise_relative_position/report_ja.md` にある。

作業後、`phase2b/` の分析結果と図など242ファイル（`analysis/` の s2–s5 の WAT 試行表、`experimental/`、`figures/` を含む）、および Figure 3 の作図用 CSV 9ファイルについて、ハッシュが作業前と同一であることを確認した。

---

## 7. 研究者による確認・承認事項の記録（2026-12-24 引き継ぎ）

- Figure 1–4 は研究者による確認済みであり、追加修正は行わない。
- Figure 3 はコンパクト版（`figure3_spatial_emotion_mapping_compact`）を本文用の第一候補とする。
- Figure 4 は現行版を採用する。
- Figure 4 の平均座標 R_y の2桁丸め（`manuscript_audit` R34 の「研究者判断が必要」項目）については、元の精度から直接四捨五入した以下の値を原稿に採用することが確定した。

| 条件 | 採用値 |
|---|---:|
| Shuffled reduced | 0.84 |
| Control B | 0.96 |
| Shuffled full | 0.77 |

## 8. Figure 5・6 の作成（2026-12-24、自宅 Mac）

作業場所: 自宅 Mac、Dropbox 上の分析フォルダ  
実行環境: Dropbox 外の `/tmp/fig56_venv`（`env/requirements-freeze.txt` と同一版: pandas 3.1.1、matplotlib 3.11.2、numpy 2.5.4、scipy 1.18.1）  
追加学習・追加推論: なし  
既存ファイル（承認済み Figure 1–4、`phase2b/`、`phase2a/`、`manuscript_audit/`）の変更: なし

### Figure 5: Changes in spatial–emotion mapping across fine-tuning

- 保存先: `manuscript_figures/figure5_learning_curves/`
- 入力: `phase2b/analysis/experimental/wat_learning_curves.csv`（参照元既存図: `phase2b/figures/main/curve_JoySad_y`）
- 緩和基準の Joy − Sadness y 座標差を、実際に WAT が実施されたチェックポイント（200, 500, 1000, 1500）について全6学習条件（Figure 1–4 と同一の順序・グループ・配色・フォント）で表示した。
- 本文用は s2–s5 の個別学習曲線、平均線、±1 SD 半透明帯を表示し、Baseline（9.47）を水平点線で示した。s1 追加の補足版（平均・SD は s2–s5 のまま）も作成した。新たな統計的検定は実施していない。
- 照合結果: `trials.csv` からの再計算照合 250/250 一致、`results_audit.csv`（R36–R43 系）14/14 一致。

### Figure 6: Instruction-following performance and valid response rates

- 保存先: `manuscript_figures/figure6_instruction_following/`
- 入力: `phase2b/analysis/{s2..s5}/if/summary.csv`、`phase2a/analysis/s1/if/summary.csv`、`phase2b/analysis/experimental/wat_validity.csv`（参照元既存図: `if_accuracy_it1500`, `wat_validity_it1500`）
- iteration 1500 について、Panel A に指示追従正答率（Relaxed / Strict）、Panel B に WAT 有効回答率（Relaxed / Strict）を 0–100% 統一縦軸で表示した。中間基準（Normal）を含む WAT 3基準の比較図も補足用として別途作成した。
- 本文用は s2–s5 の個別値と平均 ± SD、各指標の Baseline 水平点線を表示し、極端に低いシード（s4 SM reduced 厳密 2/120 = 1.7% など）も除外せず表示した。s1 追加の補足版（平均・SD は s2–s5 のまま）も作成した。新たな統計的検定は実施していない。
- 照合結果: IF `items.csv`・WAT `trials.csv` からの再計算照合 167/167 一致、`results_audit.csv`（R44, R45, R46, R49, R50）16/16 一致。

