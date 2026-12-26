# Figure 6（指示追従性能および WAT 有効回答率）作成報告

作成日: 2026-12-24  
作業場所: 自宅 Mac、Dropbox 上の分析フォルダ  
実行環境: `/tmp/fig56_venv`（`env/requirements-freeze.txt` と同一版: pandas 3.1.1、matplotlib 3.11.2、numpy 2.5.4、scipy 1.18.1）  
追加学習・追加推論: なし（保存済みの分析表のみ使用）  
既存ファイルの変更: なし

## 1. 対象と仕様

| 項目 | 内容 |
|---|---|
| 入力データ（Panel A） | `phase2b/analysis/{s2..s5}/if/summary.csv`、`phase2a/analysis/s1/if/summary.csv`（`type == "all"`, `iteration == 1500`; 参照元既存図: `if_accuracy_it1500`） |
| 入力データ（Panel B） | `phase2b/analysis/experimental/wat_validity.csv`（`iteration == 1500`; 参照元既存図: `wat_validity_it1500`） |
| Panel A | 指示追従正答率（Relaxed / Strict、80項目） |
| Panel B | WAT 有効回答率（Relaxed / Strict、120試行）。中間基準（Normal）を含む3基準（Relaxed / Normal / Strict）の比較は補足図として別途作成 |
| 縦軸 | 全パネルで 0–100% に統一（100% 付近の点やエラーバーが見切れないよう描画範囲は −5%〜106%） |
| 条件 | 全6学習条件。Figure 1–4 と同じ順序・グループ分け・配色・フォント |
| 本文図の seed | 確認用4 seed（s2–s5）の個別値および平均 ± SD。有効回答率が極端に低い seed（例: s4 SM reduced 厳密 2/120 = 1.7%）も除外せずに表示 |
| 補足図の seed | 探索用 s1 を白抜き丸で追加。平均および SD は s2–s5 のまま |
| Baseline | 各指標に対応する共有 Baseline（iteration 0）の実測値を水平点線で表示（IF Relaxed 96.25%、IF Strict 92.50%、WAT Relaxed 100.0%、WAT Normal 100.0%、WAT Strict 98.33%） |
| 統計的検定 | 新たな統計的検定は実施していない |

## 2. 成果物一覧

- 図（PDF / SVG / PNG 600 dpi）:
  - 本文用: `figures/figure6_instruction_following.{pdf,svg,png}`
  - 補足用（s1 追加）: `figures/figure6_instruction_following_with_s1.{pdf,svg,png}`
  - 補足用（WAT 3基準: Relaxed / Normal / Strict）: `figures/figure6_supplement_wat_validity_three_criteria.{pdf,svg,png}`
  - 補足用（WAT 3基準・s1 追加）: `figures/figure6_supplement_wat_validity_three_criteria_with_s1.{pdf,svg,png}`
- 作図スクリプト: `scripts/make_figure6.py`
- 作図用 CSV・照合記録（`tables/`）:
  - `figure6_seed_values.csv`
  - `figure6_baseline.csv`
  - `figure6_condition_summary.csv`（s2–s5 平均・SD・最小・最大）
  - `figure6_condition_summary_s1_s5_not_plotted.csv`（参考用、図には不使用）
  - `figure6_recompute_check.csv`（IF `items.csv` および WAT `trials.csv` からの再計算照合）
  - `figure6_manuscript_audit_check.csv`（`manuscript_audit/results_audit.csv` 照合）

## 3. 数値照合の結果

- **元テーブルからの再計算照合**: IF の `items.csv`（s1–s5 および Baseline）と WAT の `trials.csv`（s1–s5 および Baseline）から再計算し、集計表と **167/167 項目で完全一致**（許容誤差 `1e-12`）。
- **監査数値との照合**: `manuscript_audit/results_audit.csv` の 16 項目（R44, R45, R46 の6条件×緩和/厳密, R49, R50）すべてで **16/16 一致**（許容誤差 `1e-9`）。
  - R44（IF Baseline 緩和）: 96.25%（原稿 96.3%）
  - R45（IF Baseline 厳密）: 92.50%（原稿 92.5%）
  - R49（WAT 緩和 最小有効回答率、全 seed・全学習条件）: 112/120 = 93.33%
  - R50（WAT s4 SM reduced 厳密）: 2/120 = 1.67%（図に除外せず表示）
- **視覚確認**: 出力 PNG（本文用・s1 補足用・WAT 3基準補足用）を目視確認し、軸ラベル・グループ見出し・凡例に接触や文字重複がないこと、および指示追従正答率と WAT 有効回答率が明確に区別されていることを確認した。

## 4. 英語 Figure caption 案

**Figure 6. Instruction-following accuracy and word allocation task (WAT) valid response rates at iteration 1500.**  
**(A)** Instruction-following accuracy across 80 evaluation items under the relaxed (top) and strict (bottom) scoring criteria. **(B)** Valid response rates across 120 trials in the word allocation task under the relaxed (top) and strict (bottom) validity criteria. All six fine-tuning conditions are shown in the same order and grouping as Figures 1–4, with all y-axes unified to 0–100%. Colored circles represent individual confirmatory runs (seeds s2–s5), and horizontal bars with error bars show the mean ±1 SD across seeds s2–s5. Runs with extremely low strict validity (e.g., seed s4 in SM reduced: 2/120 = 1.7%) are retained without exclusion. Horizontal dotted lines indicate the shared baseline model without fine-tuning (iteration 0; instruction-following: 96.3% relaxed, 92.5% strict; WAT: 100.0% relaxed, 98.3% strict). No statistical tests were performed. *(Supplementary version with s1: Open circles show the exploratory seed s1; mean ±1 SD remain computed over seeds s2–s5. Supplementary WAT three-criteria figure additionally includes the intermediate normal validity criterion.)*
