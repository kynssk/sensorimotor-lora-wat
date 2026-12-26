# Figure 5（学習経過に伴う空間–感情マッピングの推移）作成報告

作成日: 2026-12-24  
作業場所: 自宅 Mac、Dropbox 上の分析フォルダ  
実行環境: `/tmp/fig56_venv`（`env/requirements-freeze.txt` と同一版: pandas 3.1.1、matplotlib 3.11.2、numpy 2.5.4、scipy 1.18.1）  
追加学習・追加推論: なし（保存済みの分析表のみ使用）  
既存ファイルの変更: なし

## 1. 対象と仕様

| 項目 | 内容 |
|---|---|
| 入力データ | `phase2b/analysis/experimental/wat_learning_curves.csv`（参照元既存図: `phase2b/figures/main/curve_JoySad_y`） |
| 指標（縦軸） | Joy − Sadness の y 座標差（WAT 緩和基準 `relaxed`） |
| 横軸 | Training iterations（実際に WAT が実施された 200, 500, 1000, 1500 のみ） |
| 条件 | 全6学習条件。Figure 1–4 と同じ順序・グループ分け（4次元 SM 対、11次元 SM 対、Control A / B） |
| 本文図の seed | 確認用4 seed（s2–s5）。個別シードの折れ線（色分け）＋平均（黒太線）＋±1 SD（半透明帯） |
| 補足図の seed | 探索用 s1 を白抜き丸・黒破線で追加。平均線および ±1 SD 帯は s2–s5 のまま |
| Baseline | 共有 Baseline（iteration 0、9.4667）を水平点線で表示。独立した4 seed の観測値とは扱っていない |
| 統計的検定 | チェックポイント間の非独立性を考慮し、新たな統計的検定は実施していない |

## 2. 成果物一覧

- 図（PDF / SVG / PNG 600 dpi）:
  - 本文用: `figures/figure5_learning_curves.{pdf,svg,png}`
  - 補足用（s1 追加）: `figures/figure5_learning_curves_with_s1.{pdf,svg,png}`
- 作図スクリプト: `scripts/make_figure5.py`
- 作図用 CSV・照合記録（`tables/`）:
  - `figure5_seed_values.csv`
  - `figure5_baseline.csv`
  - `figure5_condition_summary.csv`（s2–s5 平均・SD・最小・最大）
  - `figure5_condition_summary_s1_s5_not_plotted.csv`（参考用、図には不使用）
  - `figure5_plot_values.csv` / `figure5_plot_values_with_s1.csv`
  - `figure5_recompute_check.csv`（`trials.csv` からの再計算照合）
  - `figure5_manuscript_audit_check.csv`（`manuscript_audit/results_audit.csv` 照合）

## 3. 数値照合の結果

- **試行表からの再計算照合**: `phase2b/analysis/{s2..s5}/wat/trials.csv` および `phase2a/analysis/s1/wat/trials.csv` から全チェックポイント・全条件・Baseline の `n_valid` と `JoySad_y` を再計算し、`wat_learning_curves.csv` と **250/250 項目で完全一致**（許容誤差 `1e-12`）。
- **監査数値との照合**: `manuscript_audit/results_audit.csv` の学習量・推移に関する 14 項目（R36, R36-500, R36-1000, R36-1500, R37, R38, R39, R40, R41, R42, R43-200, R43, R43-1000, R43-1500）すべてで **14/14 一致**。
- **視覚確認**: 出力 PNG（本文用・補足用）を目視確認し、軸ラベル・グループ見出し・凡例に接触や文字重複がないことを確認した。

## 4. 英語 Figure caption 案

**Figure 5. Changes in vertical spatial–emotion mapping across fine-tuning iterations.**  
Vertical y-coordinate difference between Joy and Sadness (`Joy − Sadness`) in the word allocation task (relaxed validity criterion) across evaluated checkpoints (iterations 200, 500, 1000, and 1500) for all six fine-tuning conditions, grouped by training condition as in Figures 1–4. Colored lines and circles show individual confirmatory training runs (seeds s2–s5); thick black lines and shaded bands indicate the mean and ±1 SD across seeds s2–s5. The horizontal dotted line indicates the shared baseline model without fine-tuning (iteration 0; Joy − Sadness = 9.47). No statistical tests were conducted across checkpoints because evaluations across training iterations are not independent. *(Supplementary version with s1: Open circles connected by dashed black lines show the exploratory seed s1; mean lines and ±1 SD bands remain computed over seeds s2–s5.)*
