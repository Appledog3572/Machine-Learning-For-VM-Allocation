# C：ML 預測（ml_prediction）

用每台 VM **前 12 格（1 小時）**的 CPU 使用率，預測**下一格**的 CPU 需求（MIPS），交給 D 的 `load-ml` 放置策略使用。完整的設計、實驗與結果見 [`TECHNICAL.md`](TECHNICAL.md)：通用模型在第 15 節，**最終方法（ML×1 放置 + 主機 ML 遷移）在第 18 節**。

## 最終方法：ML×1 放置 + 主機 ML 遷移（TECHNICAL.md 第 18 節）

比較四種方法（CloudSim，480 個測試情境 = 3 組測試資料 × 8 種負載型別 × 20 個）：

| 方法 | 高負載率 test1 / test2 / test3 | 每個情境遷移次數 | 拒絕率 |
|---|---|---|---|
| **ML×1 + 主機 ML** | **0.1030 / 0.1122 / 0.0815%** | 1.01 | 2.09% |
| ML×1 + 等超載再遷移 | 0.1234 / 0.1375 / 0.1080% | 0.78 | 2.09% |
| ML×1 不遷移 | 0.2370 / 0.2923 / 0.2161% | 0 | 2.05% |
| 傳統作法（上一格放置 + 等超載再遷移） | 0.2404 / 0.2727 / 0.2277% | 1.68 | 1.78% |

- **ML×1 放置**：用 ML 預測的 VM 一小時峰值（`models/universal_peak1h_d012.joblib`）套 D 的 85% 規則，不乘安全係數。
- **主機 ML**：隨機森林（`models/host_ml_best.joblib`）預測主機這一格超載的機率，> 0.2 就先搬一台 VM；**等超載再遷移** = 主機上一格 > 85% 才搬。
- Python 模擬器是 `host_ml.py`；CloudSim 版在 [`../sim_migration/`](../sim_migration/README_migration.md)，兩者每一次遷移都相同。圖在 `../sim_migration/figures/`。

## 給 D：產生預測檔

```bash
cd ml_prediction
python predict_universal.py --data "../B_VM測資/data/azure_v2_5vm" --out pred.csv --check
```

- 輸入：B 格式資料夾（`hosts.csv`、`vms.csv`、`workload.csv`，每台 VM 有 12 格到達前歷史）。
- 輸出：`vm_id,target_time_slot,predicted_cpu_mips`，涵蓋每台 VM 的 `[start_slot, end_slot)`，可直接給 `run.ps1 -Policy load-ml -Predictions pred.csv`。
- `--check` 會另外印出與「沿用上一格」的 MAE 比較。
- 每一格只用 t−12 … t−1，**不需要知道 VM 是哪一類負載**。

## 推薦模型：通用模型 v2（`models/universal_v2.joblib`）

一個隨機森林負責所有負載，預測「下一格的變化量」。訓練資料是 Azure V2 真實資料加上 B 產生器的合成負載，測試資料完全沒有參與訓練。

| 負載（圖用測資） | 上一格 MAE | 通用模型 MAE | 改善 | 同學的改善 |
|---|---|---|---|---|
| Azure | 12.6 | 8.8 | +29.9% | +15.2% |
| Periodic | 201.3 | 15.9 | +92.1% | +30.0% |
| Steady | 51.0 | 38.8 | +23.9% | +8.3% |
| Stress-Ramp | 14.7 | 7.5 | +48.7% | −5.1% |
| Stress-Sudden | 14.8 | 10.1 | +31.5% | −0.1% |

CloudSim 高負載比例：Stress-Ramp 只有通用模型降到 0，其餘負載各策略相同（詳見 TECHNICAL.md 15.4）。

已知限制：遇到訓練時完全沒看過的負載型態，表現大多只接近「沿用上一格」（留一類測試，TECHNICAL.md 15.3）。

放置效果的整體結論（第 16、17 節）：預測準確度明顯勝過上一格，但在「只做初始放置」的規則下，只有負載有前兆時才轉成更好的放置；一般負載下與 first-fit、best-fit 相近。加入遷移後完美預測仍有很大空間，只看過去一小時的模型取不到。Alelyani 的省電效果來自集中放置，其分類器的作用是降低超載；與我們的一小時最高值預測合併時超載最少。

## 資料夾內容

| 路徑 | 內容 |
|---|---|
| `predict_universal.py` | 用通用模型產生預測檔（給 D） |
| `univ.py` | 訓練通用模型：多種子資料、特徵比較、線上選擇、留一類測試 |
| `cml_common.py`、`train.py`、`predict.py`、`check_predictions.py`、`analyze.py`、`plots.py` | 36 格版本（第 1–13 節） |
| `cml12.py`、`train12_azure.py`、`train12_stress.py`、`team_predict.py` | 12 格版本（第 14 節） |
| `make_team_comparison.py`、`plot_team_comparison.py` | 與同學 multiscale 的全組比較 → `c_compare/` |
| `make_chart_predictions.py`、`make_rf_comparison.py`、`plot_charts.py`、`plot_rf.py`、`plot_univ.py` | 同學三張圖格式的比較 → `c_charts/` |
| `make_azure_subset.py` | 下載並抽取 Azure V2 子集 |
| `univ_peak.py` | 「一小時最高值」通用模型（TECHNICAL.md 第 16 節） |
| `sim_py.py`、`mig_py.py` | 放置規則的 Python 複本（與 CloudSim 逐筆一致）；可開啟遷移的版本 |
| `make_pressure_cases.py`、`placement_study.py`、`plot_placement_study.py` | 加壓測資、上限分析、取捨曲線、遷移實驗 → `placement_study/` |
| `make_type_scenarios.py` | 8 種負載型別的情境產生器（主機 ML 訓練與四種方法的測試共用，第 18 節） |
| `train_peak_clean.py` | 重訓 VM 一小時峰值模型，Azure 只用第 0–2 天 → `models/universal_peak1h_d012.joblib` |
| `host_ml.py` | 主機 ML（收集特徵、訓練 4 種模型、選模型）與 Python 遷移模擬器 `run()`；`test` 跑四種方法 |
| `cloudsim_migration_ref.py` | 產生 `../sim_migration/` 的對照資料：匯出隨機森林、測試情境與 ML 預測、四種方法的 Python 結果與每次遷移 |
| `alelyani_repro/` | Alelyani (2026) 改編重現：分類器、整合模擬（耗電、SLA）、消融實驗（第 17 節） |
| `c_charts/`、`c_compare/` | 預測檔、MAE、模擬摘要（`sim_summary.csv`）與圖 |
| `outputs/`、`outputs12/`、`outputs_ablation_*/` | 各次訓練的調參紀錄與結果（不含大檔） |
| `logs/` | 訓練過程紀錄 |
| `b_azure_ids.txt` | B 測資用到的 Azure VM ID，訓練時排除，避免偷看測資 |
| `../run_compare.ps1` | 把每組測資 × 每種放置策略送進 CloudSim，例如 `-Base ml_prediction\c_charts` |

## 沒有放進 git 的檔案

| 檔案 | 大小 | 重建方式 |
|---|---|---|
| `azure_subset/`（Azure 500 台 × 7 天） | 70 MB | `python make_azure_subset.py`（見 TECHNICAL.md 第 2 節） |
| `outputs/model.joblib` 等 36 格版本的大檔 | 100 MB | `python train.py ...`（第 10 節） |
| `outputs12/models/`（12 格 Azure、stress 模型） | 每個約 250 MB | `python train12_azure.py ...`、`train12_stress.py ...`（第 14.6 節） |
| `c_charts/sim/`、`c_compare/sim/` | — | `run_compare.ps1` |
| `placement_study/types/`（8 種型別的情境） | 52 MB | `python make_type_scenarios.py ...`（第 18.6 節） |
| `placement_study/host_ml_*.npz`（主機 ML 的特徵） | 約 85 MB | `python host_ml.py collect ...` |
| `models/host_ml_candidates/`（4 種候選模型） | — | `python host_ml.py train` |

環境：Python 3.13，scikit-learn 1.9.1、numpy 2.5.3、pandas、joblib 1.6.0、matplotlib。載入 `.joblib` 模型需要相同版本的 scikit-learn。
