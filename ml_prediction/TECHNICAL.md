# C 部分技術文件：以歷史 CPU 用量預測下一時段需求

> 負責：君翰（C，ML 預測）｜交付對象：D（放置策略）、E（實驗整合）
> 本文件描述訓練框架的所有設計決定，讓任何人照著做都能重現同樣的結果。
> 每次實驗的實際設定與成績，自動記錄在 `outputs/run_info.json` 與 `experiment_log.csv`。

---

## 1. 任務定義

| 項目 | 內容 |
|---|---|
| 輸入 | 某台 VM 在目標時段 **之前** 的 CPU 使用率歷史 |
| 輸出 | 該 VM 在 **下一個時段** 的平均 CPU 使用率（%），再換算成 MIPS |
| 時段長度 | 5 分鐘（Azure trace 的取樣間隔），一天 = 288 格 |
| 預測距離 | 1 格（one-step-ahead） |
| 基準線 | 「沿用上一時段」：`pred[t] = actual[t-1]`（HackMD 指定） |
| 主要指標 | 測試集 MAE，依 VM 類型分開報告 |

**限制（HackMD 約定）：** 每筆預測只能使用目標時段之前的資料。第 8 節說明如何驗證。

---

## 2. 資料

### 2.1 來源
Microsoft **Azure Public Dataset V2**（2019 年，30 天，約 270 萬台 VM）。
- `vmtable`：每台 VM 的建立／刪除時間、核心數區間、記憶體區間、類別（Interactive / Delay-insensitive）
- `vm_cpu_readings`（195 個分片，依時間排序）：每 5 分鐘一筆 min / max / avg CPU 使用率

### 2.2 抽樣（`make_azure_subset.py`）
| 設定 | 值 | 理由 |
|---|---|---|
| 期間 | 前 7 天 | 夠看到多個日週期；切 4 / 1 / 2 天 |
| VM 篩選 | 整段 7 天都存活（建立時間 ≤ 300 秒、刪除時間 ≥ 7 天） | 要有連續的時間序列 |
| VM 數 | 隨機抽 500 台（seed = 42） | 分三類後每類仍有上百台 |
| 方式 | 串流下載、邊讀邊過濾 | 原始檔約 35 GB，不落地 |

輸出：`azure_subset/vms.csv`、`azure_subset/cpu_readings.csv`（欄位見檔頭說明）。

### 2.3 前處理（`cml_common.load_data`）
1. 依 `(vm_id, time_slot)` 排成矩陣（VM × 時段）。
2. 缺漏的時段：**往前補值**（沿用上一個有值的時段），只用過去的資料，不會洩漏。開頭若缺，用第一個有值的時段補。
3. 評估時，實際值缺漏的時段 **不計入** MAE（只用真實觀測值評分）。

### 2.4 MIPS 換算
`cpu_mips = 使用率% / 100 × 核心數 × MIPS_PER_CORE`
- 核心數取 `core_bucket`（資料集只給區間，取其代表值）。
- `MIPS_PER_CORE` 預設 **1000**，必須和 A / D 在 CloudSim Plus 裡設定的 VM MIPS 一致。可用 `train.py --mips-per-core` 修改，數值會存進模型檔，`predict.py` 自動沿用。

---

## 3. 資料切分

**依時間切分，不打亂**（打亂等於讓模型看到未來）：

| 時段（7 天資料） | 用途 |
|---|---|
| 第 1–4 天 | 訓練集：學參數 |
| 第 5 天 | 驗證集：比較模型、挑出最佳者 |
| 第 6–7 天 | 測試集：最後只用一次，算報告用的 MAE |

- 挑定模型後，用 **第 1–5 天** 重新訓練，再預測第 6–7 天。
- 第 1 天的前 289 格無法建完整特徵（需要「昨天同一時間」），不當作訓練樣本。
- 資料不足 6 天時（例如試跑），改用 60% / 15% / 25% 的比例切分，並關閉日週期特徵。

---

## 4. VM 分型（參考 Alelyani et al., 2026）

Alelyani 等人用 k-means 依資源使用特徵替 VM 貼標籤，再依類型決定放置方式。本專題沿用「先分型」的想法，分型結果當作預測模型的特徵，並用來分組報告 MAE。

| 步驟 | 內容 |
|---|---|
| 使用資料 | **只用測試期之前**（第 1–5 天）的使用率 |
| 特徵 | 變異係數 CV = std / mean（波動大小）<br>尖峰度 = (P99 − 中位數) / mean<br>週期性 = 與 288 格前（一天前）的自相關係數 |
| 方法 | 三個特徵（前兩個取 log1p）標準化後，k-means（k = 3，n_init = 20） |
| 命名 | 週期性最高的群 → `periodic`；其餘兩群中尖峰度較高者 → `bursty`；剩下 → `stable` |
| 輸出 | `outputs/vm_types.csv`（每台 VM 的類型與三個特徵值） |

與 Alelyani 的差異：他們分 CPU 密集型、記憶體密集型等「資源種類」；本專題只有 CPU，因此改分「時間行為」。

---

## 5. 特徵（`cml_common.build_features`）

對每台 VM、每個目標時段 `s`，**只使用 `s-1` 以前的資料**：

| 特徵 | 數量 | 需要的歷史 |
|---|---|---|
| `lag_1` … `lag_12`：前 1–12 格的平均使用率 | 12 | 1 小時 |
| `max_lag_1`：前一格的最大使用率 | 1 | 5 分鐘 |
| `diff_1`：前一格減前兩格 | 1 | 10 分鐘 |
| `slope_12`：最近 12 格的線性斜率 | 1 | 1 小時 |
| 最近 6 / 12 / 36 格的 mean、std、min、max | 12 | 3 小時 |
| `tod_sin`、`tod_cos`：目標時段是一天中的幾點（日曆資訊，不算洩漏） | 2 | 無 |
| `day_lag`：昨天同一時間；`day_lag_mean3`：昨天同時間前後 3 格平均；`day_lag_next` | 3 | 1 天 |
| `type_stable / periodic / bursty`：分型的 one-hot | 3 | 見第 4 節 |
| `cores`：核心數；`interactive`：是否為 Interactive 類別 | 2 | 無 |

合計 34 個特徵（關閉日週期特徵時為 31 個）。

**暖機需求：** 一台 VM 至少要有約 **1 天** 的歷史才能用完整模型；不用日週期特徵時只需 **3 小時**。實驗顯示拿掉日週期特徵後 MAE 幾乎不變（見 12.2）。分型則需要更長的觀察期（目前用 5 天）。

---

## 6. 模型、調參與挑選

### 6.1 三種模型與預設超參數
| 模型 | 預設超參數（調參時為第 0 組） |
|---|---|
| Ridge 線性迴歸 | 先標準化，alpha = 1.0 |
| 隨機森林 | 80 棵樹，min_samples_leaf = 20，max_features = 0.5，每棵樹抽 30% 樣本 |
| 梯度提升樹（HistGradientBoosting） | 300 回合，learning_rate = 0.08，max_leaf_nodes = 31，min_samples_leaf = 50，L2 = 1.0，不使用 early stopping（避免內部隨機切分） |

### 6.2 超參數搜尋（隨機搜尋）
| 模型 | 搜尋空間 | 正式實驗試的組數 |
|---|---|---|
| Ridge | alpha ∈ {0.01, 0.1, 1, 10, 100} | 5（全試） |
| 梯度提升樹 | 回合數 {200, 400, 600} × 學習率 {0.03, 0.05, 0.08, 0.12} × 葉子數 {15, 31, 63, 127} × 葉子最少樣本 {20, 50, 100, 200} × L2 {0, 0.1, 1, 10} | 20 |
| 隨機森林 | 葉子最少樣本 {5, 10, 20, 50} × max_features {0.3, 0.5, 0.8} × 抽樣比例 {0.2, 0.3, 0.5}（樹固定 80 棵） | 8 |

- 第 0 組永遠是預設值，其餘從搜尋空間不重複隨機抽，抽樣種子固定（`--seed`）。`--tune-*` 為 1 時只用預設值。
- 分型一律用「一天前」的自相關判斷週期性（資料夠長時），不受 `--no-daily` 影響，比較實驗時分型保持一致。
- 每一組都在 **訓練集（第 1–4 天）** 訓練、在 **驗證集（第 5 天）** 算 MAE；**測試集完全不參與調參**。
- 每個模型取驗證 MAE 最低的那組；三個模型再比一次，最低者為最佳模型，存成 `outputs/model.joblib`。
- 挑定後，用 **第 1–5 天** 依最佳超參數重新訓練，再預測測試集。
- 每一組的超參數、驗證 MAE、低估比例、訓練秒數都記在 `outputs/tuning_trials.csv`。

指令：
```bash
python train.py --tune-gbdt 20 --tune-rf 8 --tune-ridge 5 --tag tuned
```
不加 `--tune-*` 時只用預設值（每個模型 1 組）。

### 6.3 其他
- 隨機種子固定為 42。預測值限制在 [0, 100]%。
- 完整超參數（含 scikit-learn 預設值）每次都寫入 `run_info.json → hyperparams`。

## 7. 評估指標（`train.metrics`）

只在測試集、且實際值存在的樣本上計算：

| 指標 | 定義 | 用途 |
|---|---|---|
| `mae_pct` | mean(\|預測 − 實際\|)，單位：使用率百分點 | 主要指標 |
| `mae_mips` | 同上，換算成 MIPS | 對應 D 用的單位 |
| `p95_abs_err_pct` | 絕對誤差的第 95 百分位 | 看最差情況 |
| `under_rate` | 預測 < 實際 的比例 | **低估會讓主機實際超過 85%**，比高估危險 |
| `mean_under_pct` | 低估時平均低估多少 | 同上 |

除了「沿用上一時段」，還報告第二條基準線 **「昨天同一時間」**，用來判斷模型是否只是學到日週期。

---

## 8. 正確性檢查（`check_predictions.py`）

交給 D 之前必須全部通過：

1. **覆蓋率**：每台 VM × 每個目標時段剛好一筆，無重複，時段連續。
2. **數值**：無 NaN、無負值、不超過 VM 容量。
3. **時間對齊**：抽樣時段重新計算，與 CSV 一致。
4. **資料洩漏**：把目標時段 **之後（含）** 的資料全部換成亂數，重新預測；預測值必須完全不變。
   已驗證此檢查有效：故意把目標值放進特徵時，預測變化達 35 個百分點，檢查會失敗。

---

## 9. 輸出檔案

| 檔案 | 內容 |
|---|---|
| `outputs/predictions.csv` | **交給 D**。測試期每台 VM 每個時段一筆 |
| `outputs/mae_summary.csv` | 報告用寬表：列 = 方法，欄 = 各類型 MAE |
| `outputs/mae_table.csv`、`mae_by_type.csv` | 所有指標的完整版 |
| `outputs/validation_mae.csv` | 各模型最佳一組的驗證集成績（挑模型的依據） |
| `outputs/tuning_trials.csv` | 調參時每一組超參數的驗證成績 |
| `outputs/test_predictions_detail.csv` | 測試期所有方法的逐筆預測 |
| `outputs/vm_types.csv` | 每台 VM 的分型 |
| `outputs/mae_high_load.csv` | 高負載時段（實際 ≥ 50%、≥ 80%）的誤差與低估比例（`analyze.py`） |
| `outputs/vm_win_rate.csv` | 每台 VM 上模型 vs 基準線的 MAE（`analyze.py`） |
| `outputs/model.joblib` | 模型、特徵順序、分型、切分點、MIPS 換算值 |
| `outputs/run_info.json` | 本次設定、超參數、資料指紋、套件版本、耗時 |
| `experiment_log.csv` | **所有實驗** 的設定與成績，每次執行追加一列 |
| `outputs/figures/` | `mae_by_type.png`、`example_traces.png`、`tuning.png` |

### `predictions.csv` 欄位（與 D 的介面）

| 欄位 | 說明 |
|---|---|
| `vm_id` | 0–499，對應 `vms.csv` |
| `target_time_slot` | 目標時段（從資料起點算起，每格 5 分鐘） |
| `predicted_cpu_mips` | **模型預測值**（HackMD 約定欄位） |
| `baseline_cpu_mips` | 沿用上一時段的值，給 D 的對照策略用，確保兩邊用同一份資料 |
| `conservative_cpu_mips` | max(模型預測, 上一時段)：高負載時低估較少的保守版本（見第 13 節） |
| `actual_cpu_mips` | 實際值，**只供 E 事後分析，模擬時不可拿來做放置決策** |
| `vm_capacity_mips` | VM 容量 = 核心數 × MIPS_PER_CORE |
| `source` | `ml` = 模型預測；`fallback` = 最近 1 小時都沒有實際觀測，改用上一時段的值 |

---

## 10. 重現步驟

```bash
# 1. 取資料（在有網路的電腦上，約 35 GB 串流、輸出約 60 MB）
python make_azure_subset.py                    # 預設 7 天、500 台、seed 42

# 2. 調參、訓練與評估
python train.py --cpu azure_subset/cpu_readings.csv --vms azure_subset/vms.csv --out outputs --tag tuned \
                --tune-gbdt 20 --tune-rf 8 --tune-ridge 5

# 3. 產生給 D 的預測並檢查
python predict.py --model outputs/model.joblib --out outputs/predictions.csv
python check_predictions.py --model outputs/model.joblib --pred outputs/predictions.csv

# 4. 畫圖與補充分析
python plots.py --out outputs
python analyze.py --out outputs
```

比較實驗範例：
```bash
python train.py --out outputs_ablation_daily    --tag ablation_default_with_daily              # 預設超參數
python train.py --out outputs_ablation_no_daily --tag ablation_default_no_daily --no-daily  # 拿掉日週期特徵
python train.py --out outputs_seed7 --tag seed7 --seed 7            # 換隨機種子看穩定度
```
結果都會追加到 `experiment_log.csv`，可直接比較。

需要的套件：Python 3.10+、numpy、pandas、scikit-learn、joblib、matplotlib。

---

## 11. 已知限制

1. **新 VM 無法直接預測**：剛抵達的 VM 沒有歷史，模型需要約 1 天（或 3 小時）的資料。初始放置時，新 VM 本身建議用申請量估計，模型負責預測主機上 **已有** VM 的下一時段用量（需與 D 確認）。
2. **分型需要長期觀察**：目前用 5 天資料分型，實際系統中新 VM 要先觀察一段時間。
3. **只預測下一格（5 分鐘）**：若 D 的決策需要更長的預測距離，需另外訓練。
4. **核心數為區間值**：MIPS 換算是近似值。
5. **資料只有 CPU**：Azure V2 沒有記憶體使用量，無法做 Alelyani 式的「CPU 型 vs 記憶體型」分類。
6. **分型標籤在訓練期內含輕微未來資訊**：分型用第 1–5 天資料，因此訓練樣本（第 1–4 天）的分型標籤看過了它們之後的資料。這只影響訓練，**不影響測試結果**，因為測試期（第 6–7 天）完全在分型資料之後。

---

## 12. 結果摘要（正式實驗，2026-11-23）

**資料：** 500 台 VM × 7 天（2016 格），共 1,004,988 筆紀錄；有 1 台 VM 缺約一半紀錄（已補值，評估時排除缺漏格）。
**分型：** stable 303 台、periodic 136 台、bursty 61 台。
**調參：** 共試 33 組（Ridge 5、梯度提升樹 20、隨機森林 8），總耗時約 30 分鐘。
**最佳模型：** 隨機森林（80 棵樹、min_samples_leaf = 10、max_features = 0.8、每棵樹抽 50% 樣本），驗證集 MAE 1.279。

### 12.1 測試集 MAE（第 6–7 天，使用率百分點，越低越好）

| 方法 | 穩定型 | 週期型 | 突發型 | 全部 |
|---|---|---|---|---|
| 基準線：沿用上一時段 | 1.862 | 2.274 | 3.791 | 2.209 |
| 基準線：昨天同一時間 | 2.252 | 1.881 | 8.443 | 2.904 |
| Ridge 線性迴歸 | 1.552 | 1.627 | 4.039 | 1.875 |
| 梯度提升樹 | 1.142 | 0.967 | **3.119** | 1.335 |
| **隨機森林（最佳）** | **1.129** | **0.933** | 3.133 | **1.320** |
| 相對「沿用上一時段」的改善 | −39% | −59% | −17% | **−40%** |

- 換算成 MIPS：整體 MAE 從 54.6 降到 33.2 MIPS。
- **低估比例：** 基準線 52%，隨機森林 32%。
- **每台 VM 的勝率：** 87% 的 VM 上模型比基準線準（穩定型 91%、週期型 92%、突發型 56%）。

### 12.2 比較實驗

| 實驗（都用預設超參數，只有最後一列有調參） | 驗證 MAE | 測試 MAE（全部） | 週期型 |
|---|---|---|---|
| 有日週期特徵 | 1.319 | 1.352 | 0.959 |
| 沒有日週期特徵 | 1.319 | 1.355 | 0.979 |
| 有日週期特徵 + 調參 | 1.279 | **1.320** | **0.933** |

- **日週期特徵（昨天同一時間）幾乎沒有幫助**（1.352 對 1.355）。可能是因為這些 VM 的週期多半是小時級的短週期（例如圖 example_traces 的週期型 VM），從最近 3 小時就能學到。因此實務上 **暖機只需要 3 小時**，可以拿掉日週期特徵。
- **調參讓測試 MAE 再降約 2.4%**（1.352 → 1.320）。和「ML 對比基準線」的 40% 相比，影響小得多。
- 梯度提升樹的最佳設定落在搜尋範圍邊緣（600 回合、127 個葉子），擴大搜尋範圍可能還有小幅進步空間。

---

## 13. 發現與建議（給 D / E）

### 13.1 高負載時，模型反而比較容易低估
| 子集 | 樣本數 | 沿用上一時段 MAE / 低估率 | 隨機森林 MAE / 低估率 | 保守估計 MAE / 低估率 |
|---|---|---|---|---|
| 全部 | 287,565 | 2.21 / 52% | **1.32** / 32% | 1.86 / **25%** |
| 實際 ≥ 50% | 11,348 | 6.39 / 57% | 6.67 / 68% | **5.70 / 51%** |
| 實際 ≥ 80% | 3,202 | 4.99 / 57% | 6.90 / 78% | **4.72 / 54%** |

- 整體上模型準很多，但在 **實際使用率很高的少數時段**（約占 1–4%），模型傾向往平均值拉，**低估比例升到 78%**。這是迴歸模型的典型現象：罕見的高值很難預測。
- D 的策略用 85% 當高負載門檻，所以這些時段正好最關鍵。
- **保守估計 = max(模型預測, 上一時段)**：整體 MAE 1.86 仍優於基準線，而且在高負載時段的 MAE 與低估比例 **都是三者最好**。已提供在 `predictions.csv` 的 `conservative_cpu_mips` 欄位。

**建議 D / E 在 CloudSim Plus 裡比較三種估計：** `baseline_cpu_mips`、`predicted_cpu_mips`、`conservative_cpu_mips`，看哪個讓高負載主機比例最低。

### 13.2 可能的後續改進
1. 以分位數迴歸（例如預測第 90 百分位）訓練模型，直接學「保守」的預測。
2. 擴大梯度提升樹的搜尋範圍。
3. 拿掉日週期特徵，把暖機時間降到 3 小時。

---

## 14. 12 格版本與全組 CloudSim 比較（2026-11-25）

全組的測資規定每筆預測**只能用 t−12 到 t−1**，而且要涵蓋每台 VM 的 `[start_slot, end_slot)`。因此另做了一套 12 格版本，接上 A 的 CloudSim Plus 模擬器（`run.ps1 -Policy load-ml`），和同學的 multiscale 以及其他策略比較。

### 14.1 12 格版本的做法
| 項目 | 內容 |
|---|---|
| 程式 | `cml12.py`（特徵）、`train12_azure.py`、`train12_stress.py`、`team_predict.py`、`make_team_comparison.py`、`plot_team_comparison.py` |
| 特徵（28 個） | 前 12 格使用率、前一格變化、3 格與 12 格斜率、最近 3 / 6 / 12 格的平均、標準差、最小、最大，以及「上一格 − 較早 9 格平均」 |
| 單位 | 一律換成使用率 % = MIPS ÷ (pes × mips_per_pe) × 100，所以 Azure 資料訓練的模型能直接用在 B 的 MIPS 測資 |
| 拿掉 | 日週期、分型、核心數、Interactive（實驗已證明沒幫助，且 B 的測資沒有這些欄位） |
| 預測目標 | level（下一格的值）與 delta（下一格 − 上一格，再加回上一格）兩種都做 |
| Azure 類測資的模型 | 我們的 Azure 500 台 × 7 天；先依 Azure 原始 ID 排除與 B 測資重複的 VM（找到 1 台，vm 324，在尖峰留出測資中）。第 1–4 天訓練、第 5 天驗證（33 組調參）、第 6–7 天內部測試，最後用 7 天全部重新訓練 |
| stress 測資的模型 | 和同學一樣：同情境的種子 11、22 訓練，33 驗證，最後用 11、22、33 重新訓練；測試種子 44、55、66 用 B 的 `generate.py` 產生 |
| 選出的模型 | Azure：delta 與 level 都是隨機森林（80 棵、min_samples_leaf 5、max_features 0.3、抽 50%）；ramp：delta 隨機森林、level 梯度提升樹；sudden：兩者都是 Ridge |

內部測試（我們的 Azure 第 6–7 天，使用率 %）：沿用上一格 2.187 → 12 格 delta 1.337、12 格 level 1.331（36 格版本為 1.320），只看 12 格的代價約 1%。

### 14.2 比較設定
- 測資：Azure 5 台、Azure 50 台、Azure 尖峰留出 12 組、stress ramp 與 sudden 各 3 個測試種子，共 20 組。
- 策略：first-fit、best-fit、load-prev（沿用上一格）、load-ml × 3（同學 multiscale、我們 delta、我們 level），共 120 次模擬（`run_compare.ps1`）。
- 同學的 multiscale 預測用他的 `tools/ml_predictions.py` 原封不動重新產生，訓練資料照他文件。重產結果與他文件中的 MAE 完全一致（例如 Azure 50 台 37.15 → 33.31、ramp 13.62 → 7.96），模擬結果也一致（尖峰留出 36 → 29、ramp 9 → 0），確認比較環境正確。

### 14.3 結果
| 測資 | 指標 | 沿用上一格 | 同學 multiscale | 我們 delta | 我們 level |
|---|---|---|---|---|---|
| stress ramp | 高負載主機時段 | 9 | **0** | 6 | **0** |
| | MAE（MIPS） | 13.62 | **7.96** | 11.00 | 8.80 |
| stress sudden | 高負載主機時段 | 9 | 9 | 9 | 9 |
| | MAE | 13.67 | 11.06 | 10.60 | **10.59** |
| Azure 尖峰留出 | 高負載主機時段 | 36 | **29** | **29** | **29** |
| | MAE | 182.03 | 199.35 | 176.21 | **176.03** |
| Azure 50 台 | 高負載主機時段 | 0 | 0 | 0 | 0 |
| | 平均使用主機數 | 14.82 | 14.82 | 14.91 | 14.91 |
| | MAE | 37.15 | 33.31 | 25.16 | **22.71** |
| Azure 5 台 | 高負載主機時段 | 0 | 0 | 0 | 0 |
| | MAE | 12.62 | 17.26 | 12.38 | **12.05** |

first-fit、best-fit 的高負載時段與「沿用上一格」相同；所有策略放置失敗皆為 0。

### 14.4 解讀
1. **放置結果：我們的 level 版與同學的 multiscale 打平**，兩者都在 ramp 避開全部 9 個高負載時段、在尖峰留出從 36 降到 29。尖峰留出的 12 組中，兩者都只在 case_01、case_06 改選成功，其他 10 組的改選條件三個 ML 都達不到。
2. **預測誤差：我們在 Azure 類測資全面較準。** Azure 50 台比同學少 32%，尖峰留出時同學的 multiscale 甚至比沿用上一格差 10%，我們則好 3%。這來自 500 台 × 7 天的訓練資料量。
3. **ramp 的 MAE 同學較低，但放置結果相同。** ramp 的訓練資料只有約 3 次升載事件，樹模型不易學到；k 最近鄰在例子少時較占便宜。
4. **delta 版在 ramp 失敗 2 次**（圖 `ramp_decisions.png`）：它對原主機的估計是 3388、3382 MIPS，只比 85% 門檻 3400 低一點，所以沒有改選；level 版估計 3584、3590，超過門檻而成功改選。驗證集上 delta 的 MAE 反而較低（0.487 vs 0.508），說明 **MAE 低不保證關鍵決策對**。
5. **sudden 沒有方法能避開**，因為尖峰前沒有任何前兆，符合預期。
6. **代價：** Azure 50 台上，我們的預測略偏高，平均使用主機數從 14.82 增加到 14.91（約多 0.6%），但沒有任何高負載時段。

### 14.5 結論與建議
- 交給全組的版本建議用 **12 格 level 模型**：放置結果不輸同學，Azure 類的預測誤差明顯較低。
- 「預測變化量」在這批測資沒有帶來好處，ramp 上反而因為估計偏保守而失敗。
- 目前測資中「可以靠預測避開」的事件太少（ramp 3 次、尖峰留出 12 次中只有 2 次被避開），**放置結果無法區分不同 ML 模型的好壞**。若要進一步比較，需要 B 產生更多、更多樣的升載事件（例如 `generate.py --stress-sweep`）。

### 14.6 重現
```bash
# ml_prediction 資料夾
python train12_azure.py --exclude-ids b_azure_ids.txt --out outputs12 --tune-gbdt 20 --tune-rf 8 --tune-ridge 5   # 約 1.5 小時
python train12_stress.py --data <repo>/B_VM測資/data/stress --out outputs12
python <repo>/B_VM測資/generate.py --stress --seeds 44 55 66 --output <gen 資料夾>
python make_team_comparison.py --repo <repo> --models outputs12/models --gen <gen 資料夾>
# repo 資料夾（Windows PowerShell）
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run_compare.ps1
# 回到 ml_prediction
python plot_team_comparison.py --base <repo>/ml_prediction/c_compare
```
結果在 repo 的 `ml_prediction/c_compare/`：`sim_summary.csv`、`comparison_table.csv`、`mae.csv`、`figures/`（`high_load_slots.png`、`mae_relative.png`、`ramp_decisions.png`）。

---

## 15. 重畫三張圖、全 RF 比較與通用模型（2026-11-25）

本節的結果都在 repo 的 `ml_prediction/c_charts/`。測資與同學三張圖相同：B 的 `azure_v2_5vm`，以及 Periodic、Steady、Stress-Ramp、Stress-Sudden 的種子 11。MAE 單位為 MIPS，「改善」= (上一格 MAE − 模型 MAE) ÷ 上一格 MAE。

### 15.1 各負載分開訓練（`make_chart_predictions.py`、`plot_charts.py`）
合成負載用種子 22 訓練、33 驗證，在 {level, delta} × {Ridge, GBDT, RF} 中挑驗證 MAE 最低者，再用 22 + 33 重訓；Azure 用 14 節的 12 格 level 模型。

| 負載 | 選到的模型 | ML MAE | 上一格 | 改善 | 同學 |
|---|---|---|---|---|---|
| Azure | RF / level | 12.05 | 12.62 | +4.52% | +15.18% |
| Periodic | Ridge / level | 15.42 | 201.28 | +92.34% | +29.95% |
| Steady | Ridge / delta | 39.26 | 51.03 | +23.06% | +8.25% |
| Stress-Ramp | Ridge / level | 11.53 | 14.69 | +21.56% | −5.14% |
| Stress-Sudden | Ridge / level | 11.09 | 14.76 | +24.83% | −0.11% |

限制：每種負載各一個模型，等於預先知道新 VM 的類型，結果偏樂觀。

### 15.2 全部改用 RF（`make_rf_comparison.py`、`plot_rf.py`）
| 負載 | RF 分開訓練 | RF 通用（自然比例） | RF 通用（來源等權） |
|---|---|---|---|
| Azure | +4.5% | +3.8% | +15.4% |
| Periodic | +90.3% | +76.4% | +86.7% |
| Steady | **−122.2%** | +16.2% | +19.6% |
| Stress-Ramp | +7.7% | −22.5% | −32.9% |
| Stress-Sudden | +5.8% | −4.4% | −22.6% |

- 「自然比例」：每筆權重相同，Azure 約 100 萬筆，合成每種只有約 380 筆，模型幾乎只學到 Azure。「來源等權」：五種來源總權重相同，合成資料每筆權重約 525，RF 傾向死背。
- Steady 分開訓練崩潰：B 的 Steady 每台 VM 隨機抽一個 30–65% 的水位，RF 用 level 目標時只能輸出看過的水位，種子 11 的新水位猜錯；驗證用的種子 33 剛好沒出現這個問題。
- 結論：合成資料太少時，調權重無法補足資訊；需要更多樣的訓練資料。

### 15.3 通用模型 v2（`univ.py`、`predict_universal.py`、`plot_univ.py`）
**一個模型負責所有負載，預測時不需要知道 VM 的類型。**

| 項目 | 內容 |
|---|---|
| 訓練資料 | Azure 499 台 × 7 天抽 7 萬筆；B 的 `generate.py` 產生 Periodic / Steady / Bursty / Stress-Ramp / Stress-Sudden 種子 100–169，每種約 1.3 萬筆；合計 136,920 筆，不加權 |
| 挑選切分 | Azure 第 1–4 天（抽 5 萬筆）＋ 種子 100–159 訓練；Azure 第 5 天 ＋ 種子 160–169 驗證；最後用全部重訓 |
| 不參與訓練 | 測試種子 11、22、33、44、55、66；B 的 `azure_v2_*`；與 B 重複的 Azure VM（`b_azure_ids.txt`） |
| 特徵 | 三組比較：`abs`（14 節的 28 個）、`rel`（27 個，全部減去最後一格）、`rel+level`（`rel` 再加目前水位）。選中 `rel+level` |
| 目標 | delta（下一格 − 最後一格），預測值 = 最後一格 + 輸出，限制在 0–100% |
| 模型挑選 | 3 組特徵 × (Ridge 5、GBDT 8、RF 5 組超參數)；評分 = 六種來源各自「模型 MAE ÷ 上一格 MAE」的平均，避免 Azure 筆數主導 |
| 選中 | RF：80 棵、min_samples_leaf 5、max_features 0.5、max_samples 0.5；驗證分數 0.617 |
| 模型檔 | `ml_prediction/models/universal_v2.joblib`（35 MB；scikit-learn 1.9.1、numpy 2.5.3、joblib 1.6.0） |

各組合的最佳驗證分數（越低越好）：

| 特徵 | Ridge | GBDT | RF |
|---|---|---|---|
| abs | 0.969 | 0.631 | 0.621 |
| rel | 0.998 | 0.659 | 0.639 |
| rel+level | 0.970 | 0.635 | **0.617** |

特徵改法只帶來小幅差異，**主要的進步來自多產生種子**。Ridge 在混合資料上明顯較差。

**圖用測資結果：**

| 負載 | 各負載分開（15.1） | 舊通用 RF（15.2） | **通用 v2** | 通用 v2 ＋ 線上選擇 |
|---|---|---|---|---|
| Azure | +4.5% | +3.8% | **+29.9%** | +28.0% |
| Periodic | +92.3% | +76.4% | **+92.1%** | +92.1% |
| Steady | +23.1% | +16.2% | **+23.9%** | +18.2% |
| Stress-Ramp | +21.6% | −22.5% | **+48.7%** | +42.6% |
| Stress-Sudden | +24.8% | −4.4% | **+31.5%** | +5.9% |

**所有未參與訓練的測資（合併）：**

| 負載 | 測資 | 筆數 | 上一格 | 通用 v2 | 改善 |
|---|---|---|---|---|---|
| Azure | 5 台 + 50 台 | 1,260 | 35.98 | 23.11 | +35.8% |
| Periodic | 種子 11、22、33 | 570 | 203.10 | 17.77 | +91.3% |
| Steady | 種子 11、22、33 | 570 | 51.08 | 40.41 | +20.9% |
| Bursty | 種子 11、22、33 | 570 | 270.84 | 242.78 | +10.4% |
| Stress-Ramp | 種子 11、22、33、44、55、66 | 1,158 | 13.55 | 7.65 | +43.6% |
| Stress-Sudden | 種子 11、22、33、44、55、66 | 1,158 | 13.59 | 9.82 | +27.8% |

Azure 50 台單獨看：通用 v2 為 23.82，只用 Azure 訓練的 12 格 level 模型為 22.71，上一格 37.15；在真實資料上通用模型只比專用模型略差。圖上 Azure 的 +29.9% 只有 60 筆，誤差範圍大。

**線上自動選擇（不建議使用）：** 每台 VM 依最近 k 格的實際誤差，在 ML、上一格、12 格線性趨勢之間選最準的（hard）或依誤差反比加權（weighted）。驗證時四種設定都不如純 ML（平均 0.677–0.765 vs 0.617）：單一 VM 近幾格的誤差雜訊大，只有 40–55% 的時段選到 ML。

**留一類測試：** 把某種負載完全移出訓練資料再重訓，測它的所有測資：

| 移出的負載 | 上一格 | 看過時 | 沒看過時 | 沒看過時改善 |
|---|---|---|---|---|
| Azure | 35.98 | 23.11 | 35.78 | +0.6% |
| Periodic | 203.10 | 17.77 | 190.12 | +6.4% |
| Steady | 51.08 | 40.41 | 43.94 | +14.0% |
| Stress-Ramp | 13.55 | 7.65 | 14.87 | −9.7% |
| Stress-Sudden | 13.59 | 9.82 | 11.01 | +19.0% |

通用模型能自行辨認**訓練時看過的**行為，不需要事先分類；遇到完全沒看過的型態，大多只剩接近上一格的水準。Sudden 沒看過仍有 +19%，因為 Ramp 中也有類似的暴增片段。

**正確性：** 每組測資隨機抽 5 個 (VM, t)，把 t 之後的資料改成亂數，預測完全不變。`predict_universal.py` 產生的預測檔與 `univ.py` 寫出的逐位元相同。

### 15.4 CloudSim 高負載比例（`run_compare.ps1 -Base ml_prediction\c_charts`，45 次模擬全部成功）
| 負載 | best-fit | first-fit | load-prev | load-ml（各負載分開） | **load-ml（通用 v2）** |
|---|---|---|---|---|---|
| Azure | 0 | 0 | 0 | 0 | 0 |
| Periodic | 0.036 | 0.036 | 0.036 | 0.036 | 0.036 |
| Steady | 0 | 0 | 0 | 0 | 0 |
| Stress-Ramp | 0.017 | 0.017 | 0.017 | 0.017 | **0** |
| Stress-Sudden | 0.017 | 0.017 | 0.017 | 0.017 | 0.017 |

- 只有 Stress-Ramp 拉開差距：通用 v2 在爬升階段就預測到負載會繼續上升，避開全部 3 個高負載主機時段。
- Sudden 沒有前兆，任何只看過去的方法都無法避開；Periodic 只有 2 台主機、波峰重疊，只做初始放置無法避免；Azure、Steady 負載太輕。
- 所有策略的平均使用主機數相同，避開超載沒有多用主機。

### 15.5 建議
- **交給 D 的版本改用通用 v2**（`predict_universal.py`）：不需要知道 VM 類型，在所有測資上都贏過上一格，Ramp 的放置結果也最好。
- 報告需交代：合成測資與訓練資料出自同一個產生器（只有種子不同），合成負載的成績偏樂觀；留一類測試顯示，沒看過的型態只能接近上一格。

### 15.6 重現
```bash
# ml_prediction 資料夾
python <repo>/B_VM測資/generate.py --seeds $(seq 100 169) --output <gen_univ>
python <repo>/B_VM測資/generate.py --stress --seeds $(seq 100 169) --output <gen_univ>
python univ.py --repo <repo> --gen <gen_univ> --stress-test <含 stress 種子 44/55/66 的資料夾>   # 約 16 分鐘，模型寫到 outputs12/models/universal_v2.joblib
python predict_universal.py --data <B 格式資料夾> --out pred.csv --check
python plot_univ.py --base <repo>/ml_prediction/c_charts
python plot_charts.py --base <repo>/ml_prediction/c_charts --mae mae_universal.csv --ml-strategy ml-univ --suffix _universal --ml-label "universal model"
# repo 根目錄（Windows PowerShell）
powershell -ExecutionPolicy Bypass -File .\run_compare.ps1 -Base ml_prediction\c_charts
```


---

## 參考文獻

- Alelyani, A., Datta, A., & Hassan, G. M. (2026). A machine learning technique for optimizing virtual machine placement in data-centres. *Journal of Cloud Computing*, 15, 37.
- Cortez, E. et al. (2017). Resource Central: Understanding and predicting workloads for improved resource management in large cloud platforms. *SOSP*.（Azure 公開資料集系列的原始論文）
- Microsoft Azure Public Dataset V2：https://github.com/Azure/AzurePublicDataset
- 全組專案（A 的模擬器、B 的測資、同學的 multiscale）：Machine-Learning-For-VM-Allocation（main）
