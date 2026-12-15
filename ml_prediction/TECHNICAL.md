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


### 15.7 通用模型加入 20 組比較（2026-11-26，`add_universal_compare.py`）
把通用 v2 加進第 14 節的 20 組測資（Azure 5 台、50 台、尖峰留出 12 組、stress 種子 44/55/66），與原本 6 種策略一起重跑 CloudSim（20 × 7 = 140 次，全部成功，放置失敗 0）。原有 6 種策略的結果與第 14 節完全相同。

| 測資 | 指標 | 上一格 | 同學 multiscale | 舊 12 格 delta | 舊 12 格 level | **通用 v2** |
|---|---|---|---|---|---|---|
| Azure 尖峰留出 | 高負載主機時段 | 36 | 29 | 29 | 29 | **29** |
| | MAE | 182.03 | 199.35 | 176.21 | 176.03 | **174.31** |
| stress ramp | 高負載主機時段 | 9 | 0 | 6 | 0 | **0** |
| | MAE | 13.62 | 7.96 | 11.00 | 8.80 | **7.47** |
| stress sudden | 高負載主機時段 | 9 | 9 | 9 | 9 | 9 |
| | MAE | 13.67 | 11.06 | 10.60 | 10.59 | **9.83** |
| Azure 50 台 | 平均使用主機數 | 14.82 | 14.82 | 14.91 | 14.91 | 14.91 |
| | MAE | 37.15 | 33.31 | 25.16 | **22.71** | 23.82 |
| Azure 5 台 | MAE | 12.62 | 17.26 | 12.38 | 12.05 | **8.85** |

- **放置結果維持**：尖峰留出 36 → 29（同樣在 case_01、case_06 改選成功）、ramp 9 → 0。換成「一個模型負責全部」沒有讓放置變差。
- **預測誤差 5 組中 4 組最低**；ramp 也超過原本最準的同學 kNN。只有 Azure 50 台略輸只用 Azure 訓練的模型。
- **ramp 關鍵決策的安全邊際最大**（`ramp_decisions.png`）：通用 v2 對原主機的估計為 3675、3645、3618 MIPS，比 85% 門檻 3400 高出 218–275，是所有方法中離門檻最遠的，不會像 delta 版那樣差一點就沒改選。
- Azure 50 台與 5 台所有策略都沒有高負載，sudden 所有策略都無法避開，原因同第 14 節。
- 重現：`python add_universal_compare.py --repo ..`，再於 repo 根目錄 `run_compare.ps1`，最後 `python plot_team_comparison.py --base <repo>/ml_prediction/c_compare`。
- 同學三張圖格式（只比 best-fit、first-fit、load-prev、load-ml＝通用 v2，同組測資合併）：`python plot_compare_charts.py --base <repo>/ml_prediction/c_compare`，輸出 `high_load_ratio_universal.png`、`mae_comparison_universal.png`、`ml_improvement_universal.png`。高負載比例：尖峰留出 0.071 → 0.058、ramp 0.017 → 0，其餘各策略相同；ML 相對上一格的 MAE 改善：Azure 5 台 +29.9%、50 台 +35.9%、尖峰留出 +4.2%、ramp +45.1%、sudden +28.1%。

---

## 16. 預測要怎樣才能讓放置變好：上限、取捨曲線與遷移（2026-11-26）

第 15 節顯示預測準確度大幅勝過上一格，但放置結果只在 Stress-Ramp 與尖峰留出有差。本節回答「差距小是預測不夠好，還是放置方式的限制」。

### 16.1 工具
| 檔案 | 用途 | 驗證 |
|---|---|---|
| `sim_py.py` | A 的 CloudSim 放置規則的 Python 複本（first-fit、best-fit、load-prev、load-ml） | 與 CloudSim 的 120 次模擬（c_compare 20 組 × 6 方法）逐筆一致：每台 VM 的主機、超載時段、拒絕數、平均主機數 |
| `mig_py.py` | 逐時段模擬，可開啟遷移：估計負載 > 85% 的主機搬走一台 VM（6 格冷卻、每主機每格最多 1 台，遷移瞬間完成、不計成本） | 關掉遷移時與 `sim_py.py` 120 次一致 |
| `make_pressure_cases.py` | 加壓測資：8 台主機（8 PE × 1000 MIPS）、60 台 VM，6 小時內陸續到達、壽命 1–4 小時；負載型態穩定 35%、週期 20%、漸進上升 30%、突發 15%，事件起點隨機（可在到達前或後） | 自寫產生器，非 B 的資料 |
| `univ_peak.py` | 通用模型的「一小時最高值」版：輸入不變（前 12 格），目標改為接下來 12 格的最高 CPU | 見 16.2 |
| `placement_study.py`、`plot_placement_study.py` | 本節全部實驗與圖 | 輸出在 `placement_study/` |

### 16.2 一小時最高值模型（`models/universal_peak1h.joblib`）
資料、切分、特徵與 15.3 相同（rel+level、delta 目標）；RF、GBDT 各 4 組超參數，選中 GBDT（max_iter 200、learning_rate 0.05、max_leaf_nodes 127、min_samples_leaf 20、l2 10）。驗證（使用率 %；基準 = 拿最後一格當最高值）：

| 來源 | 模型 MAE | 基準 MAE | 模型低估比例 | 基準低估比例 |
|---|---|---|---|---|
| Azure | 2.85 | 4.48 | 26% | 92% |
| Periodic | 7.80 | 35.28 | 73% | 87% |
| Steady | 1.04 | 4.17 | 50% | 89% |
| Bursty | 8.30 | 39.55 | 77% | 88% |
| Stress-Ramp | 2.34 | 1.97 | 22% | 84% |
| Stress-Sudden | 2.53 | 2.00 | 22% | 84% |

### 16.3 上限分析：不遷移時，完美預測能做到多少（`upper_bound`）
超載主機時段數（B 的 20 組 + 加壓 8 組）：

| 測資 | first-fit | 上一格 | 上一格 ×1.25 | 前 12 格最高值 | ML 下一格 | ML 一小時最高值 | 完美下一格 | 完美一小時最高值 |
|---|---|---|---|---|---|---|---|---|
| Azure 尖峰留出 | 36 | 36 | 0 | 0 | 29 | 13 | 0 | 0 |
| Stress-Ramp | 9 | 9 | 0 | 9 | 0 | 0 | 0 | 0 |
| Stress-Sudden | 9 | 9 | 0 | 9 | 9 | 6 | 0 | 0 |
| 加壓 8 組 | 47 | 45 | 27 | 26 | 46 | 34 | 38 | 19 |

- B 的每組測資都圍繞一次關鍵放置：新 VM 到達當格，原主機上的 VM 剛好上升，主機落在 86–91%。Ramp 前幾格持續上升（ML 抓得到）；Sudden 前幾格平坦（任何只看歷史的方法都抓不到）；尖峰留出多為隨機跳動。
- 只要估高一點（×1.25 或前 12 格最高值）就能避開 B 的這些超載，所以 B 的測資不適合比較預測方法的好壞。
- 加壓測資中，完美的下一格預測只從 45 降到 38；完美的一小時最高值降到 19。D 的規則只在到達時決定一次、不遷移，超載多發生在放置之後，**預測目標應配合放置規則**。

### 16.4 取捨曲線（不遷移，加壓 40 組，`sweep`）
每種估計乘上安全係數 k = 0.95–1.45，比較同樣代價（拒絕率、平均主機數）下的高負載比例（`tradeoff_no_migration.png`）：

| 方法 | 高負載比例 | 拒絕率 | 平均主機數 |
|---|---|---|---|
| first-fit | 0.41% | 1.54% | 5.29 |
| best-fit | 0.43% | 1.54% | 5.30 |
| 上一格（D 的 load-prev） | 0.47% | 1.54% | 5.33 |
| ML 下一格 | 0.46% | 1.63% | 5.32 |
| ML 一小時最高值 ×1.00 | 0.41% | 1.54% | 5.33 |
| ML 一小時最高值 ×1.15 | 0.23% | 1.58% | 5.41 |
| 上一格 ×1.15 | 0.34% | 1.67% | 5.35 |
| 前 12 格最高值 ×1.00 | 0.38% | 1.63% | 5.34 |

- 在與 first-fit 相同的代價下，所有 ML 版本的超載都與 first-fit 相近；ML 一小時最高值的優勢來自多開一點主機（×1.15：超載約減半，平均主機數 +2%）。
- D 的 load-prev 比 first-fit 差：它刻意把主機塞到接近 85%，留給放置後成長的空間少。
- 放置的代價不對稱（低估 → 超載；高估 → 多用一點資源），MAE 低不代表放置好。

### 16.5 加入遷移（`migration`、`mig-sweep`）
四種策略用同一套遷移規則，只換初始放置與估計值（k = 1）：

| 加壓 40 組 | 不遷移：超載 | 有遷移：超載 | 有遷移：遷移次數 |
|---|---|---|---|
| first-fit | 146 | 57 | 40 |
| best-fit | 153 | **35** | 43 |
| 上一格（看到超載才反應） | 168 | 50 | 43 |
| ML 通用 v2 | 163 | 141 | 8 |
| ML（訓練時加入加壓產生器種子 100–139） | 171 | 67 | 33 |
| 完美下一格預測 | 146 | **9** | 42 |

B 的測資有遷移時：尖峰留出 first-fit／best-fit／上一格皆 12（12 次遷移），ML 15（6 次）；Ramp 上述三者 3，ML 0；Sudden 全部 3。

安全係數取捨（`migration_tradeoff.png`）：上一格 ×1.05 超載 22／遷移 100；ML（加入加壓型態）×1.05 為 19／80；ML 一小時最高值（加入加壓型態）×1.00 為 15／119；完美預測 9／42。

- 遷移本身效果最大（上一格：168 → 50）。
- 有遷移時預測的潛在價值很大（完美預測 9 vs 反應式 50），但我們的 ML 沒有取得：沒見過的負載型態時比反應式還差（為降低 MAE 而保守，很少預測到會衝過 85%，只觸發 8 次遷移）；訓練時加入同類型負載後約與反應式打平。
- 加壓測資的升載與暴衝起點是隨機的，只看過去一小時無法得知下一格會不會開始；能預測的部分（已在上升會繼續上升），反應式遷移晚一格也大多抓得到。

### 16.6 結論
在一般負載下，ML 預測並未勝過 first-fit、best-fit 或「簡單估計 + 安全係數」；其優勢出現在有可觀察前兆的負載（Ramp：有無遷移都只有 ML 完全避開超載）。完美預測的結果顯示，若能預知負載變化，配合遷移可再減少約 75–80% 的超載；但在事件起點具隨機性的負載中，僅依過去一小時的預測取不到這部分效益，且模型必須見過類似的負載型態。

限制：遷移實驗為 Python 模擬，遷移瞬間完成、無停機成本；加壓測資為自寫產生器；不遷移部分已用 CloudSim 驗證一致。

### 16.7 重現
```bash
python univ_peak.py --gen <gen_univ>                       # → models/universal_peak1h.joblib（約 2 分鐘）
GEN_UNIV=<gen_univ> python placement_study.py train-press  # → models/*_press.joblib（不進 git）
python placement_study.py all                              # 約 2 分鐘，輸出 placement_study/*.csv
python plot_placement_study.py
```

---

## 17. Alelyani (2026) 改編重現（2026-11-26，`alelyani_repro/`）

### 17.1 論文做法與表 6 的重點
- VM 到達先放到最空的主機、跑 5 分鐘；以 k-means（3 群）貼標籤、autoencoder（16-12-5-12-16）抽特徵、RBF-SVM 分類（論文 F1 77%）。
- 整合（演算法 2）：負載 ≤ 35% 的主機（L_m2）上的 VM 搬到 > 35% 的主機（L_m1）；類型 2/3 由低到高找、類型 1 由高到低找；任一主機類型 2（CPU 密集）占比 ≥ 25% 時搬走類型 2；上限 75%。
- 表 6：論文方法 293 台開機主機、40,143 wph，比較對象 MBFA／MFFA／RR 為 567–588 台、約 67,000–69,000 wph（−40%），**只遷移 3 台 VM**。論文對 MFFA 的描述是「放到最空的主機」，等於分散到全部主機。

### 17.2 改編對照
| 論文 | 本重現 | 差異 |
|---|---|---|
| Google 叢集（CPU + 記憶體使用量） | Azure V2 子集 500 台（CPU 最小/平均/最大每 5 分鐘；核心數、配置記憶體、類別） | **沒有記憶體使用量序列**，記憶體用配置大小 |
| 2,293 台 VM 的生命週期 | 每台 VM 切成 2–24 小時片段當工作，到達時間在 2 天內隨機；VM 依 40%／60% 分給分類器／排程，不重疊 | 工作是切出來的 |
| 16 個特徵 | 前 k 格的 12 個特徵（平均/最小/最大/標準差/範圍/斜率 + 核心、記憶體、類別），k = 1、3、12 | 前 5 分鐘只有 1 格 |
| AE 16-12-5-12-16 + RBF-SVM | 12-12-5-12-12（scikit-learn MLP）+ RBF-SVM（C、γ 交叉驗證） | 無 PyTorch，結構相同 |
| 主機：HP G5、798 台 | 8 核、128 GB，100 台；耗電用 SPECpower HP G5（表 4；80% 欄的 192 W 視為誤植，用 129 W） | 主機規格依 Azure 使用率調整 |
| SLATAH、PDM（遷移時間 = 記憶體 ÷ 頻寬，4 Gbps） | 相同 | — |
| MFFA、MBFA、RR、Sercon（上限 75%、下限 35%） | 相同，另加傳統 first-fit + 門檻 | 演算法 1 的「最空主機」有兩種解讀，皆實作 |

### 17.3 分類器（`results/classifier.csv`）
k-means 的三類：類型 2 = CPU 密集（平均 CPU 30%、最高 58%）；類型 1 = 大記憶體（平均 32 GB）低 CPU；類型 3 = 小記憶體低 CPU。

| 觀察時間 | AE + SVM F1 | 只用 SVM F1 |
|---|---|---|
| 5 分鐘（1 格） | 0.880 | 0.883 |
| 15 分鐘（3 格） | 0.924 | 0.888 |
| 60 分鐘（12 格） | 0.939 | 0.936 |

比論文的 0.77 高，主要因為類型 1/3 的差別在配置記憶體，到達時就已知。autoencoder 只在 15 分鐘時有幫助。排程實驗中分類器的類型正確率 88.7%。

### 17.4 排程結果（5 組工作序列平均，`results/scheduling_summary.csv`、`energy.png`、`energy_vs_overload.png`）
| 演算法 | 耗電 kWh | 平均開機主機 | CPU 使用率 | 超載主機時段（> 75%） | 遷移次數 |
|---|---|---|---|---|---|
| MFFA（字面：所有主機中最空） | 556.5 | 81.5 | 8.5% | 2 | 0 |
| Round robin + 門檻 | 559.9 | 82.0 | 8.4% | 8 | 0 |
| MFFA（開機主機中最空） | 184.3 | 24.9 | 27.9% | 128 | 0 |
| First-fit + 門檻 | 167.4 | 22.2 | 31.2% | 1113 | 0 |
| MBFA（best-fit + 門檻） | 168.3 | 22.3 | 31.0% | 1427 | 0 |
| Sercon | 143.7 | 18.6 | 37.3% | 1068 | 259 |
| Alelyani（字面演算法 1），ML 類型 | 511.1 | 74.5 | 9.3% | 304 | 1937 |
| **Alelyani（開機主機），ML 類型** | 165.8 | 22.0 | 31.5% | 356 | 1390 |
| 消融：完美類型 | 165.1 | 21.9 | 31.7% | 235 | 1293 |
| 消融：隨機類型 | 154.7 | 20.3 | 34.2% | 924 | 2030 |
| 消融：不分類（全部類型 1） | 155.1 | 20.3 | 34.1% | 917 | 1634 |
| **我們：Alelyani + 一小時最高值估計** | 162.6 | 21.6 | 32.2% | **94** | 1595 |
| 我們：MBFA + 一小時最高值估計 | 173.6 | 23.1 | 30.0% | 216 | 0 |

SLATAH 皆 < 0.004、PDM < 5×10⁻⁵（遷移約 7 GB、4 Gbps 只需十幾秒），SLAv 可忽略；拒絕數皆 0。

逐組配對比較（`results/paired_changes.csv`，5 組方向一致）：
- Alelyani vs 分散型比較對象（字面 MFFA、RR）：耗電 −70%（論文 −40% 的趨勢重現）。
- Alelyani vs 集中型比較對象（first-fit、best-fit + 門檻）：耗電 −1.0%、−1.5%（範圍 −3.6% ～ +1.2%），幾乎相同；vs Sercon：+15%。
- ML 類型 vs 不分類：超載 −61%，耗電 +6.9%；完美類型 vs 不分類：超載 −74%；隨機類型 vs 不分類：無差異。
- 加入我們的一小時最高值估計：超載再 −70%、耗電 −1.9%；比 first-fit：超載 −91%、耗電 −2.9%。

### 17.5 結論
1. 論文「省電 40%」的效果可以重現，但**只在比較對象把 VM 分散到所有主機時**；和會集中放置的 first-fit、best-fit 相比，耗電幾乎相同。省電來自集中放置，不是分類器。
2. 分類器的真正作用是**降低超載**：把 CPU 密集型分散開，超載 −61%，代價是耗電 +7%；隨機類型沒有效果，代表分類資訊本身有用。
3. 演算法 1 照字面（從所有主機挑最空）會讓整合失效：每台主機都低於 35%，演算法 2 沒有可搬入的主機。
4. 我們的一小時最高值預測與 Alelyani 的分類**互補**：兩者合併後超載最少（比 first-fit −91%），耗電也比 Alelyani 原版、first-fit、best-fit 略低（−2～−3%）；耗電最低的仍是 Sercon，但它的超載是 11 倍。

限制：資料與主機規格不同，數值不能與論文直接比；記憶體只有配置量；論文未寫清楚的細節（遷移目標評分權重、整合頻率）以文字描述實作，整合每 5 分鐘一次，遷移次數因此遠多於論文的 3 次。

### 17.6 重現
```bash
python univ_peak.py --gen <gen_univ> --exclude-ids alelyani_repro/exclude_ids.txt --out-model models/peak1h_repro.joblib
python alelyani_repro/run_repro.py --peak-model models/peak1h_repro.joblib   # 約 10 分鐘
python alelyani_repro/plot_repro.py
```
`exclude_ids.txt` = B 用到的 Azure VM + 排程實驗用的 300 台 VM，避免最高值模型看過排程用的資料。

---

## 18. 最終方法：ML×1 放置 + 主機 ML 遷移（四種方法比較，CloudSim 驗證）（2026-12）

### 18.1 比較的四種方法
| 方法 | 放置（D 的 85% 規則用的估計值） | 遷移 |
|---|---|---|
| **ML×1 + 主機 ML** | ML 預測的 VM 一小時峰值（`models/universal_peak1h_d012.joblib`，×1，不乘安全係數） | 主機 ML 預測「這一格 > 85%」的機率 > τ = 0.2 就先搬 |
| ML×1 + 等超載再遷移 | 同上 | 主機上一格負載 > 85% 才搬 |
| ML×1 不遷移 | 同上 | 不遷移 |
| 傳統作法（不用 ML） | 上一格實際負載 | 主機上一格負載 > 85% 才搬 |

遷移的共同規則（`host_ml.py` 的 `run()`）：每台主機每格最多搬 1 台；這一格剛到的 VM、6 格內搬過的 VM 不搬；搬「搬走後主機 ≤ 85%」（主機 ML：搬走後 P ≤ τ）的 VM 中估計最小者，沒有就搬估計最大者（主機 ML：搬走後 P 最低者）；目標是 PE、RAM 夠且加入後估計 ≤ 85% 的最滿主機。Python 版遷移當格生效、不計遷移成本；CloudSim 版（`../sim_migration/`）真的做 live migration，結果逐筆相同（18.5）。

### 18.2 情境（`make_type_scenarios.py`）
每個情境 8 台主機（8 PE × 1000 MIPS、32 GB）、60 台 VM（1/2/4 PE），在 slot 12–83 陸續到達、壽命 12–48 格。8 種負載型別：真實 Azure（整體放大到平均約 62%，形狀不變）；週期、穩定、突發用 B 的產生器公式，漸升、驟升用 B 的 stress 曲線；壓力 = 加壓測資的混合曲線（`make_pressure_cases.py`）；混合 = 每台 VM 從前面 7 種隨機挑一種。各切分彼此不重疊：train 用 Azure 第 0–2 天、val 第 3 天、test1 / test2 / test3 第 4 / 5 / 6 天，B stress 曲線池的種子也分開。

### 18.3 兩個模型
- **VM 一小時峰值（放置用）**：`train_peak_clean.py` 沿用第 16 節 `univ_peak.py` 的演算法與參數重訓，Azure 只用第 0–2 天，讓第 4–6 天的測試不被模型事先看過 → `models/universal_peak1h_d012.joblib`。
- **主機 ML（遷移用）**：預測「這台主機這一格會不會 > 85%」。一筆 = 某情境、某時段、某台主機的 22 個特徵（只用主機上各 VM 過去 12 格的實際負載與主機狀態，不用 VM 層級模型的預測），每種型別 100,000 筆（`placement_study/host_ml_train_rows.csv`）。比較 4 種模型（`placement_study/host_ml_model_metrics.csv`、`host_ml_models.png`，在 val 上算）：

| 模型 | AP（全部型別） | AUC |
|---|---|---|
| 邏輯迴歸 | 0.496 | 0.987 |
| **隨機森林（100 棵樹）** | **0.649** | 0.989 |
| 梯度提升樹 | 0.641 | 0.992 |
| 神經網路（MLP） | 0.621 | 0.991 |

  採用隨機森林 → `models/host_ml_best.joblib`。CloudSim 讀的是 `cloudsim_migration_ref.py export-model` 匯出的純文字版（`sim_migration/models/host_rf.txt.gz`），Java 重算的機率與 scikit-learn 逐位元相同。
- **門檻 τ = 0.2**：在 val 上決定，test1–3 沒有參與。`host_ml.py select` 以「遷移次數不超過等超載再遷移的 1.1 倍」為條件選出 0.3（`models/host_ml_best.json`）；在 val 上改用 ML 峰值放置比較 0.1 / 0.2 / 0.3，0.2 的高負載率比 0.3 低、遷移次數比 0.1 少約三成，所以四種方法比較時用 0.2。

### 18.4 結果（CloudSim，test1–3 各 160 個情境）
| 方法 | 高負載率 test1 / test2 / test3 | 每個情境遷移次數 | 拒絕率 | 平均使用主機數 |
|---|---|---|---|---|
| **ML×1 + 主機 ML** | **0.1030 / 0.1122 / 0.0815%** | 1.01 | 2.09% | 5.45 |
| ML×1 + 等超載再遷移 | 0.1234 / 0.1375 / 0.1080% | 0.78 | 2.09% | 5.45 |
| ML×1 不遷移 | 0.2370 / 0.2923 / 0.2161% | 0 | 2.05% | 5.44 |
| 傳統作法 | 0.2404 / 0.2727 / 0.2277% | 1.68 | 1.78% | 5.36 |

高負載率 = 實際 CPU 負載 > 85% 的（主機, 時段）佔全部（主機, 時段）的比例，8 種型別各算一次再平均。
- 主機 ML 在三組測試資料都最低：比等超載再遷移低 17–25%、比不遷移低 57–62%、比傳統作法低 57–64%；7 種有高負載的型別裡也都最低（穩定型別四種方法都是 0）。
- ML×1 不遷移的高負載率和傳統作法差不多，但完全不用遷移；傳統作法每個情境搬 1.68 次，比主機 ML 還多。
- 代價：ML×1 的三種方法拒絕率比傳統作法高約 0.3 個百分點、多用約 0.08 台主機。
- 圖與數字表：`../sim_migration/figures/`（`python tools/plot_cloudsim_results.py`）。

### 18.5 CloudSim 驗證（`../sim_migration/`）
- 480 個情境 × 4 種方法 = 1,920 次 CloudSim 模擬，與不用 CloudSim 的同一套迴圈、與 Python 的 `run()` 比對：放置、每一次遷移（時段、VM、來源、目標）與全部指標 **1,920 / 1,920 相同**，沒有遷移失敗或延遲。
- 不開遷移時，`sim_migration` 與原本的 `sim/` 輸出逐位元相同。
- CloudSim Plus 8.5.7 的 live migration 有三個問題（VM 搬完後不會離開、RAM 帳目、PE 狀態），以及原版模擬器在主機很滿時的兩個時段問題，處理方式見 `../sim_migration/README_migration.md`。

### 18.6 重現
```bash
# 情境（需要 azure_subset/，見第 2 節）
python make_type_scenarios.py --split train --n 50 --out placement_study/types
python make_type_scenarios.py --split val   --n 12 --out placement_study/types
for s in test1 test2 test3; do python make_type_scenarios.py --split $s --n 20 --out placement_study/types; done
# 兩個模型
python train_peak_clean.py --gen <gen_univ> --azure azure_subset   # → models/universal_peak1h_d012.joblib
python host_ml.py collect --split train --n 50
python host_ml.py collect --split val --n 12
python host_ml.py train                                            # → models/host_ml_candidates/、host_ml_model_metrics.csv
python host_ml.py select                                           # → models/host_ml_best.joblib
python host_ml.py test --split test1 --n 20                        # 四種方法的 Python 結果
# CloudSim 對照資料 → ../sim_migration/models、../sim_migration/testdata
python cloudsim_migration_ref.py export-model
python cloudsim_migration_ref.py data --n 20
python cloudsim_migration_ref.py ref --jobs 2                      # 約 5 分鐘
python cloudsim_migration_ref.py probe --n 2
```
接著在 repo 根目錄執行 `powershell -ExecutionPolicy Bypass -File .\sim_migration\test_migration.ps1`（約 3–5 分鐘），再在 `sim_migration` 裡執行 `python tools/plot_cloudsim_results.py`。

---

## 參考文獻

- Alelyani, A., Datta, A., & Hassan, G. M. (2026). A machine learning technique for optimizing virtual machine placement in data-centres. *Journal of Cloud Computing*, 15, 37.
- Cortez, E. et al. (2017). Resource Central: Understanding and predicting workloads for improved resource management in large cloud platforms. *SOSP*.（Azure 公開資料集系列的原始論文）
- Microsoft Azure Public Dataset V2：https://github.com/Azure/AzurePublicDataset
- 全組專案（A 的模擬器、B 的測資、同學的 multiscale）：Machine-Learning-For-VM-Allocation（main）
