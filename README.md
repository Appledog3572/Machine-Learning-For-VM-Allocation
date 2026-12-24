# Machine-Learning-For-VM-Allocation

用機器學習預測 VM 與主機的負載，決定 VM 放在哪台主機、什麼時候遷移，目標是減少主機高負載（實際 CPU 超過容量 85%）。實驗在模擬器上進行，使用 Azure 公開的 VM 紀錄與合成測資。

## 從哪裡開始看

| 想知道 | 看這裡 |
| --- | --- |
| 方法做了什麼、資料從哪來、怎麼訓練與挑選 | [ml_migration/METHOD.md](ml_migration/METHOD.md) |
| 實驗結果 | [ml_migration/README.md](ml_migration/README.md) |
| 簡報 | [slides/](slides/) |

## 資料夾

| 資料夾 | 內容 |
| --- | --- |
| [B_VM測資/](B_VM測資/) | 測試資料與產生器 |
| [sim/](sim/) | CloudSim Plus 模擬器（放置），用法見本頁下半部 |
| [ml_prediction/](ml_prediction/README.md) | CPU 需求與主機風險的預測模型 |
| [sim_migration/](sim_migration/README_migration.md) | 加入 VM 遷移的模擬器 |
| [ml_migration/](ml_migration/README.md) | 改良的放置與遷移方法、大規模實驗與結果 |
| [dashboard/](dashboard/) | 回放放置與遷移過程的網頁 |
| [tools/](tools/) | 產生預測、評估與作圖的小工具 |
| [docs/](docs/) | 早期的放置實驗紀錄 |

---

# A：CloudSim Plus 模擬環境

Java 模擬器：讀 B 的三個 CSV（`hosts.csv`、`vms.csv`、`workload.csv`），在 CloudSim Plus 8.5.7 建立資料中心，
用可抽換的放置策略放 VM，回放實際 CPU 負載，輸出放置結果與指標。

## 快速開始（Windows / PowerShell）

需要 JDK 17+。沒有 Maven 的話 `setup.ps1` 會把 Maven 3.9.9 下載到 `.tools/`（已 gitignore）。

```powershell
.\setup.ps1                                   # 建置並跑 5 個單元測試
.\run.ps1 -Data B_VM測資\data\azure_v2_5vm -Policy first-fit
.\run.ps1 -Data B_VM測資\data\periodic\seed_11 -Policy load-prev -Out out\periodic_11\load-prev
```

`-Policy`：`first-fit`、`best-fit`、`load-prev`（上一時段估計）、`load-ml`（讀 C 的預測 CSV，必須搭配 `-Predictions`）。
預設輸出到 `sim/out/<policy>/`；批次實驗請用 `-Out` 給每組（情境×種子×策略）獨立資料夾。

`sim/target/pred-test.csv` 是單元測試專用的單列樣本。跑完整情境時，`-Predictions` 要指向該情境的完整預測 CSV。模擬器會查詢新 VM 和候選主機上既有 VM 的需求。

以下以 Azure 50 台樣本訓練 CPU 趨勢回歸，為另一組 Azure 5 台樣本生成 60 筆預測。腳本需要 Python 3.10 以上。

```powershell
python tools/ml_predictions.py B_VM測資/data/azure_v2_5vm out/predictions/azure_v2_5vm.csv --train B_VM測資/data/azure_v2_50vm
.\run.ps1 -Data B_VM測資\data\azure_v2_5vm -Policy load-ml -Predictions out\predictions\azure_v2_5vm.csv -Out out\azure_v2_5vm\load-ml
```

回歸模型使用 `t-3` 至 `t-1` 的 CPU 利用率趨勢，預測下一段需求，每台 VM 的整個執行期都有輸出。合成測資可用同情境的其他種子訓練。若只需驗證 CSV 串接，可用 `python tools/baseline_predictions.py <情境資料夾> <輸出csv>` 產生上一時段基準。

## 輸入與模擬對照（依 B 的交接文件）

| CSV | CloudSim Plus | 做法 |
| --- | --- | --- |
| `hosts.csv` | `HostSimple` | 每列一台，`pes` 個 `PeSimple(mips_per_pe)`，RAM = `ram_mib` |
| `vms.csv` | `VmSimple` + 自訂 `VmAllocationPolicyAbstract` | 到達 `start_slot×300` 秒；`setLifeTime((end-start)×300)`，`end_slot×300` 秒釋放 |
| `workload.csv` | `CloudletSimple` + `SlotUtilizationModel`（`setUtilizationModelCpu`） | 每台 VM 一個 Cloudlet；比例 = `actual_cpu_mips/(pes×mips_per_pe)`，每 300 秒一段維持定值 |

- 時間：模擬第 0 秒 = 時段 0；`Datacenter` 排程間隔 300 秒。事件最小間隔設為 1 ms（CloudSim 預設 0.1 秒會讓到達變成 3600.1）。
- 同一時段到達的 VM 依 `vms.csv` 順序逐台放置，每台放完才放下一台（Azure 的 vm01→vm05）。
- 可行性（RAM / PE / MIPS）由 CloudSim 的 `Host.isSuitableForVm` 檢查，只有可行主機才交給策略；全都不可行 → VM 被拒絕。
- **不會偷看未來**：策略只能透過 `DemandEstimator.estimate(vm, t)` 取得估計值，`PreviousSlot` 只讀 `t-1`；
  `PredictionCsv` 只查 `(vm_id, target_time_slot)`，缺列直接丟例外而不是靜默補值。

## 交給其他人的接口

- **D（放置策略）**：實作 [`PlacementPolicy`](sim/src/main/java/vmalloc/PlacementPolicy.java)
  （`choose(Request)` 收到已通過容量檢查的候選主機，依 `hosts.csv` 順序，附各主機的常駐 VM 與已保留 MIPS），
  再到 [`Policies.byName`](sim/src/main/java/vmalloc/Policies.java) 註冊名稱。目前的四個策略是**參考實作**
  （first-fit、best-fit = 放完後剩餘名目 CPU 最少、85% 估計負載規則），D 可直接取代。
- **C（預測）**：輸出 `vm_id,target_time_slot,predicted_cpu_mips`，涵蓋每台 VM 的 `[start_slot, end_slot)` 全部時段
  （放置時需要新 VM 與主機上既有 VM 在時段 t 的估計）。
- **E（實驗）**：每次執行輸出到 `--out` 資料夾：

| 檔案 | 內容 |
| --- | --- |
| `placements.csv` | `policy,vm_id,arrival_slot,sim_time_s,host_id,estimated_cpu_mips,status`（`rejected` 時 host 為空；`first-fit/best-fit` 不用估計值，欄位留空） |
| `events.csv` | 放置 / 釋放 / 拒絕事件與模擬時間 |
| `cloudlet_utilization.csv` | 每台 VM 每時段第一次由 CPU 負載模型讀到的比例與 MIPS |
| `host_slots.csv` | 每台主機每時段：實際需求、容量、VM 數、是否 >85% |
| `summary.csv` | `failure_rate`、`high_load_ratio`、`avg_hosts_in_use`（定義同 HackMD） |

| `replay_<策略>_<日期時間>.json` | 單次實驗的完整回放紀錄（規格、每台 VM 的實際負載、放置決策與候選主機的估計負載、事件、每台主機每時段負載、摘要），供 dashboard 使用。預設檔名帶時間，重跑不會覆蓋；用 `-Replay <名稱>` 可自訂（同名才會覆蓋） |

`host_slots.csv` 與 `summary.csv` 是用「放置結果 + 實際 workload」事後計算，不用預測值；時段範圍為 `[最小 start_slot, 最大 end_slot)`。

## C：ML 預測與遷移（`ml_prediction/`、`sim_migration/`）

- `ml_prediction/`：VM 負載預測模型、主機 ML（預測主機下一格會不會超載），以及 Python 版的放置 / 遷移模擬，說明見 [`ml_prediction/README.md`](ml_prediction/README.md)。
- `sim_migration/`：`sim/` 的複本加上 VM 遷移（CloudSim live migration），比較四種方法：ML×1 + 主機 ML、ML×1 + 等超載再遷移、ML×1 不遷移、傳統作法（上一格放置 + 等超載再遷移）。不加 `--migrate` 時和 `sim/` 的輸出逐位元相同。
- 跑完整比較：`powershell -ExecutionPolicy Bypass -File .\sim_migration\test_migration.ps1`（約 3–5 分鐘），畫圖：在 `sim_migration` 裡 `python tools\plot_cloudsim_results.py`。說明見 [`sim_migration/README_migration.md`](sim_migration/README_migration.md)。

## Dashboard（回放實驗紀錄）

[`dashboard/index.html`](dashboard/index.html) 是單一 HTML 檔，不需要 server 或網路：用瀏覽器直接開，
把某次實驗輸出的 `replay_*.json` 拖進去（可一次拖入多個，用右上角下拉選單切換並看「策略比較」表）。

- 播放 / 暫停 / 拖曳時段 / 跳到上一個或下一個 VM 到達的時段；也可點圖表直接跳到該時段。
- 主機目前負載（含 85% 門檻）、本時段放置決策（各候選主機放置後的估計負載與最終選擇，對照該 VM 的實際需求）、
  各主機負載曲線、VM 生命週期與所在主機、單台 VM 的 CPU 歷史與放置時的估計值、事件紀錄。
- 畫面只讀 `replay.json`，不重新跑模擬；要看新結果就重跑一次實驗再載入新的檔案。

```powershell
.\run.ps1 -Data B_VM測資\data\periodic\seed_11 -Policy load-prev -Out out\p11\load-prev
# 然後在瀏覽器開啟 dashboard\index.html，拖入 out\p11\load-prev\ 裡的 replay_*.json
```

`replay.json` 是 version 1 格式；頂層欄位為 `policy, data, slotSeconds, threshold, firstSlot, lastSlot, hosts, vms,
placements, events, hostSlots, summary`。未使用估計的策略（first-fit / best-fit）其估計值為 `null`。

## 驗收（B 文件的 Azure vm01）

`SimulatorTest.azureVm01AcceptanceRun` 自動檢查：時段 12（3600 s）放置、負載模型回傳 **0.260**；時段 13（3900 s）回傳 **0.222**；
7200 s 釋放且 Host 與放置時相同；`small/vm01` 的「沿用上一時段」估計為 700、Azure 為 256。

## 已知限制 / 注意

- 目前 `small`、Azure、各合成資料集（兩台 4 核主機、5 台 VM）在四種策略下的 `high_load_ratio` 幾乎都是 0、放置也大多相同，
  這是資料規模造成的，策略差異要等 B 放大 VM 數才看得出來。
- 「best-fit」的剩餘容量用 VM 的**名目**規格（核心數×MIPS）計算，不是實際負載。如果 D 想用別的定義，改 `Policies.BestFit`。
- Cloudlet 長度設得遠大於生命週期，Cloudlet 由 lifetime 結束而非自然完成；CloudSim 內部的進度/能耗統計因此不具意義，
  指標請以輸出的 CSV 為準。
- 只支援初始放置（無遷移）。
