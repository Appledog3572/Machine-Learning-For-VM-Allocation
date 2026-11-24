# B 測資交接｜VM 放置模擬與 CPU 預測

**A 和 C 先用 `data/small/` 串接。** 這組資料可以手算核對。跑通後，每次實驗只要換資料夾，三個 CSV 的讀法相同。以下路徑都從組員收到的 `B_VM測資/` 資料夾開始。

## 測資放在哪裡

| 用途 | 資料夾 | 內容 |
| --- | --- | --- |
| 串接與除錯 | `data/small/` | 2 台主機、5 台 VM，分批到達，CPU 需求呈階梯狀。 |
| 合成實驗 | `data/steady/`、`data/periodic/`、`data/bursty/` | 分別為平穩、週期性、突發負載。每個情境下都有 `seed_11/`、`seed_22/`、`seed_33/`。 |
| 放置壓力測資 | `data/stress/ramp/`、`data/stress/sudden/` | 有前兆與突發尖峰。各有種子 11、22、33。每組 4 台主機、7 台 VM，保留每台到達前 12 段歷史。 |
| 真實負載回放 | `data/azure_v2_5vm/` | 5 台 Azure VM，每台 24 筆連續的五分鐘 CPU 紀錄。前 12 筆供預測，後 12 筆用於模擬與評分。 |
| 擴充真實負載回放 | `data/azure_v2_50vm/` | 另外 50 台 Azure VM，分 10 批到達。每台 12 筆歷史、24 筆執行期，共 1,800 筆。三個 CSV 可直接使用同一套讀取程式。 |

例如比較週期性負載、種子 11 下的四種放置策略，四次都讀 `data/periodic/seed_11/` 裡的同一組檔案。合成資料可在 `B_VM測資/` 下執行 `python generate.py --seeds 11 22 33` 重建。

兩套 Azure 樣本都用官方五分鐘平均 CPU 使用率換算 MIPS。主機與 VM 規格、模擬到達與結束時間由本組設定。每組的來源分檔、選樣方式和 Azure 匿名 ID 對照表都在該組資料夾的 `README.md`。兩組的 `vm01` 對應不同 Azure VM，請連同資料夾名稱識別。[Microsoft Azure VM Traces V2 資料說明](https://github.com/Azure/AzurePublicDataset/blob/master/AzurePublicDatasetV2.md)

### 50 台擴充版怎麼跑

- **A** 載入 22 台四核心主機。時段 12–21 每段到達 5 台 VM，每台執行 24 段。第一批在時段 36 釋放，最後一批在時段 45 釋放。同批依 VM 編號順序放置，四種策略使用相同輸入與順序。
- **C** 對每台 VM 按自己的 `start_slot` 回推 12 段。例如最後一批第 21 段到達，取第 9–20 段預測第 21 段。測試共 600 筆到達前歷史及 1,200 筆執行期觀測。
- **串接驗收** 用擴充版的 `vm01`。上一時段基準在時段 12 應給 **161 MIPS**。放置後，模型回放的實際需求為 **163 MIPS**，時段 13 為 **158 MIPS**。以下文末的 5 台版案例驗收時，請切回 `data/azure_v2_5vm/`。

## 合成壓力測資與驗收

每台主機 4 核、每核 1,000 MIPS，85% 門檻為 3,400 MIPS。三台 3 核的常駐 VM 在時段 12、13、14 依序到達，於時段 56 離開。四台 1 核的新 VM 在時段 24、27、30、33 依序到達，各執行 16 段。兩種情境按種子配對，使用相同的背景負載與連續三段尖峰。有前兆版在尖峰前 2～3 段逐步升載，突發版維持平常波動直到尖峰開始。尖峰與前兩次新 VM 到達中的一次重疊，其他到達用來觀察背景決策。

從專案根目錄重建測資並重跑其中一組：

```powershell
python .\B_VM測資\generate.py --stress --seeds 11 22 33
.\run.ps1 -Data B_VM測資\data\stress\ramp\seed_11 -Policy load-prev -Out out\stress\ramp\seed_11\load-prev -Replay verification.json
```

六組均已用 CloudSim Plus 的 `load-prev` 實跑。每組有 **1 次可避開的高負載放置**、3 個高負載主機時段，7 台 VM 全數放置成功。下表在有前兆與突發版皆成立。備選值使用該次放置前的主機狀態，加上新 VM 的實際需求回算。

| 種子 | 到達時段 / VM | 基準選到的主機與三段實際需求（MIPS） | 可行備選與三段需求（MIPS） |
| --- | --- | --- | --- |
| 11 | 27 / vm05 | h02，3,671 / 3,664 / 3,670 | h03，2,847 / 2,849 / 2,857 |
| 22 | 24 / vm04 | h01，3,555 / 3,555 / 3,556 | h02，2,923 / 2,924 / 2,931 |
| 33 | 24 / vm04 | h01，3,611 / 3,635 / 3,622 | h02，2,916 / 2,938 / 2,930 |

**A、D** 用 `verification.json` 的 `placements[].candidates` 確認備選主機在放置當下符合資源限制，並對照 `host_slots.csv` 確認已選主機的回放值。**C** 要為到達的 VM 與候選主機上的既有 VM 提供目標時段預測，每筆只用該 VM 的 `t-12` 到 `t-1`。**E** 用同一份測資比較 `load-ml` 與 `load-prev` 的放置、實際負載、高負載比例、平均使用主機數與放置失敗率。表中備選負載用於事後驗收，模型成效要用 C 的預測另跑比較。

## 三個 CSV 怎麼讀

| 檔案 | 一列代表什麼 | 欄位與單位 |
| --- | --- | --- |
| `hosts.csv` | 一台可放置 VM 的主機 | `host_id` 是主機代號。`pes` 是處理核心數，`mips_per_pe` 是每核心的 MIPS，`ram_mib` 是記憶體容量（MiB）。 |
| `vms.csv` | 一台 VM 的生命週期與規格 | `vm_id` 是 VM 代號。`start_slot` 是到達時段，`end_slot` 是第一個已離開的時段。`pes`、`mips_per_pe`、`ram_mib` 的單位同上。 |
| `workload.csv` | 一台 VM 在一個時段的實際 CPU 需求 | 用 `vm_id` 對應 VM 規格，以 `(vm_id, time_slot)` 查單筆。`actual_cpu_mips` 是整台 VM 的需求，已合計所有核心。 |

每個時段是 **5 分鐘**。以 `small/vm01` 為例，規格是 1 核 × 1,000 MIPS、2,048 MiB RAM，到達時段為 20，結束時段為 50。資料從第 8 段開始，**8–19 是到達前歷史，20–49 是執行期，第 50 段釋放資源**。

## A｜CloudSim Plus 怎麼用

這三個 CSV 是本組的輸入格式。A 在 Java 的模擬入口讀取同一資料夾的三檔，依下表建立模擬物件。

| 輸入 | CloudSim Plus 元件 | 接法 |
| --- | --- | --- |
| `hosts.csv` | `Host` | 每列建立一台主機，按 `pes` 與 `mips_per_pe` 建立處理核心並配置 RAM。保留 `host_id` 和模擬主機的對照，供放置結果查詢。 |
| `vms.csv` | `Vm`、`VmAllocationPolicy` | 每列建立一台 VM，依到達時間提交，由放置策略選 Host；在 `end_slot` 結束工作並釋放資源。 |
| `workload.csv` | `Cloudlet`、CPU `UtilizationModel` | 每台 VM 綁定一個涵蓋執行期、使用該 VM 核心數的 Cloudlet。透過 `setUtilizationModelCpu` 掛上負載模型，依模擬時間取當段的需求比例，段內維持固定值。 |

[CloudSim Plus 官方白皮書](https://github.com/cloudsimplus/cloudsimplus-whitepaper) · [Cloudlet CPU 負載模型介面](https://javadoc.io/static/org.cloudsimplus/cloudsimplus/8.5.7/org/cloudsimplus/cloudlets/Cloudlet.html)

1. 用 `hosts.csv` 建立主機，用 `vms.csv` 排定事件。若模擬時鐘以秒計，到達時間是 `start_slot × 300`，離開時間是 `end_slot × 300`。
2. 到達時可把前 12 段提供給預測流程。計算主機負載時，只加總已放在該主機且滿足 `start_slot <= t < end_slot` 的 VM。到達前的 12 段只供查詢。
3. 先用截至 `t-1` 已知的資料或 C 的預測選主機，完成放置後才回放時段 `t` 的實際需求。若模擬器需要 0～1 的 CPU 使用比例，使用 `actual_cpu_mips / (pes × mips_per_pe)`，分母取該 VM 的規格。
4. Azure 五台 VM 都在時段 12 到達。各策略使用相同的到達順序，例如 `vm01` 到 `vm05`，每放完一台就更新主機剩餘容量。

## C｜怎麼切出 12 段歷史

先選定同一個情境、種子和 VM，再按 `time_slot` 排序。要預測時段 `t`，依序取 **`t-12` 到 `t-1` 共 12 筆**作為輸入。時段 `t` 的 `actual_cpu_mips` 留作答案。下一時段將視窗向前移一格。輸出交給放置策略的欄位為 `vm_id,target_time_slot,predicted_cpu_mips`。訓練與測試依目標時段先後切分，避免未來資料進入訓練。

| 可直接核對的案例 | 第一個預測目標 | 可讀的歷史 | 「沿用上一時段」預測 | 事後核對的實際值 |
| --- | --- | --- | --- | --- |
| `small/vm01` | 20 | 8–19 | 700 MIPS | 800 MIPS |
| `azure_v2_5vm/vm01` | 12 | 0–11 | 256 MIPS | 260 MIPS |

## A 的串接驗收｜用 Azure 的 vm01 跑一次

選 `data/azure_v2_5vm/` 和「沿用上一時段」策略。以模擬開始為第 0 秒。請從放置事件取得估計值，從已放置的 VM 取得 Host，並在 Cloudlet 執行期間記錄 CPU 負載模型實際回傳的比例。用下表對照執行紀錄。

| 觀察點 | 預期在模擬中看到的結果 |
| --- | --- |
| 時段 0–11，前 3,600 秒 | 可讀到 12 筆歷史。第 11 段是 256 MIPS。此時 `vm01` 尚未放到任何 Host。 |
| 時段 12，從第 3,600 秒開始 | 放置策略取得 **256 MIPS** 作為估計值。放置成功後，記下 `vm01` 實際綁定的 `host_id`。Cloudlet 的 CPU 負載模型回傳 **0.260**，即 1,000 MIPS 容量下的 **260 MIPS** 需求。 |
| 時段 13，從第 3,900 秒開始 | 同一個 Cloudlet 的 CPU 負載模型回傳 **0.222**，對應 CSV 的 **222 MIPS**。連續兩段的變化可驗證模擬時鐘確實推進了負載回放。 |
| 時段 24，第 7,200 秒 | `end_slot` 生效，`vm01` 已結束。驗收時確認該 VM 的資源已釋放。 |

其中 **0.260 與 0.222 都是該 Cloudlet 對 VM 容量的需求比例**。同一台 Host 還可能承載其他 VM，核對時請使用 `vm01` 的 Cloudlet 紀錄。
