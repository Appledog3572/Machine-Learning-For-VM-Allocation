# Azure V2 真實尖峰留出測資

資料改編自 Microsoft Azure Public Dataset V2 的第 12 個 CPU 分檔，依 [CC BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE) 提供。原始區間為 Azure 相對時間戳 147,300–154,800 秒，共 26 個五分鐘時段。來源 VM 的匿名 ID 和對應案例記在 `sources.json`。每組的 ID 依序對應 `vm01` 至 `vm04`，共 48 台，與專案既有 Azure 樣本的 55 台沒有重疊。[官方下載分檔](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vm_cpu_readings_vm_cpu_readings-file-12-of-195.csv.gz)

從窗口第一個時段遇到的最多 40,000 台非既有 VM 中，保留 39,446 台有 26 筆連續有效讀值的 VM，以固定亂數種子 20261124 排序，挑出 12 個同時間戳的尖峰案例。前 6 組常駐 VM 在到達前第 3 至第 1 段已升高至少 3 個百分點，後 6 組兩端差值在 ±3 個百分點內。各組選出一台尖峰常駐 VM、兩台較低負載的常駐 VM，以及一台高利用率的到達 VM。篩選要求尖峰常駐 VM 與新 VM 的上一段合計估計介於 2,800～3,350 MIPS，到達當段的實測合計至少 3,450 MIPS。選樣在推論前固定。

每組三台 4 核主機，前三台 VM 是 3 核，新到達的 `vm04` 是 1 核。沿用專案三個 CSV 欄位。CPU 利用率保留原始連續變化，依 `平均 CPU 百分比 × 模擬核心數 × 1,000 ÷ 100` 換算後取整數 MIPS。模擬 VM 依各組的 `start_slot` 隨序到達，回放時段 `t` 取自原始時間戳 `147300 + 300 × t`。每台都有到達前 12 段歷史。主機規格、VM 規格和模擬到達安排由專案設定。這批樣本刻意包含可比較尖峰，適合測試策略在尖峰下的表現。
