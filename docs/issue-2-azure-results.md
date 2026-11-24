# Issue #2｜Azure 真實 CPU 紀錄回放

兩種策略共用 CloudSim Plus 的放置規則和 85% 門檻。上一時段基準使用 `t-1`；短長期模型使用最近 12 段的 CPU 利用率，預測 `t`。CPU 需求以 Azure 五分鐘平均利用率換算成模擬 MIPS。VM 容量、主機容量和放置時刻依各情境設定。

## Azure 50 台版

短長期模型以 Azure 5 台版訓練，50 台版作為 VM 身分互斥的測試集。兩批資料的原始時間有重疊。對 50 台版的每次到達，從基準回放取得當時符合容量限制的候選主機，再用當段的實際 CPU 需求回算各候選放入新 VM 後的負載。

| 指標 | 上一時段 | 短長期模型 |
| --- | ---: | ---: |
| 全執行期 MAE（MIPS，1,200 筆） | 37.15 | 33.31 |
| 到達時段 MAE（MIPS，50 筆） | 40.82 | 34.99 |
| 高負載主機時段 | 0 / 726 | 0 / 726 |
| 平均使用主機數 | 14.8182 | 14.8182 |
| 放置失敗 | 0 / 50 | 0 / 50 |

兩種策略的 50 次主機選擇完全相同，觀察到最高的主機負載為 1,766 / 4,000 MIPS（44.15%）。所有可行候選的當段回算值都低於 85%，因此這組有 **0 次可避免的高負載放置**。

## 48 台新 VM 的尖峰留出測試

從 Azure V2 第 12 分檔的較晚時段擷取 12 組，每組 4 台、每台到達前 12 段歷史。模型以既有 Azure 50 台版訓練，留出 VM 身分和原始時段都與訓練資料分開。選樣刻意保留基準可能超過 85% 而有其他可行主機的到達事件。適用於尖峰壓力比較。[來源、挑選條件與三個 CSV](../B_VM測資/data/azure_v2_peak_holdout/README.md)

| 指標 | 上一時段 | 短長期模型 |
| --- | ---: | ---: |
| 基準 12 次可避免事件中，當段仍超過 85% | 12 | 10 |
| 高負載主機時段 | 36 / 504（7.14%） | 29 / 504（5.75%） |
| 平均使用主機數 | 2.7857 | 2.7857 |
| 放置失敗 | 0 / 48 | 0 / 48 |

同一可避免事件以 VM 到達當段判斷。基準選中的主機實測超過 3,400 MIPS，且候選中有容量足夠的主機可維持在門檻內。模型須成功改選且當段實測不越線才算避開。提早升載組避開 2/6，短期端點近似平穩組避開 0/6。整段回放淨少 7 個高負載時段。

| 改選案例 | VM 到達時段 | 基準主機及放置後實際負載 | 模型所選主機及放置後實際負載 | 模型對原主機的估計 |
| --- | ---: | --- | --- | ---: |
| case_01 | 19 | h01，3,568 MIPS | h02，2,443 MIPS | 2,342.17 MIPS |
| case_06 | 18 | h01，3,575 MIPS | h03，2,393 MIPS | 2,251.67 MIPS |

這兩次改選是因為候選的預估負載排名改變。模型對原主機的負載估計仍低於 3,400 MIPS，因此目前的實證支持策略在部分案例改選有效，也顯示原主機尖峰仍被低估。樣本以尖峰篩選，避開比例無法外推至一般 Azure 工作負載。

## 重跑留出測試

```powershell
$train = 'B_VM測資/data/azure_v2_50vm'
$suite = 'B_VM測資/data/azure_v2_peak_holdout'
foreach ($case in Get-ChildItem $suite -Directory -Filter 'case_*') {
    $data = "$suite/$($case.Name)"
    $out = "out/issue2-azure/peak-results/$($case.Name)"
    $prediction = "$out/multiscale/predictions.csv"
    python tools/ml_predictions.py $data $prediction --model multiscale --train $train
    .\run.ps1 -Data $data -Policy load-prev -Out "$out/prev" -Replay replay.json
    .\run.ps1 -Data $data -Policy load-ml -Predictions $prediction -Out "$out/multiscale" -Replay replay.json
}
```

從 `replay.json` 查詢 `vm04` 的放置與候選主機。用 `host_slots.csv` 對照同一時段實際負載，並用 `summary.csv` 加總 12 組高負載時段。
