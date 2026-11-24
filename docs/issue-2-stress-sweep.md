# Issue #2｜擴充壓力測資與留出測試

## 測試設計

每個種子產生 27 種組合，組合和種子共同決定亂數序列。用 101、102 的 54 組資料訓練同一個短長期特徵模型，留出 201、202 的另外 54 組。模型沿用 3 最近鄰及既有特徵，使用合併的訓練資料估計特徵尺度。預測時從每台 VM 最近 12 段取特徵。兩種放置策略共用主機、到達順序、容量限制及 85% 門檻。

| 變因 | 設定 |
| --- | --- |
| 常駐 VM 的尖峰 CPU 需求 | 低 2,460～2,510、中 2,635～2,685、高 2,820～2,910 MIPS，再加最多 ±10 MIPS 波動 |
| 升載所需時間 | 0、2 或 4 段，涵蓋突發、快速和緩慢升載 |
| 重疊方式 | 尖峰起點在目標 VM 到達前 1 段、到達當段或到達後 1 段。尖峰持續 3 段。 |

每組有 4 台四核心主機、3 台三核心常駐 VM 和 4 台依序到達的單核心 VM。每台保留 12 段到達前歷史。針對每次單核心 VM 到達，檢查放置後連續 4 段。基準選中的主機在其中任一段超過 85%，且當下有另一台符合容量限制的主機在這四段均不超標，就算一次可避免事件。要計為避開，ML 必須成功放置該 VM，且其主機四段均未超標。另外以完整回放檢查高負載主機時段，涵蓋較早的放置在稍後才引發的尖峰。

## 結果

共跑完 108 次 CloudSim Plus 模擬。基準有 **24 次可避免放置**，新模型改選主機並避開其中 **7 次（29.2%）**。

| 留出情境 | 可避免次數 | ML 避開次數 |
| --- | ---: | ---: |
| 尖峰在到達當段，快速升載 | 4 | 4 |
| 尖峰在到達當段，緩慢升載 | 4 | 3 |
| 尖峰在到達當段，突發 | 4 | 0 |
| 尖峰在到達後一段，合計三種速度 | 12 | 0 |
| 尖峰在到達前一段，合計三種速度 | 0 | 0 |

按尖峰幅度彙整，ML 在中幅度避開 3/12 次、高幅度避開 4/12 次。低幅度下基準沒有出現可避免事件。

| 全模擬指標 | 上一時段基準 | 短長期特徵模型 |
| --- | ---: | ---: |
| 高負載主機時段 | 72 / 10,368（0.694%） | 54 / 10,368（0.521%） |
| 平均使用主機數 | 2.9375 | 2.9375 |
| 放置失敗 | 0 / 378 | 0 / 378 |

7 次改選各少了 3 個高負載時段。有一個額外的高負載案例發生在 `seed_202/medium_fast_early`。模型在時段 24 把 `vm04` 放到 `h02`，該主機於 29～31 段出現 3 個高負載時段。基準把 `vm04` 放在 `h01`，全程沒有高負載。合計淨少 18 個高負載時段（25%）。結果適用於這批合成留出情境。

## 重跑

從專案根目錄執行。保留原有 `--stress` 測資，擴充版輸出到 `out/issue2-sweep`。

```powershell
$root = 'out/issue2-sweep'
python B_VM測資/generate.py --stress-sweep --seeds 101 102 201 202 --output "$root/data"
$data = "$root/data/stress_sweep"
$train = @(101,102 | ForEach-Object {
    Get-ChildItem "$data/seed_$_" -Directory | Sort-Object Name |
        ForEach-Object { $_.FullName }
})
foreach ($seed in 201,202) {
    foreach ($case in Get-ChildItem "$data/seed_$seed" -Directory) {
        $inputDir = "$data/seed_$seed/$($case.Name)"
        $out = "$root/results/seed_$seed/$($case.Name)"
        $prediction = "$out/multiscale/predictions.csv"
        python tools/ml_predictions.py $inputDir $prediction --model multiscale --train @train
        .\run.ps1 -Data $inputDir -Policy load-prev -Out "$out/prev" -Replay replay.json
        .\run.ps1 -Data $inputDir -Policy load-ml -Predictions $prediction -Out "$out/multiscale" -Replay replay.json
    }
}
python tools/score_stress_sweep.py $data "$root/results" --seeds 201 202
```
