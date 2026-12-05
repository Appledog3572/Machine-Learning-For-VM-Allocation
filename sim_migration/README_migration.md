# sim_migration：讓 CloudSim 模擬器支援 VM 遷移

`sim/`（A 的 CloudSim Plus 模擬器）的複本，加上「每格一次的 VM 遷移」，用來比較 C 部分的四種方法。**不加 `--migrate`（也不加 `--exact-slots`）時，跑法與所有輸出檔都和原本的 `sim/` 一模一樣**（測試第 3 步逐位元比對）。之後若要併回 `sim/`，只要把 `src/` 底下的檔案複製過去。

## 比較的四種方法

| 代號 | 方法 | 放置 | 遷移 |
|---|---|---|---|
| `mlp1_clf` | ML×1 + 主機 ML | ML 預測的 VM 一小時峰值（×1） | 主機 ML 預測這一格超載的機率 > τ = 0.2 就先搬 |
| `mlp1_mig` | ML×1 + 等超載再遷移 | 同上 | 主機上一格負載 > 85% 才搬 |
| `mlp1` | ML×1 不遷移 | 同上 | 不遷移 |
| `lp_mig` | 傳統作法（不用 ML） | 上一格實際負載 | 主機上一格負載 > 85% 才搬 |

四種方法的放置都用 D 的 85% 規則：估計每台 VM 的負載，挑「放進去後估計負載 ≤ 85% 且最接近 85%」的主機（都超過就挑最低的）；差別只在估計值。遷移規則見下一節。

結果（CloudSim，480 個測試情境 = 3 組測試資料 × 8 種負載型別 × 20 個；每台主機 8 PE、每個情境 8 台主機、60 台 VM）：

| 方法 | 高負載率 test1 / test2 / test3 | 每個情境遷移次數 | 拒絕率 | 平均使用主機數 |
|---|---|---|---|---|
| ML×1 + 主機 ML | **0.1030 / 0.1122 / 0.0815%** | 1.01 | 2.09% | 5.45 |
| ML×1 + 等超載再遷移 | 0.1234 / 0.1375 / 0.1080% | 0.78 | 2.09% | 5.45 |
| ML×1 不遷移 | 0.2370 / 0.2923 / 0.2161% | 0 | 2.05% | 5.44 |
| 傳統作法 | 0.2404 / 0.2727 / 0.2277% | 1.68 | 1.78% | 5.36 |

高負載率 = 實際 CPU 負載 > 85% 的（主機, 時段）佔全部（主機, 時段）的比例，8 種負載型別各算一次再平均。主機 ML 在三組測試資料、以及 7 種有高負載的型別裡都是最低（穩定型別四種方法都是 0）；遷移次數比傳統作法少，代價是拒絕率高約 0.3 個百分點。

## 一行跑完測試

在檔案總管點兩下 `sim_migration\run_test_migration.cmd`，或在 repo 根目錄（`setup.ps1` 成功跑過一次之後）：

```powershell
powershell -ExecutionPolicy Bypass -File .\sim_migration\test_migration.ps1
```

約 3–5 分鐘；加 `-Quick` 只跑 test1 與 4 個回歸案例。結果在 `sim_migration\test_out\`，先看最新的 `summary_<日期>_<時間>.txt`（每次執行一個新檔）與 `report_cloudsim.txt`：

| 步驟 | 做什麼 | 應該看到 |
|---|---|---|
| 1 | 把 Maven 用的 CloudSim Plus jar 複製到 `target\dependency`（之後用 `java -cp` 直接跑） | ok |
| 2 | `mvn test`：原本的 `SimulatorTest` + 新的 `MigrationTest` | 全部通過 |
| 3 | 回歸：原版 `sim\` 與本版（不開遷移）跑 `ml_prediction\c_compare\cases.csv` 的每個案例 × 每種放置策略。只是確認模擬器沒被改壞，不屬於上面四種方法的比較 | 每次輸出的 6 個檔案逐位元相同 |
| 4 | 480 個測試情境 × 4 種方法 = 1,920 次 CloudSim 模擬，和「不用 CloudSim 的同一套迴圈」以及 Python 結果比對 | 見下 |

第 4 步應該看到：

- CloudSim 與「同一套迴圈」（`LogicSim`）：**1,920 / 1,920 完全相同**（放置、每一次遷移、指標；沒有遷移失敗、沒有延遲，每一格 CloudSim 主機上的 VM 都和遷移規則的帳本一致）。
- CloudSim 與 Python（`ml_prediction/host_ml.py` 的 `run()`）：**每一次遷移、全部指標都是 1,920 / 1,920 相同**。
- 主機 ML 分類器（隨機森林 100 棵樹）在 Java 重算的機率與 scikit-learn 逐位元相同（1,431 筆探針；22 個特徵也逐位元相同）。

畫圖（需要 Python 3.10+、pandas、matplotlib）：在 `sim_migration` 資料夾執行

```powershell
python tools\plot_cloudsim_results.py
```

讀 `test_out\results_cloudsim.csv`，在 `figures\` 寫出 5 張圖（三組測試資料的高負載率、成本、分型別長條圖、分型別數字表，以及和組員 `tools/plot_results.py` 同樣式的英文圖 `high_load_by_workload.png`）和對應的 CSV。圖上的結論與百分比都由資料算出來。

## 遷移在 CloudSim 裡怎麼做

- **什麼時候**：每個時段 s，在 s×300 + 1 秒（這一格的 VM 離開與到達都處理完之後）由 `Simulator.MigrationController`（一個 CloudSim entity）執行一次。
- **規則**（`Migrator.java`，與 Python `host_ml.py` 的 `run()` 相同，含同分時的取捨順序）：
  1. 找超載主機：門檻模式（等超載再遷移）= 主機上各 VM 上一格實際負載相加 ÷ 容量 > 85%；分類器模式（主機 ML）= 主機 ML 的 P(這一格 > 85%) > τ。由分數高到低處理，名單在搬任何 VM 之前就定好。
  2. 每台超載主機這一格最多搬 1 台；這一格剛到的 VM、6 格內搬過的 VM 不搬（冷卻 6 格）。
  3. 搬哪台：門檻模式 = 「搬走後主機 ≤ 85%」的 VM 中估計值最小者，沒有就搬估計值最大者；分類器模式 = 「搬走後 P ≤ τ」中估計值最小者，沒有就搬「搬走後 P 最低」者。
  4. 搬去哪：其他主機中 PE、RAM 夠，且「加入後估計負載 ≤ 85%」的最滿一台（估計值用放置策略的估計器）；沒有就不搬。
- **怎麼搬**：呼叫 CloudSim 的 `Datacenter.requestVmMigration(vm, 目標主機)`（live migration）。目標主機先保留資源，經過「VM RAM ÷ 目標主機頻寬的 50%」秒後完成（2 GB 的 VM 約 0.33 秒、8 GB 約 1.3 秒），完成時 VM 才從來源主機移除。同一格有多個遷移時一個做完再做下一個。遷移在同一格內就完成，所以以 5 分鐘為一格的指標和 Python「當格生效、不計成本」的假設一致。
- **指標**：`Metrics` 改成每一格取「格子中間（s×300 + 150 秒）時 VM 所在的主機」計算該主機的實際負載；沒有遷移時就是放置的主機，和原本完全相同。
- **檢查**：每一格開始時比對「CloudSim 每台主機上的 VM」與遷移規則自己的帳本，不一致就記一筆（報告裡的 residency_mismatches，必須是 0）。

## 精確時段模式（開遷移時自動開啟；不開遷移可用 `--exact-slots true`）

原版模擬器在「主機很滿」時有兩個和資料定義（VM 存在於 [start_slot, end_slot)）不一致的地方：

1. **同一格先放新 VM、才讓到期的 VM 離開**：CloudSim 在 s×300 秒先處理新到的 VM，當時 end_slot = s 的 VM 還佔著 PE，所以新 VM 看到的空間比實際少。
2. **被拒絕的 VM 會「晚好幾十格才被放上去」**：CloudSim 的 broker 會把放不下的 VM 留著，等別的 VM 離開時再試，最晚的晚了 70 多格；`Metrics` 卻把它算在「原本那幾格」的那台主機上。用 ML 預測放置時還會因為查不到這些格子的預測而中斷。

精確時段模式的做法：VM 在 end_slot 前 1 秒離開（所以同一格的新 VM 放置時它已經不在）、在到達那一格放不下就一直算拒絕、執行中的 VM 佔滿自己的 RAM 與頻寬（和放置檢查、Python 的假設一致）。這兩點對團隊之前的 `c_compare` 比較**沒有影響**：20 個案例 × 7 種方法，原版與精確模式的高負載率、拒絕數 140 / 140 相同（那些案例主機不滿）。但在這 480 個情境上，之前用 4 種不遷移的方法測過，原版模式 1,920 次中有 798 次結果和 Python 不同、721 次中斷，所以遷移比較一律用精確模式。建議之後和 A 一起看要不要把這個修正放進 `sim/`。

另外 CloudSim Plus 8.5.7 的 live migration 本身有三個問題，已在本版處理：

- **VM 搬完後不會在 end_slot 離開**：CloudSim 在目標主機「重建」VM 時把開始時間改成搬完的時間、結束時間卻沒清掉，VM 的 lifetime 永遠到不了。處理：搬完時清掉結束時間、lifetime 改成剩下的時間。
- **RAM 帳目在遷移時被算錯**：CloudSim 預設 VM 執行時只用 0% 的 RAM，遷移時會把來源主機的 RAM 留著不還、目標主機少算，之後的遷移和放置就因「RAM 不足」失敗。處理：精確模式讓 VM 佔滿自己的 RAM（同上）。
- **目標主機剛好只剩足夠的 PE 時，搬完會失敗、VM 消失**：主機預設的 `VmSchedulerSpaceShared` 在遷移開始時把 PE 標成使用中，搬完重建前沒有先釋放。處理：重建前先釋放那幾個 PE。

## 新的命令列參數（`vmalloc.Main`，不加就和原本一樣）

| 參數 | 說明 |
|---|---|
| `--migrate off\|threshold\|classifier` | 預設 off（不遷移）；threshold = 等超載再遷移，classifier = 主機 ML。開遷移時自動使用精確時段模式 |
| `--migrate-est prev\|prev*<k>\|<csv>` | 遷移估計值，預設 prev（上一格實際值）；csv 格式同 `--predictions` |
| `--migrate-k <k>` | 遷移估計值乘上 k，預設 1.0 |
| `--clf-model <檔案>` / `--tau <p>` | 分類器模式用，預設 `models\host_rf.txt.gz`、0.2 |
| `--cooldown <格數>` | 預設 6 |
| `--exact-slots true` | 不開遷移時也用精確時段模式（和遷移結果比較時用） |
| `--predictions prev*<k>` | （新增寫法）放置用「上一格 × k」 |

例：ML×1 放置 + 主機 ML 遷移（τ = 0.2），跑一個情境

```powershell
cd sim_migration
..\.tools\apache-maven-3.9.9\bin\mvn.cmd -q compile exec:java "-Dexec.args=--data testdata\scenarios\test1\azure\seed_110000 --policy load-ml --predictions testdata\scenarios\test1\azure\seed_110000\pred_pkc100.csv --migrate classifier --tau 0.2 --out out\demo"
```

開遷移時多輸出 `migrations.csv`（每次遷移：決定的時段、開始 / 完成秒數、VM、來源、目標），`summary.csv` 多 4 欄（migrations、設定、失敗次數、帳本不一致次數），replay.json 多一個 `migrations` 陣列（dashboard 目前仍把 VM 畫在放置的主機上，主機負載曲線則已包含遷移的效果）。

## 檔案

- `src/main/java/vmalloc/`
  - 新增：`Migrator.java`（遷移規則）、`HostFeatures.java`（主機 ML 的 22 個特徵）、`HostClassifier.java`（讀匯出的隨機森林）、`LogicSim.java`（不用 CloudSim 的同一套迴圈，用來交叉檢查）、`BatchMain.java`（一次跑很多情境並比對）
  - 修改：`Simulator.java`（遷移控制器、精確時段模式）、`Metrics.java`（每格的所在主機）、`Main.java`（參數與輸出）、`ReplayWriter.java`、`DemandEstimator.java`（`prev*k`）
  - 未修改：`Policies.java`、`PlacementPolicy.java`、`Trace.java`、`SlotUtilizationModel.java`
- `src/test/java/vmalloc/MigrationTest.java`：手工超載情境、VM 離開時間與主機、不開遷移時與原本相同、精確模式不遷移時與迴圈相同、CloudSim vs 迴圈 vs Python、分類器逐位元
- `models/host_rf.txt.gz`：`ml_prediction/models/host_ml_best.joblib`（隨機森林）匯出的純文字版
- `testdata/`（約 47 MB）：480 個情境（test1–3 × 8 型別 × 20，各含 `pred_pkc100.csv` = ML 一小時峰值預測）、`jobs.csv`（四種方法）、Python 結果與每次遷移、分類器探針。全部由 `ml_prediction/cloudsim_migration_ref.py` 產生（`export-model`、`data`、`ref`、`probe`）
- `test_migration.ps1` / `run_test_migration.cmd`：上面的一行測試
- `tools/plot_cloudsim_results.py`、`figures/`：報告用的圖與數字表
- `tools/sim_vs_sim_migration.diff`：和原版 `sim/` 的差異
