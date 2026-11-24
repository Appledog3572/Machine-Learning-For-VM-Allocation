# Azure VM Traces V2 五台 VM 樣本

來源為 Microsoft 官方 V2 CPU 第 1 分檔。從時間 0 最先讀到的 24 個 VM ID 中，依出現順序取前五台具有 0 至 6900 秒完整連續讀值的 VM。每 300 秒一筆。

取原始每五分鐘平均 CPU 百分比，乘以模擬 VM 的總 MIPS 再除以 100，四捨六入五成雙取整數。主機及 VM 硬體規格沿用 small 測資。五台均在模擬時段 12 放置，24 結束，時段 0–11 僅供預測使用。

[官方 CPU 第 1 分檔](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz)

| 模擬 VM | Azure 匿名 VM ID |
| --- | --- |
| vm01 | `yNf/R3X8fyXkOJm3ihXQcT0F52a8cDWPPRzTT6QFW8N+1QPfeKR5//6xyX0VYn7X` |
| vm02 | `gVb4X4iS13nJrM0KZsy7SrHzWAHix0CEPlK7/deV5vkwjt03xw5+QRtEJ9c8lHcD` |
| vm03 | `f8BtQHczrXFjnVxWl8Hqm1kH9UD/8nCvtXCLiFvVRvamqaxK0XRKUXz1ZOtcXQh6` |
| vm04 | `8xjtVrJRJAyArNlbRgCftoNQOZiWl2eRP6uQavL9+6IULTcecLWn4PEn2c6kM9ha` |
| vm05 | `zTE3f0H2n43tW+PA3OdonjUTWWxeyzF7xJk9QH9s/487J/EbT6DvZgVJ4AzkLBw5` |
