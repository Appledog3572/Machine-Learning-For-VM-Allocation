# Azure V2 的 50 台 VM

從官方 V2 CPU 分檔依時間串流，排除五台入門樣本後，在時間 0 最先出現的 500 個 VM 中，依出現順序取前 50 台具有時段 0–44 全部五分鐘有效平均 CPU 讀值的 VM。這是依連續性取樣，較偏向持續運行的 VM。原始時間戳為 time_slot × 300 秒。

模擬採用 22 台四核心主機，每台 16,384 MiB RAM。每五台 VM 循環套用 small 的硬體規格。每批五台於時段 12–21 依序到達，每台執行 24 段。截取到達前 12 段和執行期的連續實測值。每筆 MIPS 為平均 CPU 百分比 × VM 核心數 × 1,000 ÷ 100，再取最接近的整數。硬體規格與起訖時段為本組設定。

[官方欄位說明](https://github.com/Azure/AzurePublicDataset/blob/master/AzurePublicDatasetV2.md)

CPU 讀值與匿名 VM ID 改編自 Microsoft Azure Public Dataset V2，依 [CC BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE) 提供。此版本截取部分時間序列、重新編號，並將 CPU 使用率換算成模擬用 MIPS。

[CPU 分檔 1](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz)
[CPU 分檔 2](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz)

| 模擬 VM | Azure VM ID |
| --- | --- |
| vm01 | `oJXXVhFJaulRsMKo8iZ7PWewFKPbuwQtyXbR0IjQOWli8GZb66VGcdj+SpYd0Lsh` |
| vm02 | `ef/Uph6sHGxOk9osPZNARutg0JeyAYagnPfsSr8TfYVf69sBLXydFO78zJLGpF/n` |
| vm03 | `Dg/Eipen+htfY91WaoYpRA20XrBDDeUyUYjCeyJx/1T9Y0ge0MFQGch+aP/WiKIY` |
| vm04 | `GEbO4GCYCUDDhA/p+yN1elnSN2p9oxmqwwdP/MiCKuZil6z/80BjHkiBn03rpspy` |
| vm05 | `ZYtZQPMjjAwAO/1inl0hVnY1qbQTsVRzkw3sAAdDDN0avpZj8XVsmbZVJGdSMMJs` |
| vm06 | `jU5bysNVd+WSutDiQwUTPwxhpFpNLe+4MVTLx19OXejsocU4UGdp062/jjmZHmJy` |
| vm07 | `+xQQeMlWhgCQ2yUPU4zJEDHN+Pl9j4/abGz+PZANZoGpgXGiQB2B60A4iDt7WYqf` |
| vm08 | `UB7m2LiuAwPW+9VBUgKarkZY2iU238Mct+KP+hxaPlXh7O5vIkd80sPnOuCMZJfH` |
| vm09 | `U6ICBB2jjNegcsMyknapH8sHt5VOjtcFiryjPCZlJJBxk9Gl4UhW1A1PYpIwH2sr` |
| vm10 | `WulEtnpdd4Cb2vJKqNQQzufFjoxwEv1I/TsnJYS+RV2yOLeEN/dp9pqWymT1GlqP` |
| vm11 | `+KBOqEVst81BftxK63teTd9BaxToLmA0VaxJ/bdv8wEQbqP/verJ37daqQPJsGGe` |
| vm12 | `I3WlW5a4rAwhh7gkdD4bFqdCpPlxuHJBovxCmLSQL/a8VjA3OdWso1s8IpVxiDrH` |
| vm13 | `j9mDhLKahKDOkAAoeiXjv+JcJXAAKqJfRGtv/cxTha2FqZErbYfVgEd1oM6p+L6u` |
| vm14 | `7pPCMOKxcej1YVIvrUGOYDzSliLLcSRdTnyF6Dtau6aIb+mR9zz+WBoaqvBP1EgM` |
| vm15 | `zjBlanjORPr0Ku91HwIl+7Osa+6ApAkdUgrGSBqQDq5DyCQwK/ljfXKcuUMeWS/B` |
| vm16 | `x4X9Xf0lJ81dq99ia7IP0+Fotz8leRbNj23585WIe/LX7Qa+Tjw0uF4ynk2oMTrU` |
| vm17 | `Fs0RWRI+BTU8D0PDSTtkY/dKembMUBrUthPE/p8dkRXb+Eff7o88UGzmZ+v98Nx+` |
| vm18 | `CN+SiZWbek6S/1iuQnGDuHxlnAO/ahD7u/e6bR0Ac4pMwdDZZhXMW1A60rSBTcWz` |
| vm19 | `oY4PFnqfpD7zc6hXtAqone/fG9P96l7S3zGmxyFPhAxG3I5oQYWAsf5dBIt2iNKi` |
| vm20 | `9KZrYg4+aCoZmHE0IzAYMbIMOmLTOJ1t+zL5BjLbRHl2FEhH8O3VEtbmnsdMcyGh` |
| vm21 | `eN3W9pZnenLHR/1st/yBj8EYkfJc6fbSU5r/nbiEKuBTGXQWvLaXnhn7Ro5vqLyY` |
| vm22 | `5KapxhMTJ0S+URdaKN/DGkRsF21iwxXyGrHB7f3CB20+nOzKDK8kQIYlLdWRYlKR` |
| vm23 | `FXLAfeY7Xqos8x4+2DlVmcLdXrJZZ62JVDY3Fpkzen2lvJMxOvYtKVZlfVKmGJgR` |
| vm24 | `mVa4KZ6O//zqNBfiJQ9/vStlPW4dQSPjiKwlrHSJYMpy92/7ENCqPyus3SMYUYZJ` |
| vm25 | `rcqSFa1oo2BtGvSX9oblvbKUI6WmdLuThrZfMznkwNk4G17lzbStpQkumaY7rnrO` |
| vm26 | `4Zs8R7YJjKZ6GPTUAWqp7rDRBY8weIeEafflEePF9ur/X+BE/4HfW6bAzVs5UfNr` |
| vm27 | `Vvbj0IJzrk87L+EQhckyU53oLo+2tW+uHovl89ovDKL4uS3kLnvVbxOnVZiFrHc0` |
| vm28 | `OcRL84edKZJZ9+vVUDuHsQHBRwM5HoFVoeYZ2fpZOFhxrDgHb/ci9HydyrNFBKE+` |
| vm29 | `4BaYQCLoKM+sR22eeg0FQNG1SFFrAQpr/dIKP6VA+baPN8GxIoO5iWsg2mDz4jLa` |
| vm30 | `6aYFGnH5DrZOQGDzKo2g+kc5GBqS9EI3L1cTEtzZD/AJW3pUvZr0DOBXVn6kar9T` |
| vm31 | `A5MKq7BYw+qB83tDZ0h3IGwyVU5AWgi1ZHH6viwK4ONCAMSsiKrmT+VdUnyVRdQi` |
| vm32 | `ZtqfHtAqSUukmdW6Ixj0QC+5dN9tnL27t73NOQfcgpa/QSWdBtEzz0ByrseaFts5` |
| vm33 | `ecExvynUrLShF9XJua+Ho28AIvgipNenBFr81t9atoCM7LvfqmyxqJNYSUb9qW8J` |
| vm34 | `+Xxw/Kss5uYEBkivZJQUJcLawIQIzf7TbfkKqYP54PnrOfauwrE+Ut7pSCdWXw3E` |
| vm35 | `uRmlLYBv7/eJM7fup3X3IjMnoUCc0QMi/8Iic75pYW30rT7J0DMFYa5IJC+sfBej` |
| vm36 | `/qYUcpXfQMAxMRtJI3MHcg9+cUAheOSkXPLvIHcHi8bWWRfp0IAtmKe8SdLu0eT+` |
| vm37 | `Bk6Krbp9OijvHJQyyltn5Y7TjRsXWzpwK7I2BkR0pQBjEkdXVSz0Acllwnzv/Ri6` |
| vm38 | `hHo+r9tw45X27WSnBDjU/T9u4XFm+bpAg1G+yJRjAtVosr+Fm1Ynl+z9V5QvMqAj` |
| vm39 | `up4yOvhjz+QMiX+vACyYmZgzRhIASBYvc8WcmNGHoLMszWnc1PH0qy4mzFe2wez4` |
| vm40 | `bA2tJJsSFg7ZCsjBt1GRLiDzdqrM8po/vCebEme4QPhRKxb69KMCVL1Lljpu/3+9` |
| vm41 | `lvOBEcngc/3Yt305BiFwrML327xFmSQi+QFwQZBAS5lgvKsqyLpMsYT0cZCaub6l` |
| vm42 | `OvW1fP1VkpujEjZMBaVCd5Zj7DU2X7uS70QnTbaunpWxtIUzGLny1CwW2RrsZ/HP` |
| vm43 | `X16z2cxWoWS2p8XrA5nFMSzqa+wGSnobXi7X9fG4QB+Qo9Btho1D4dgCJucg4D5l` |
| vm44 | `pkIXjRx/GPQ7xU8jFREUciKuOOpE49JbzwnpK09gSCfOCzEIWT0oYHUYhI9jokkO` |
| vm45 | `rYdTBu9KF5OzcKngM2ginb0Hxn+Cis8dCmkmvT1lo4cfkgIXIyDCB5kOtFW5yjDz` |
| vm46 | `iHvKhF7Uk30Domr8uCORsSR904QSgslMQB+G+xe7JXNjm3QvGf2+VdR5gdk1mIrg` |
| vm47 | `nEXGyIxF0UTklfB1oJsXDsUQ5os7rwjiul6bwqzoJJ6tbPjxNoWZXCDeF96Q6ynC` |
| vm48 | `NL/R0ihfQrXNibeGXmHgGrBIDizDKGCmKMIJOHvLwXKjBVPEAJC73QDlRRJDe1KT` |
| vm49 | `02ypkzq0vyvYVCqSQYjqIEkZgYZjddVdaZ2usBoKsK98k3KCHKPfRfYYuLYQj+I2` |
| vm50 | `DV9CKTT9ElrfVj/Ow6Jkl1mUio4XBIHX0T9nzdAGU2ouVvuWiqkycR/HmAQ1aq+i` |
