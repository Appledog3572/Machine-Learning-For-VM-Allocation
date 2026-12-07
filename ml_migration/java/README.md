# CloudSim 重放驗證

`VerifyMain.java` + `Migrator.patch`（讓 Migrator 依腳本執行指定的遷移）。建置與執行（在 ml_migration/ 下）：

```
rm -rf work/jv && cp -r ../sim_migration/src work/jv/src
cp java/VerifyMain.java work/jv/src/main/java/vmalloc/
patch work/jv/src/main/java/vmalloc/Migrator.java java/Migrator.patch
javac -d work/jv/classes -cp "../sim_migration/target/dependency/*" work/jv/src/main/java/vmalloc/*.java
py -3.13 verify_cloudsim.py
java -cp "work/jv/classes;../sim_migration/target/dependency/*" vmalloc.VerifyMain work/verify/jobs.tsv 2>&1 | grep -a VERIFY   # CloudSim logs are GBs
```
