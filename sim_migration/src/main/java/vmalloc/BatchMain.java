package vmalloc;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Runs many (scenario x method) jobs in one JVM and checks them three ways:
 * CloudSim run ({@link Simulator}) vs the CloudSim-free loop ({@link LogicSim}), and both vs the Python study
 * (ml_prediction/host_ml.py run(), exported by ml_prediction/cloudsim_migration_ref.py).
 *
 * <pre>
 * java -cp target/classes;target/dependency/* vmalloc.BatchMain --jobs testdata/jobs.csv
 *      [--reference testdata/python_reference.csv] [--reference-moves testdata/python_moves.csv]
 *      [--clf-model models/host_rf.txt.gz] [--engine cloudsim|logic] [--out test_out] [--only text] [--limit n]
 * </pre>
 * Paths inside jobs.csv are relative to the current directory (run from sim_migration/).
 */
public final class BatchMain {
    private BatchMain() { }

    record Job(String id, String split, String type, String method, String methodZh, String data, String policy,
               String predictions, String migrate, String migrateEst, double migrateK, String tau, int cooldown) { }

    record Ref(int vms, int rejected, int hostSlots, int high, int migrations, double avgHosts) { }

    public static void main(String[] args) throws IOException {
        Map<String, String> a = new HashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) a.put(args[i].replaceFirst("^--", ""), args[i + 1]);
        if (!a.containsKey("jobs")) {
            System.err.println("usage: --jobs <jobs.csv> [--reference <csv>] [--reference-moves <csv>] [--clf-model <file>] "
                    + "[--engine cloudsim|logic] [--out <dir>] [--only <text>] [--limit <n>]");
            System.exit(2);
        }
        boolean cloud = a.getOrDefault("engine", "cloudsim").equals("cloudsim");
        Path out = Path.of(a.getOrDefault("out", "test_out"));
        Files.createDirectories(out);
        List<Job> jobs = readJobs(Path.of(a.get("jobs")), a.get("only"), Integer.parseInt(a.getOrDefault("limit", "-1")));
        Map<String, Ref> ref = a.containsKey("reference") ? readRef(Path.of(a.get("reference"))) : Map.of();
        Map<String, List<Migrator.Move>> refMoves = a.containsKey("reference-moves")
                ? readMoves(Path.of(a.get("reference-moves"))) : Map.of();
        HostClassifier clf = null;

        String engine = cloud ? "cloudsim" : "logic";
        Path resFile = out.resolve("results_" + engine + ".csv"), mvFile = out.resolve("moves_" + engine + ".csv");
        int nCloudEqLogic = 0, nLogicEqPy = 0, nCloudEqPy = 0, nCloudEqPyMoves = 0, nWithRef = 0, bad = 0;
        List<String> problems = new ArrayList<>();
        Map<String, double[]> agg = new TreeMap<>(); // split|method|type -> {high, slots, migrations, pyHigh, pySlots}
        Map<String, String> zh = new LinkedHashMap<>();
        long t0 = System.nanoTime();
        try (PrintWriter rw = writer(resFile); PrintWriter mw = writer(mvFile)) {
            rw.println("job,split,type,method,engine,vms,rejected,host_slots,high_load_slots,migrations,avg_hosts_in_use,"
                    + "failed_migrations,residency_mismatches,late_slots,logic_high_resident_order,logic_high_file_order,"
                    + "same_as_logic,same_as_python,same_moves_as_python");
            mw.println("job,decided_slot,vm_id,from_host,to_host,request_time_s,finish_time_s");
            String lastData = null;
            Trace trace = null;
            for (int n = 0; n < jobs.size(); n++) {
                Job j = jobs.get(n);
                if (!j.data().equals(lastData)) {
                    trace = Trace.load(Path.of(j.data()));
                    lastData = j.data();
                }
                if (j.migrate().equals("classifier") && clf == null)
                    clf = HostClassifier.load(Path.of(a.getOrDefault("clf-model", "models/host_rf.txt.gz")));
                Migrator.Config cfg = config(j, trace, clf);
                LogicSim.Result lg;
                Simulator.Result r = null;
                try {
                    lg = LogicSim.run(trace, policy(j, trace), cfg);
                    if (cloud) r = Simulator.run(trace, policy(j, trace), cfg, true); // exact slots, as in the Python study
                } catch (RuntimeException e) {
                    bad++;
                    problems.add(j.id() + ": " + e);
                    rw.printf(Locale.ROOT, "%s,%s,%s,%s,%s,,,,,,,,,,,,0,0,0%n", j.id(), j.split(), j.type(), j.method(), engine);
                    continue;
                }

                int rejected = lg.rejected(), hostSlots = lg.hostSlots(), high = lg.highLoadSlots(), migs = lg.migrations();
                double avgHosts = lg.avgHostsInUse();
                int failed = 0, mismatch = 0, late = 0;
                boolean sameAsLogic = true;
                List<Migrator.Move> moves = lg.moves();
                if (cloud) {
                    Metrics m = Metrics.compute(r);
                    rejected = m.rejected();
                    hostSlots = m.hostSlots().size();
                    high = m.highLoadSlots();
                    migs = m.migrations();
                    avgHosts = m.avgHostsInUse();
                    if (r.migrationStats() != null) {
                        failed = r.migrationStats().failed();
                        mismatch = r.migrationStats().residencyMismatches();
                        late = r.migrationStats().late();
                    }
                    moves = new ArrayList<>();
                    for (Simulator.Migration x : r.migrations()) {
                        moves.add(new Migrator.Move(x.slot(), x.vmId(), x.fromHost(), x.toHost()));
                        mw.printf(Locale.ROOT, "%s,%d,%s,%s,%s,%.3f,%.3f%n", j.id(), x.slot(), x.vmId(), x.fromHost(),
                                x.toHost(), x.requestTime(), x.finishTime());
                    }
                    Map<String, String> placedOn = new HashMap<>();
                    for (Simulator.Placement p : r.placements()) if (p.hostId() != null) placedOn.put(p.vmId(), p.hostId());
                    sameAsLogic = placedOn.equals(lg.placedOn()) && moves.equals(lg.moves()) && rejected == lg.rejected()
                            && high == lg.highLoadFileOrder() && hostSlots == lg.hostSlots() && migs == lg.migrations()
                            && avgHosts == lg.avgHostsInUse() && failed == 0 && mismatch == 0 && late == 0;
                    if (sameAsLogic) nCloudEqLogic++;
                    else problems.add(j.id() + ": CloudSim differs from the logic loop (failed=" + failed
                            + ", mismatches=" + mismatch + ", late=" + late + ")");
                } else {
                    for (Migrator.Move x : moves)
                        mw.printf(Locale.ROOT, "%s,%d,%s,%s,%s,,%n", j.id(), x.slot(), x.vmId(), x.fromHost(), x.toHost());
                }

                String samePy = "", sameMv = "";
                Ref p = ref.get(j.id());
                if (p != null) {
                    nWithRef++;
                    boolean logicEq = p.rejected() == lg.rejected() && p.hostSlots() == lg.hostSlots()
                            && p.high() == lg.highLoadSlots() && p.migrations() == lg.migrations()
                            && p.avgHosts() == lg.avgHostsInUse();
                    boolean mvEq = Objects.equals(refMoves.getOrDefault(j.id(), List.of()), moves);
                    boolean eq = p.rejected() == rejected && p.hostSlots() == hostSlots && p.high() == high
                            && p.migrations() == migs && p.avgHosts() == avgHosts;
                    if (logicEq) nLogicEqPy++;
                    if (eq) nCloudEqPy++;
                    if (mvEq) nCloudEqPyMoves++;
                    samePy = eq ? "1" : "0";
                    sameMv = mvEq ? "1" : "0";
                    if (!eq || !mvEq)
                        problems.add(String.format(Locale.ROOT, "%s: vs Python high %d/%d migrations %d/%d rejected %d/%d"
                                        + " moves %s (logic: resident-order high %d, file-order high %d)", j.id(), high, p.high(),
                                migs, p.migrations(), rejected, p.rejected(), mvEq ? "same" : "differ",
                                lg.highLoadSlots(), lg.highLoadFileOrder()));
                    String key = j.split() + "|" + j.method() + "|" + j.type();
                    double[] g = agg.computeIfAbsent(key, k -> new double[5]);
                    g[0] += high; g[1] += hostSlots; g[2] += migs; g[3] += p.high(); g[4] += p.hostSlots();
                } else {
                    String key = j.split() + "|" + j.method() + "|" + j.type();
                    double[] g = agg.computeIfAbsent(key, k -> new double[5]);
                    g[0] += high; g[1] += hostSlots; g[2] += migs;
                }
                zh.putIfAbsent(j.method(), j.methodZh());
                if (!sameAsLogic || failed > 0 || mismatch > 0 || late > 0) bad++;
                rw.printf(Locale.ROOT, "%s,%s,%s,%s,%s,%d,%d,%d,%d,%d,%s,%d,%d,%d,%d,%d,%s,%s,%s%n", j.id(), j.split(), j.type(),
                        j.method(), engine, lg.vms(), rejected, hostSlots, high, migs, Double.toString(avgHosts), failed,
                        mismatch, late, lg.highLoadSlots(), lg.highLoadFileOrder(), cloud ? (sameAsLogic ? "1" : "0") : "",
                        samePy, sameMv);
                if ((n + 1) % 250 == 0)
                    System.out.printf(Locale.ROOT, "  %d/%d jobs (%.0f s)%n", n + 1, jobs.size(), (System.nanoTime() - t0) / 1e9);
            }
        }

        StringBuilder rep = new StringBuilder();
        rep.append(String.format(Locale.ROOT, "engine=%s jobs=%d time=%.0f s%n", engine, jobs.size(), (System.nanoTime() - t0) / 1e9));
        if (cloud) rep.append(String.format(Locale.ROOT, "CloudSim == logic loop (placements, every move, metrics; no failed/late migrations, "
                + "CloudSim host VM lists == book-keeping every slot): %d / %d%n", nCloudEqLogic, jobs.size()));
        if (nWithRef > 0) {
            rep.append(String.format(Locale.ROOT, "logic loop == Python (rejected, high-load slots, migrations, hosts in use): %d / %d%n", nLogicEqPy, nWithRef));
            rep.append(String.format(Locale.ROOT, "%s == Python (same metrics): %d / %d%n", engine, nCloudEqPy, nWithRef));
            rep.append(String.format(Locale.ROOT, "%s == Python (every move: slot, VM, from, to): %d / %d%n", engine, nCloudEqPyMoves, nWithRef));
        }
        rep.append(String.format(Locale.ROOT, "%n%s high-load rate (%% of host-slots; mean over the 8 data types)%s%n", engine,
                nWithRef > 0 ? " and Python in [ ]" : ""));
        Map<String, Map<String, double[]>> bySplit = new TreeMap<>();
        for (var e : agg.entrySet()) {
            String[] k = e.getKey().split("\\|");
            double[] g = e.getValue();
            double[] s = bySplit.computeIfAbsent(k[1], x -> new TreeMap<>()).computeIfAbsent(k[0], x -> new double[4]);
            s[0] += g[1] == 0 ? 0 : 100.0 * g[0] / g[1];
            s[1] += g[4] == 0 ? 0 : 100.0 * g[3] / g[4];
            s[2] += g[2];
            s[3] += 1;
        }
        for (String method : zh.keySet()) {
            Map<String, double[]> sp = bySplit.get(method);
            if (sp == null) continue;
            rep.append(String.format(Locale.ROOT, "  %-8s %s%n", method, zh.get(method)));
            for (var e : sp.entrySet()) {
                double[] s = e.getValue();
                rep.append(String.format(Locale.ROOT, "      %s: %.4f%%%s, migrations %d%n", e.getKey(), s[0] / s[3],
                        nWithRef > 0 ? String.format(Locale.ROOT, " [%.4f%%]", s[1] / s[3]) : "", (long) s[2]));
            }
        }
        if (!problems.isEmpty()) {
            rep.append(String.format(Locale.ROOT, "%n%d job(s) to look at:%n", problems.size()));
            for (int i = 0; i < Math.min(problems.size(), 60); i++) rep.append("  ").append(problems.get(i)).append(System.lineSeparator());
        }
        Files.writeString(out.resolve("report_" + engine + ".txt"), rep.toString(), StandardCharsets.UTF_8);
        System.out.print(rep);
        if (bad > 0) System.exit(1);
    }

    static PlacementPolicy policy(Job j, Trace trace) throws IOException {
        DemandEstimator ml = j.predictions().isEmpty() ? null : DemandEstimator.parse(j.predictions(), trace);
        return Policies.byName(j.policy(), trace, ml);
    }

    static Migrator.Config config(Job j, Trace trace, HostClassifier clf) throws IOException {
        return switch (j.migrate()) {
            case "off" -> null;
            case "threshold" -> new Migrator.Config(Migrator.Mode.THRESHOLD, DemandEstimator.parse(j.migrateEst(), trace),
                    j.migrateK(), j.cooldown(), null, Double.NaN);
            case "classifier" -> new Migrator.Config(Migrator.Mode.CLASSIFIER, DemandEstimator.parse(j.migrateEst(), trace),
                    j.migrateK(), j.cooldown(), clf, Double.parseDouble(j.tau()));
            default -> throw new IllegalArgumentException(j.id() + ": unknown migrate mode " + j.migrate());
        };
    }

    static List<Job> readJobs(Path file, String only, int limit) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        String[] head = lines.get(0).split(",", -1);
        Map<String, Integer> col = new HashMap<>();
        for (int i = 0; i < head.length; i++) col.put(head[i].strip(), i);
        List<Job> out = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).isBlank()) continue;
            String[] f = lines.get(i).split(",", -1);
            if (f.length != head.length) throw new IOException(file + ":" + (i + 1) + " expected " + head.length + " columns");
            Job j = new Job(f[col.get("job")], f[col.get("split")], f[col.get("type")], f[col.get("method")],
                    f[col.get("method_zh")], f[col.get("data")], f[col.get("policy")], f[col.get("predictions")],
                    f[col.get("migrate")], f[col.get("migrate_est")], Double.parseDouble(f[col.get("migrate_k")]),
                    f[col.get("tau")], Integer.parseInt(f[col.get("cooldown")]));
            if (only != null && !j.id().contains(only)) continue;
            out.add(j);
            if (limit > 0 && out.size() >= limit) break;
        }
        return out;
    }

    static Map<String, Ref> readRef(Path file) throws IOException {
        Map<String, Ref> out = new HashMap<>();
        for (String[] r : Trace.rows(file, 7))
            out.put(r[0], new Ref(Integer.parseInt(r[1]), Integer.parseInt(r[2]), Integer.parseInt(r[3]),
                    Integer.parseInt(r[4]), Integer.parseInt(r[5]), Double.parseDouble(r[6])));
        return out;
    }

    static Map<String, List<Migrator.Move>> readMoves(Path file) throws IOException {
        Map<String, List<Migrator.Move>> out = new HashMap<>();
        for (String[] r : Trace.rows(file, 5))
            out.computeIfAbsent(r[0], k -> new ArrayList<>()).add(new Migrator.Move(Integer.parseInt(r[1]), r[2], r[3], r[4]));
        return out;
    }

    private static PrintWriter writer(Path p) throws IOException {
        return new PrintWriter(Files.newBufferedWriter(p, StandardCharsets.UTF_8));
    }
}
