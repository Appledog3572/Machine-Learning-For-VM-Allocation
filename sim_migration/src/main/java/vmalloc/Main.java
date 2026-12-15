package vmalloc;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import vmalloc.Simulator.Placement;
import vmalloc.Simulator.Result;

/**
 * CLI: java -jar ... --data <folder with the 3 CSVs> --policy first-fit|best-fit|load-prev|load-ml
 *      [--predictions <csv> | prev*<k>] [--out <dir>] [--replay <file name>]
 *      [--migrate off|threshold|classifier] [--migrate-est prev | prev*<k> | <csv>] [--migrate-k <k>]
 *      [--clf-model <file>] [--tau <p>] [--cooldown <slots>] [--exact-slots true|false]
 * Without --migrate (or with --migrate off) and without --exact-slots the run and every output file are exactly as
 * before. --exact-slots true (always on with --migrate): VMs leave before the arrivals of their end_slot, and a VM
 * that finds no host at its arrival stays rejected (see Simulator.run).
 */
public final class Main {
    public static void main(String[] args) throws IOException {
        Map<String, String> a = new HashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) a.put(args[i].replaceFirst("^--", ""), args[i + 1]);
        if (!a.containsKey("data") || !a.containsKey("policy")) {
            System.err.println("usage: --data <dir> --policy <first-fit|best-fit|load-prev|load-ml> "
                    + "[--predictions <csv> | prev*<k>] [--out <dir>] [--replay <name>] "
                    + "[--migrate off|threshold|classifier] [--migrate-est prev|prev*<k>|<csv>] [--migrate-k <k>] "
                    + "[--clf-model <file>] [--tau <p>] [--cooldown <slots>] [--exact-slots true|false]");
            System.exit(2);
        }
        Path data = Path.of(a.get("data"));
        Trace trace = Trace.load(data);
        DemandEstimator ml = a.containsKey("predictions") ? DemandEstimator.parse(a.get("predictions"), trace) : null;
        PlacementPolicy policy = Policies.byName(a.get("policy"), trace, ml);
        Path out = Path.of(a.getOrDefault("out", "out/" + policy.name()));

        Migrator.Config migration = migrationConfig(a, trace);
        boolean exact = migration != null || Boolean.parseBoolean(a.getOrDefault("exact-slots", "false"));
        Result r = Simulator.run(trace, policy, migration, exact);
        String replay = a.get("replay");
        if (replay == null) // default: never overwrite an earlier run
            replay = "replay_" + policy.name() + "_"
                    + java.time.LocalDateTime.now().format(java.time.format.DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")) + ".json";
        if (!replay.endsWith(".json")) replay += ".json";
        write(out, data, r, replay);
    }

    /** Migration settings from the command line, or null when --migrate is absent / off. */
    static Migrator.Config migrationConfig(Map<String, String> a, Trace trace) throws IOException {
        String mode = a.getOrDefault("migrate", "off");
        if (mode.equals("off")) return null;
        DemandEstimator est = DemandEstimator.parse(a.getOrDefault("migrate-est", "prev"), trace);
        double k = Double.parseDouble(a.getOrDefault("migrate-k", "1.0"));
        int cooldown = Integer.parseInt(a.getOrDefault("cooldown", "6"));
        return switch (mode) {
            case "threshold" -> new Migrator.Config(Migrator.Mode.THRESHOLD, est, k, cooldown, null, Double.NaN);
            case "classifier" -> new Migrator.Config(Migrator.Mode.CLASSIFIER, est, k, cooldown,
                    HostClassifier.load(Path.of(a.getOrDefault("clf-model", "models/host_rf.txt.gz"))),
                    Double.parseDouble(a.getOrDefault("tau", "0.2")));
            default -> throw new IllegalArgumentException("--migrate must be off, threshold or classifier, not " + mode);
        };
    }

    static void write(Path out, Path data, Result r, String replayName) throws IOException {
        Files.createDirectories(out);
        try (PrintWriter w = writer(out.resolve("placements.csv"))) {
            w.println("policy,vm_id,arrival_slot,sim_time_s,host_id,estimated_cpu_mips,status");
            for (Placement p : r.placements())
                w.printf(Locale.ROOT, "%s,%s,%d,%.1f,%s,%s,%s%n", r.policy(), p.vmId(), p.slot(), p.simTime(),
                        p.hostId() == null ? "" : p.hostId(),
                        Double.isNaN(p.estimatedMips()) ? "" : String.format(Locale.ROOT, "%.1f", p.estimatedMips()),
                        p.hostId() == null ? "rejected" : "placed");
        }
        try (PrintWriter w = writer(out.resolve("events.csv"))) {
            w.println("sim_time_s,event,vm_id,host_id");
            for (Simulator.Event e : r.events())
                w.printf(Locale.ROOT, "%.1f,%s,%s,%s%n", e.time(), e.event(), e.vmId(), e.hostId());
        }
        try (PrintWriter w = writer(out.resolve("cloudlet_utilization.csv"))) {
            w.println("vm_id,time_slot,sim_time_s,cpu_utilization,cpu_mips");
            r.utilization().stream()
                    .sorted((x, y) -> x.vmId().equals(y.vmId()) ? Integer.compare(x.slot(), y.slot()) : x.vmId().compareTo(y.vmId()))
                    .forEach(s -> w.printf(Locale.ROOT, "%s,%d,%.1f,%.3f,%.1f%n", s.vmId(), s.slot(), s.simTime(), s.utilization(), s.mips()));
        }
        Metrics m = Metrics.compute(r);
        boolean mig = r.migrationStats() != null;
        if (mig) try (PrintWriter w = writer(out.resolve("migrations.csv"))) {
            w.println("decided_slot,request_time_s,finish_time_s,vm_id,from_host,to_host");
            for (Simulator.Migration x : r.migrations())
                w.printf(Locale.ROOT, "%d,%.3f,%.3f,%s,%s,%s%n", x.slot(), x.requestTime(), x.finishTime(), x.vmId(),
                        x.fromHost(), x.toHost());
        }
        try (PrintWriter w = writer(out.resolve("host_slots.csv"))) {
            w.println("host_id,time_slot,actual_cpu_mips,capacity_mips,vm_count,high_load");
            for (Metrics.HostSlot h : m.hostSlots())
                w.printf(Locale.ROOT, "%s,%d,%.1f,%.1f,%d,%d%n", h.hostId(), h.slot(), h.demandMips(), h.capacityMips(),
                        h.vmCount(), h.highLoad() ? 1 : 0);
        }
        try (PrintWriter w = writer(out.resolve("summary.csv"))) {
            w.println("policy,data,vms,rejected,failure_rate,host_slots,high_load_slots,high_load_ratio,avg_hosts_in_use"
                    + (mig ? ",migrations,migration_config,failed_migrations,residency_mismatches" : ""));
            w.printf(Locale.ROOT, "%s,%s,%d,%d,%.4f,%d,%d,%.4f,%.4f", r.policy(),
                    data.toString().replace('\\', '/'), m.vms(), m.rejected(),
                    m.failureRate(), m.hostSlots().size(), m.highLoadSlots(), m.highLoadRatio(), m.avgHostsInUse());
            if (mig) w.printf(Locale.ROOT, ",%d,%s,%d,%d", m.migrations(), r.migrationStats().config(),
                    r.migrationStats().failed(), r.migrationStats().residencyMismatches());
            w.printf("%n");
        }
        ReplayWriter.write(out.resolve(replayName), data.toString().replace('\\', '/'), r, m);
        System.out.printf(Locale.ROOT, "policy=%s vms=%d rejected=%d high_load_ratio=%.4f avg_hosts_in_use=%.3f%s -> %s (replay: %s)%n",
                r.policy(), m.vms(), m.rejected(), m.highLoadRatio(), m.avgHostsInUse(),
                mig ? String.format(Locale.ROOT, " migrations=%d (%s)", m.migrations(), r.migrationStats().config()) : "",
                out.toAbsolutePath(), replayName);
    }

    private static PrintWriter writer(Path p) throws IOException {
        return new PrintWriter(Files.newBufferedWriter(p, StandardCharsets.UTF_8));
    }

    private Main() { }
}
