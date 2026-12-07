package vmalloc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Replays placements and moves decided elsewhere through the CloudSim simulator and compares the metrics. */
public final class VerifyMain {
    public static void main(String[] args) throws Exception {
        int ok = 0, n = 0;
        for (String line : Files.readAllLines(Path.of(args[0]), StandardCharsets.UTF_8)) {
            String[] f = line.split("\t");
            Trace trace = Trace.load(Path.of(f[1]));
            Map<String, String> placed = new HashMap<>();
            for (String l : Files.readAllLines(Path.of(f[2]))) placed.put(l.split(",")[0], l.split(",")[1]);
            Map<Integer, List<Migrator.Move>> script = new HashMap<>();
            for (String l : Files.readAllLines(Path.of(f[3]))) {
                String[] m = l.split(",");
                int s = Integer.parseInt(m[0]);
                script.computeIfAbsent(s, k -> new ArrayList<>()).add(new Migrator.Move(s, m[1], m[2], m[3]));
            }
            PlacementPolicy policy = new PlacementPolicy() {
                public String name() { return "replay"; }
                public Optional<HostView> choose(Request r) {
                    String h = placed.get(r.vm().id());
                    return r.candidates().stream().filter(v -> v.id().equals(h)).findFirst();
                }
            };
            Migrator.script = script;
            Migrator.Config cfg = new Migrator.Config(Migrator.Mode.THRESHOLD,
                    DemandEstimator.parse("prev", trace), 1.0, 6, null, Double.NaN);
            Simulator.Result r = Simulator.run(trace, policy, cfg, true);
            Metrics m = Metrics.compute(r);
            var st = r.migrationStats();
            boolean same = m.rejected() == Integer.parseInt(f[4]) && m.hostSlots().size() == Integer.parseInt(f[5])
                    && m.highLoadSlots() == Integer.parseInt(f[6]) && m.migrations() == Integer.parseInt(f[7])
                    && st.failed() == 0 && st.residencyMismatches() == 0 && st.late() == 0;
            n++;
            if (same) ok++;
            else System.out.println("DIFF " + f[0] + " " + f[1] + " cloudsim high=" + m.highLoadSlots() + " expected " + f[6]
                    + " rejected=" + m.rejected() + "/" + f[4] + " mig=" + m.migrations() + "/" + f[7] + " failed=" + st.failed()
                    + " mismatch=" + st.residencyMismatches() + " late=" + st.late());
        }
        System.out.println("VERIFY identical " + ok + " / " + n);
    }
}
