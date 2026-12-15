package vmalloc;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * Checks of the migration extension. testdata/ and models/ come from ml_prediction/cloudsim_migration_ref.py
 * (480 test scenarios x 4 methods, the Python results of each, and the exported host classifier).
 */
class MigrationTest {
    private static final Path TD = Path.of("testdata");
    private static final Path MODEL = Path.of("models", "host_rf.txt.gz");

    // ------------------------------------------------------------------ a hand-made overload

    /**
     * Two 4-PE hosts; vmA and vmB (2 PEs each) both land on h01. From slot 19 their load is 1900 + 1700 MIPS
     * (90% of h01), so at slot 20 (seeing slot 19) h01 is overloaded: both removals would fix it, the smaller VM
     * (vmB, 1700) moves, to the only other host h02.
     */
    private static Path handmade() throws Exception {
        Path dir = Files.createTempDirectory("mig-handmade");
        Files.writeString(dir.resolve("hosts.csv"), "host_id,pes,mips_per_pe,ram_mib\nh01,4,1000,16384\nh02,4,1000,16384\n");
        Files.writeString(dir.resolve("vms.csv"), "vm_id,start_slot,end_slot,pes,mips_per_pe,ram_mib\n"
                + "vmA,12,30,2,1000,4096\nvmB,12,30,2,1000,4096\n");
        StringBuilder w = new StringBuilder("vm_id,time_slot,actual_cpu_mips\n");
        for (int s = 0; s < 30; s++) w.append("vmA,").append(s).append(',').append(s < 19 ? 500 : 1900).append('\n');
        for (int s = 0; s < 30; s++) w.append("vmB,").append(s).append(',').append(s < 19 ? 400 : 1700).append('\n');
        Files.writeString(dir.resolve("workload.csv"), w.toString(), StandardCharsets.UTF_8);
        return dir;
    }

    private static Migrator.Config threshold(Trace t) {
        return new Migrator.Config(Migrator.Mode.THRESHOLD, new DemandEstimator.PreviousSlot(t), 1.0, 6, null, Double.NaN);
    }

    private static Metrics.HostSlot at(Metrics m, String host, int slot) {
        return m.hostSlots().stream().filter(x -> x.hostId().equals(host) && x.slot() == slot).findFirst().orElseThrow();
    }

    @Test
    void overloadedHostMovesOneVmWithLiveMigration() throws Exception {
        Trace t = Trace.load(handmade());
        PlacementPolicy p = Policies.byName("load-prev", t, null);
        Simulator.Result r = Simulator.run(t, p, threshold(t));

        assertEquals(1, r.migrations().size());
        Simulator.Migration m = r.migrations().get(0);
        assertEquals(20, m.slot());
        assertEquals("vmB", m.vmId());
        assertEquals("h01", m.fromHost());
        assertEquals("h02", m.toHost());
        assertEquals(20 * 300 + Simulator.MIGRATION_OFFSET_S, m.requestTime(), 1e-6);
        assertTrue(m.finishTime() > m.requestTime() && m.finishTime() < m.requestTime() + 5, "live migration takes RAM / BW");
        assertEquals(0, r.migrationStats().failed());
        assertEquals(0, r.migrationStats().residencyMismatches());
        assertEquals(0, r.migrationStats().late());

        Metrics met = Metrics.compute(r);
        assertEquals(1, met.migrations());
        assertTrue(at(met, "h01", 19).highLoad());            // both VMs on h01 at 90%
        assertFalse(at(met, "h01", 20).highLoad());           // vmB has left
        assertEquals(1, at(met, "h02", 20).vmCount());
        assertEquals(1700, at(met, "h02", 20).demandMips(), 1e-9);
        assertEquals(1, met.highLoadSlots());

        Metrics off = Metrics.compute(Simulator.run(t, p)); // same scenario without migration stays at 90%
        assertEquals(11, off.highLoadSlots());

        LogicSim.Result lg = LogicSim.run(t, p, threshold(t));
        assertEquals(List.of(new Migrator.Move(20, "vmB", "h01", "h02")), lg.moves());
        assertEquals(lg.highLoadFileOrder(), met.highLoadSlots());
    }

    @Test
    void migratedVmIsReleasedAtEndSlotOnTheTargetHost() throws Exception {
        Trace t = Trace.load(handmade());
        Simulator.Result r = Simulator.run(t, Policies.byName("load-prev", t, null), threshold(t));
        List<Simulator.Event> rel = r.events().stream().filter(e -> e.event().equals("released")).toList();
        assertEquals(2, rel.size(), "one release per VM, none at migration time");
        for (Simulator.Event e : rel) {
            assertEquals(9000 - Simulator.DEPART_EARLY_S, e.time(), 0.01); // end_slot 30 * 300, just before that slot
            assertEquals(e.vmId().equals("vmB") ? "h02" : "h01", e.hostId());
        }
        assertEquals(1, r.events().stream().filter(e -> e.event().equals("migrated")).count());
    }

    @Test
    void withoutMigrationTheRunIsTheOriginalOne() throws Exception {
        Trace t = Trace.load(handmade());
        PlacementPolicy p = Policies.byName("load-prev", t, null);
        Simulator.Result a = Simulator.run(t, p), b = Simulator.run(t, p, null);
        assertNull(a.migrationStats());
        assertTrue(a.migrations().isEmpty());
        assertTrue(a.events().stream().noneMatch(e -> e.event().equals("migrated")));
        assertEquals(a.placements(), b.placements());
        assertEquals(a.events(), b.events());
        assertEquals(a.utilization(), b.utilization());
    }

    // ------------------------------------------------------------------ test scenarios vs the logic loop and Python

    @Test
    void cloudSimFollowsTheLogicLoopAndPython() throws Exception {
        List<BatchMain.Job> jobs = BatchMain.readJobs(TD.resolve("jobs.csv"), null, -1);
        Map<String, List<Migrator.Move>> py = BatchMain.readMoves(TD.resolve("python_moves.csv"));
        HostClassifier clf = HostClassifier.load(MODEL);
        // the first test1 scenario of each of the 8 data types, the three methods that migrate
        Map<String, String> firstCase = new HashMap<>();
        for (BatchMain.Job j : jobs)
            if (j.split().equals("test1")) firstCase.putIfAbsent(j.type(), caseOf(j));
        int checked = 0, moves = 0;
        for (BatchMain.Job j : jobs) {
            if (!caseOf(j).equals(firstCase.get(j.type()))
                    || !List.of("lp_mig", "mlp1_mig", "mlp1_clf").contains(j.method())) continue;
            Trace t = Trace.load(Path.of(j.data()));
            Migrator.Config cfg = BatchMain.config(j, t, clf);
            Simulator.Result r = Simulator.run(t, BatchMain.policy(j, t), cfg);
            LogicSim.Result lg = LogicSim.run(t, BatchMain.policy(j, t), cfg);
            List<Migrator.Move> cs = new ArrayList<>();
            for (Simulator.Migration x : r.migrations()) cs.add(new Migrator.Move(x.slot(), x.vmId(), x.fromHost(), x.toHost()));
            assertEquals(lg.moves(), cs, j.id() + ": CloudSim moves");
            assertEquals(py.getOrDefault(j.id(), List.of()), cs, j.id() + ": same moves as Python");
            Metrics m = Metrics.compute(r);
            assertEquals(lg.highLoadFileOrder(), m.highLoadSlots(), j.id());
            assertEquals(lg.rejected(), m.rejected(), j.id());
            assertEquals(lg.avgHostsInUse(), m.avgHostsInUse(), 1e-12, j.id());
            assertEquals(0, r.migrationStats().failed(), j.id());
            assertEquals(0, r.migrationStats().residencyMismatches(), j.id());
            assertEquals(0, r.migrationStats().late(), j.id());
            // every VM leaves at end_slot from the host it was on last
            Map<String, String> last = new HashMap<>();
            for (Simulator.Placement p : r.placements()) if (p.hostId() != null) last.put(p.vmId(), p.hostId());
            for (Simulator.Migration x : r.migrations()) last.put(x.vmId(), x.toHost());
            Map<String, Trace.VmSpec> spec = new HashMap<>();
            for (Trace.VmSpec v : t.vms()) spec.put(v.id(), v);
            int released = 0;
            for (Simulator.Event e : r.events()) {
                if (!e.event().equals("released")) continue;
                released++;
                assertEquals(spec.get(e.vmId()).endSlot() * 300.0 - Simulator.DEPART_EARLY_S, e.time(), 0.01, j.id() + " " + e.vmId());
                assertEquals(last.get(e.vmId()), e.hostId(), j.id() + " " + e.vmId());
            }
            assertEquals(last.size(), released, j.id() + ": every placed VM is released once");
            checked++;
            moves += cs.size();
        }
        assertEquals(24, checked);
        assertTrue(moves > 0);
    }

    /**
     * Exact slots without migration: the same placements and metrics as the CloudSim-free loop (and Python). In the
     * original mode CloudSim places the arrivals of slot s while the VMs ending at s still hold their PEs, and a
     * rejected VM is created later by the broker's retry, so the two can differ when hosts are full.
     * Uses the placement policy of the job (load-ml with the ML predictions, or load-prev) with migration off.
     */
    @Test
    void exactSlotsWithoutMigrationFollowTheLogicLoop() throws Exception {
        List<BatchMain.Job> jobs = BatchMain.readJobs(TD.resolve("jobs.csv"), null, -1);
        int checked = 0;
        for (BatchMain.Job j : jobs) {
            if (!j.split().equals("test1") || !List.of("mlp1", "lp_mig").contains(j.method()) || !j.id().contains("/seed_")) continue;
            if (checked >= 24) break;
            Trace t = Trace.load(Path.of(j.data()));
            Simulator.Result r = Simulator.run(t, BatchMain.policy(j, t), null, true);
            LogicSim.Result lg = LogicSim.run(t, BatchMain.policy(j, t), null);
            Map<String, String> placedOn = new HashMap<>();
            for (Simulator.Placement p : r.placements()) if (p.hostId() != null) placedOn.put(p.vmId(), p.hostId());
            assertEquals(lg.placedOn(), placedOn, j.id());
            Metrics m = Metrics.compute(r);
            assertEquals(lg.rejected(), m.rejected(), j.id());
            assertEquals(lg.highLoadFileOrder(), m.highLoadSlots(), j.id());
            checked++;
        }
        assertEquals(24, checked);
    }

    private static String caseOf(BatchMain.Job j) {
        return j.id().substring(0, j.id().lastIndexOf('/'));
    }

    // ------------------------------------------------------------------ host classifier

    @Test
    void hostFeaturesAndClassifierMatchPython() throws Exception {
        HostClassifier clf = HostClassifier.load(MODEL);
        assertEquals(100, clf.trees());
        List<String> lines = Files.readAllLines(TD.resolve("clf_probe.csv"), StandardCharsets.UTF_8);
        Map<String, Trace> traces = new HashMap<>();
        Map<String, HostFeatures> feats = new HashMap<>();
        int rows = 0, exact = 0, sameP = 0;
        for (int i = 1; i < lines.size(); i++) {
            String[] f = lines.get(i).split(",", -1);
            Trace t = traces.computeIfAbsent(f[0], c -> load(TD.resolve("scenarios").resolve(c)));
            HostFeatures hf = feats.computeIfAbsent(f[0], c -> new HostFeatures(t));
            Trace.HostSpec h = t.hosts().stream().filter(x -> x.id().equals(f[2])).findFirst().orElseThrow();
            float[] x = hf.compute(List.of(f[3].split(";")), Integer.parseInt(f[1]), h.capacityMips(), h.pes());
            boolean same = true;
            for (int k = 0; k < 22; k++) {
                float want = (float) Double.parseDouble(f[4 + k]);
                assertTrue(Math.abs(want - x[k]) <= Math.ulp(want), "feature " + HostFeatures.NAMES[k] + " row " + i);
                same &= Float.floatToIntBits(want) == Float.floatToIntBits(x[k]);
            }
            if (same) exact++;
            if (clf.predict(x) == Double.parseDouble(f[26])) sameP++;
            rows++;
        }
        assertTrue(rows >= 1000);
        assertTrue(exact >= rows * 0.999, exact + " of " + rows + " feature rows bit-identical");
        assertTrue(sameP >= rows * 0.999, sameP + " of " + rows + " probabilities identical");
    }

    private static Trace load(Path p) {
        try {
            return Trace.load(p);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    @Test
    void scaledPreviousSlotEstimator() throws Exception {
        Trace small = Trace.load(Path.of("..", "B_VM測資", "data", "small"));
        DemandEstimator e = DemandEstimator.parse("prev*1.3", small);
        assertEquals(700 * 1.3, e.estimate("vm01", 20), 1e-9);
        assertEquals(700, DemandEstimator.parse("prev", small).estimate("vm01", 20), 1e-9);
    }
}
