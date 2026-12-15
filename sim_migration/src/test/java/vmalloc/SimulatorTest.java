package vmalloc;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/** Acceptance checks from the B hand-off note ("A: run Azure vm01 once"). */
class SimulatorTest {
    private static final Path DATA = Path.of("..", "B_VM測資", "data");

    @Test
    void previousSlotEstimatorMatchesHandoffTable() throws Exception {
        Trace small = Trace.load(DATA.resolve("small"));
        assertEquals(700, new DemandEstimator.PreviousSlot(small).estimate("vm01", 20), 1e-9);
        Trace azure = Trace.load(DATA.resolve("azure_v2_5vm"));
        assertEquals(256, new DemandEstimator.PreviousSlot(azure).estimate("vm01", 12), 1e-9);
    }

    @Test
    void azureVm01AcceptanceRun() throws Exception {
        Trace azure = Trace.load(DATA.resolve("azure_v2_5vm"));
        Simulator.Result r = Simulator.run(azure, Policies.byName("first-fit", azure, null));

        Simulator.Placement p = r.placements().stream().filter(x -> x.vmId().equals("vm01")).findFirst().orElseThrow();
        assertNotNull(p.hostId());
        assertEquals(3600, p.simTime(), 0.01); // slot 12 starts at 3,600 s

        var u12 = r.utilization().stream().filter(s -> s.vmId().equals("vm01") && s.slot() == 12).findFirst().orElseThrow();
        var u13 = r.utilization().stream().filter(s -> s.vmId().equals("vm01") && s.slot() == 13).findFirst().orElseThrow();
        assertEquals(0.260, u12.utilization(), 1e-9);
        assertEquals(0.222, u13.utilization(), 1e-9);
        assertEquals(3900, u13.simTime(), 0.01);

        Simulator.Event rel = r.events().stream()
                .filter(e -> e.event().equals("released") && e.vmId().equals("vm01")).findFirst().orElseThrow();
        assertEquals(7200, rel.time(), 0.01); // end_slot 24 * 300
        assertEquals(p.hostId(), rel.hostId());
    }

    @Test
    void estimatedLoadPolicyUsesOnlyPastData() throws Exception {
        Trace small = Trace.load(DATA.resolve("small"));
        Simulator.Result r = Simulator.run(small, Policies.byName("load-prev", small, null));
        var vm01 = r.placements().stream().filter(x -> x.vmId().equals("vm01")).findFirst().orElseThrow();
        assertEquals(700, vm01.estimatedMips(), 1e-9); // slot 19 value, not slot 20's 800
        assertTrue(r.placements().stream().allMatch(x -> x.hostId() != null));
    }

    @Test
    void capacityIsEnforced() throws Exception {
        // 5 VMs on the azure case need 8 PEs in total; the two 4-PE hosts hold exactly that.
        Trace azure = Trace.load(DATA.resolve("azure_v2_5vm"));
        Simulator.Result r = Simulator.run(azure, Policies.byName("best-fit", azure, null));
        assertEquals(0, Metrics.compute(r).rejected());
        for (var e : r.events()) if (e.event().equals("rejected")) throw new AssertionError(e.toString());
    }

    @Test
    void predictionCsvMissingRowFailsLoudly() throws Exception {
        Path csv = Path.of("target", "pred-test.csv");
        java.nio.file.Files.createDirectories(csv.getParent());
        java.nio.file.Files.writeString(csv, "vm_id,target_time_slot,predicted_cpu_mips\nvm01,12,300\n");
        DemandEstimator est = new DemandEstimator.PredictionCsv(csv);
        assertEquals(300, est.estimate("vm01", 12), 1e-9);
        assertThrows(IllegalStateException.class, () -> est.estimate("vm01", 13));
    }
}
