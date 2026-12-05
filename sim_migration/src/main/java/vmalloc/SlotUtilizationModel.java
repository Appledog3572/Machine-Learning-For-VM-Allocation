package vmalloc;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.cloudsimplus.utilizationmodels.UtilizationModelAbstract;

/**
 * CPU utilization model of one VM's Cloudlet: piecewise constant per 300 s slot, value =
 * actual_cpu_mips / (pes * mips_per_pe) of that VM. The first read in each slot is logged.
 */
public final class SlotUtilizationModel extends UtilizationModelAbstract {
    public record Sample(String vmId, int slot, double simTime, double utilization, double mips) { }

    private final Trace.VmSpec vm;
    private final Trace trace;
    private final List<Sample> log;
    private final Set<Integer> logged = new HashSet<>();

    public SlotUtilizationModel(Trace trace, Trace.VmSpec vm, List<Sample> sharedLog) {
        this.trace = trace;
        this.vm = vm;
        this.log = sharedLog == null ? new ArrayList<>() : sharedLog;
    }

    @Override
    protected double getUtilizationInternal(double time) {
        int slot = (int) Math.floor(time / Trace.SLOT_SECONDS + 1e-9);
        // Clamp into the VM's lifetime so boundary reads use the nearest valid slot.
        slot = Math.max(vm.startSlot(), Math.min(vm.endSlot() - 1, slot));
        double mips = trace.actualMips(vm.id(), slot);
        double u = mips / vm.capacityMips();
        if (logged.add(slot)) log.add(new Sample(vm.id(), slot, time, u, mips));
        return u;
    }
}
