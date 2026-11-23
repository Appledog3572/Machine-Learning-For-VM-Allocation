package vmalloc;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** The three team CSVs (hosts.csv, vms.csv, workload.csv) of one scenario folder. */
public final class Trace {
    /** Length of one time slot in simulation seconds. */
    public static final int SLOT_SECONDS = 300;

    public record HostSpec(String id, int pes, long mipsPerPe, long ramMib) {
        public double capacityMips() { return (double) pes * mipsPerPe; }
    }

    /** VM lifetime is [startSlot, endSlot): endSlot is the first slot in which the VM is gone. */
    public record VmSpec(String id, int startSlot, int endSlot, int pes, long mipsPerPe, long ramMib) {
        public double capacityMips() { return (double) pes * mipsPerPe; }
    }

    private final List<HostSpec> hosts;
    private final List<VmSpec> vms;
    private final Map<String, TreeMap<Integer, Double>> workload;

    private Trace(List<HostSpec> hosts, List<VmSpec> vms, Map<String, TreeMap<Integer, Double>> workload) {
        this.hosts = hosts;
        this.vms = vms;
        this.workload = workload;
    }

    public List<HostSpec> hosts() { return hosts; }
    public List<VmSpec> vms() { return vms; }

    /** Raw CSV value. Callers that must not see the future go through {@link DemandEstimator}. */
    public double actualMips(String vmId, int slot) {
        Double v = workload.getOrDefault(vmId, new TreeMap<>()).get(slot);
        if (v == null) throw new IllegalStateException("no workload for " + vmId + " slot " + slot);
        return v;
    }

    /** All workload rows of one VM (slot -> MIPS), including pre-arrival history. For replay/reporting only. */
    public java.util.SortedMap<Integer, Double> series(String vmId) {
        return java.util.Collections.unmodifiableSortedMap(workload.getOrDefault(vmId, new TreeMap<>()));
    }

    public static Trace load(Path dir) throws IOException {
        List<HostSpec> hosts = new ArrayList<>();
        for (String[] r : rows(dir.resolve("hosts.csv"), 4))
            hosts.add(new HostSpec(r[0], Integer.parseInt(r[1]), Long.parseLong(r[2]), Long.parseLong(r[3])));
        List<VmSpec> vms = new ArrayList<>();
        for (String[] r : rows(dir.resolve("vms.csv"), 6))
            vms.add(new VmSpec(r[0], Integer.parseInt(r[1]), Integer.parseInt(r[2]),
                    Integer.parseInt(r[3]), Long.parseLong(r[4]), Long.parseLong(r[5])));
        Map<String, TreeMap<Integer, Double>> wl = new HashMap<>();
        for (String[] r : rows(dir.resolve("workload.csv"), 3))
            wl.computeIfAbsent(r[0], k -> new TreeMap<>()).put(Integer.parseInt(r[1]), Double.parseDouble(r[2]));
        for (VmSpec v : vms) {
            if (v.endSlot() <= v.startSlot()) throw new IllegalArgumentException(v.id() + ": end_slot <= start_slot");
            for (int s = v.startSlot(); s < v.endSlot(); s++)
                if (!wl.getOrDefault(v.id(), new TreeMap<>()).containsKey(s))
                    throw new IllegalArgumentException("workload.csv misses " + v.id() + " slot " + s);
        }
        return new Trace(hosts, vms, wl);
    }

    static List<String[]> rows(Path file, int cols) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        List<String[]> out = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) { // line 0 is the header
            String line = lines.get(i).strip();
            if (line.isEmpty()) continue;
            String[] f = line.split(",", -1);
            if (f.length != cols) throw new IOException(file + ":" + (i + 1) + " expected " + cols + " columns");
            for (int k = 0; k < f.length; k++) f[k] = f[k].strip();
            out.add(f);
        }
        return out;
    }
}
