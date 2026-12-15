package vmalloc;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Collectors;
import vmalloc.Simulator.Candidate;
import vmalloc.Simulator.Placement;

/**
 * Writes one self-contained replay record (replay.json) of a finished run. The dashboard replays
 * a run from this file alone; nothing is recomputed in the browser except display aggregation.
 * Format version 1; see dashboard/README.md for the field list.
 */
public final class ReplayWriter {
    private ReplayWriter() { }

    public static void write(Path file, String dataLabel, Simulator.Result r, Metrics m) throws IOException {
        Trace t = r.trace();
        int first = t.vms().stream().mapToInt(Trace.VmSpec::startSlot).min().orElse(0);
        int last = t.vms().stream().mapToInt(Trace.VmSpec::endSlot).max().orElse(0);
        Map<String, Placement> byVm = r.placements().stream().collect(Collectors.toMap(Placement::vmId, p -> p));

        StringBuilder b = new StringBuilder(1 << 16);
        b.append("{\n\"version\":1,\n");
        b.append("\"policy\":").append(str(r.policy())).append(",\n");
        b.append("\"data\":").append(str(dataLabel)).append(",\n");
        b.append("\"slotSeconds\":").append(Trace.SLOT_SECONDS).append(",\n");
        b.append("\"threshold\":").append(num(Policies.THRESHOLD)).append(",\n");
        b.append("\"firstSlot\":").append(first).append(",\"lastSlot\":").append(last).append(",\n");

        b.append("\"hosts\":[");
        sep(b, t.hosts(), h -> "{\"id\":" + str(h.id()) + ",\"pes\":" + h.pes() + ",\"mipsPerPe\":" + h.mipsPerPe()
                + ",\"ramMib\":" + h.ramMib() + ",\"capacityMips\":" + num(h.capacityMips()) + "}");
        b.append("],\n");

        b.append("\"vms\":[");
        sep(b, t.vms(), v -> {
            Placement p = byVm.get(v.id());
            var series = t.series(v.id());
            int s0 = series.isEmpty() ? v.startSlot() : series.firstKey();
            StringBuilder o = new StringBuilder();
            o.append("{\"id\":").append(str(v.id())).append(",\"startSlot\":").append(v.startSlot())
                    .append(",\"endSlot\":").append(v.endSlot()).append(",\"pes\":").append(v.pes())
                    .append(",\"mipsPerPe\":").append(v.mipsPerPe()).append(",\"ramMib\":").append(v.ramMib())
                    .append(",\"capacityMips\":").append(num(v.capacityMips()))
                    .append(",\"hostId\":").append(p == null || p.hostId() == null ? "null" : str(p.hostId()))
                    .append(",\"historyFirstSlot\":").append(s0).append(",\"actualMips\":[");
            boolean f = true;
            for (int s = s0; s < v.endSlot(); s++) {
                if (!f) o.append(',');
                f = false;
                o.append(series.containsKey(s) ? num(series.get(s)) : "null");
            }
            return o.append("]}").toString();
        });
        b.append("],\n");

        b.append("\"placements\":[");
        sep(b, r.placements(), p -> "{\"vmId\":" + str(p.vmId()) + ",\"slot\":" + p.slot() + ",\"simTimeS\":" + num(p.simTime())
                + ",\"hostId\":" + (p.hostId() == null ? "null" : str(p.hostId()))
                + ",\"estimatedMips\":" + num(p.estimatedMips()) + ",\"candidates\":["
                + p.candidates().stream().map(ReplayWriter::cand).collect(Collectors.joining(",")) + "]}");
        b.append("],\n");

        b.append("\"events\":[");
        sep(b, r.events(), e -> "{\"timeS\":" + num(e.time()) + ",\"event\":" + str(e.event()) + ",\"vmId\":" + str(e.vmId())
                + ",\"hostId\":" + str(e.hostId()) + "}");
        b.append("],\n");

        // Only in migration runs (the dashboard ignores unknown fields; vms[].hostId stays the placement host).
        if (r.migrationStats() != null) {
            b.append("\"migrations\":[");
            sep(b, r.migrations(), x -> "{\"slot\":" + x.slot() + ",\"requestTimeS\":" + num(x.requestTime())
                    + ",\"finishTimeS\":" + num(x.finishTime()) + ",\"vmId\":" + str(x.vmId())
                    + ",\"fromHostId\":" + str(x.fromHost()) + ",\"toHostId\":" + str(x.toHost()) + "}");
            b.append("],\n");
        }

        // Per host, one value per slot in [firstSlot, lastSlot).
        b.append("\"hostSlots\":{");
        boolean firstHost = true;
        for (Trace.HostSpec h : t.hosts()) {
            List<Metrics.HostSlot> rows = m.hostSlots().stream().filter(x -> x.hostId().equals(h.id())).toList();
            if (!firstHost) b.append(',');
            firstHost = false;
            b.append(str(h.id())).append(":{\"demandMips\":[")
                    .append(rows.stream().map(x -> num(x.demandMips())).collect(Collectors.joining(",")))
                    .append("],\"vmCount\":[")
                    .append(rows.stream().map(x -> String.valueOf(x.vmCount())).collect(Collectors.joining(",")))
                    .append("]}");
        }
        b.append("},\n");

        b.append("\"summary\":{\"vms\":").append(m.vms()).append(",\"rejected\":").append(m.rejected())
                .append(",\"failureRate\":").append(num(m.failureRate()))
                .append(",\"highLoadSlots\":").append(m.highLoadSlots())
                .append(",\"hostSlots\":").append(m.hostSlots().size())
                .append(",\"highLoadRatio\":").append(num(m.highLoadRatio()))
                .append(",\"avgHostsInUse\":").append(num(m.avgHostsInUse()))
                .append(r.migrationStats() != null ? ",\"migrations\":" + m.migrations() : "").append("}\n}\n");
        Files.writeString(file, b.toString(), StandardCharsets.UTF_8);
    }

    private static String cand(Candidate c) {
        return "{\"hostId\":" + str(c.hostId()) + ",\"reservedMips\":" + num(c.reservedMips())
                + ",\"estimatedLoadMips\":" + num(c.estimatedLoadMips()) + "}";
    }

    private static <T> void sep(StringBuilder b, List<T> items, java.util.function.Function<T, String> f) {
        boolean first = true;
        for (T i : items) {
            if (!first) b.append(',');
            first = false;
            b.append(f.apply(i));
        }
    }

    /** JSON has no NaN: missing numbers become null. */
    private static String num(double d) {
        if (Double.isNaN(d) || Double.isInfinite(d)) return "null";
        return d == Math.rint(d) && Math.abs(d) < 1e15 ? String.valueOf((long) d) : String.format(Locale.ROOT, "%.6f", d);
    }

    private static String str(String s) {
        StringBuilder o = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> o.append("\\\"");
                case '\\' -> o.append("\\\\");
                case '\n' -> o.append("\\n");
                case '\r' -> o.append("\\r");
                case '\t' -> o.append("\\t");
                default -> { if (c < 0x20) o.append(String.format("\\u%04x", (int) c)); else o.append(c); }
            }
        }
        return o.append('"').toString();
    }
}
