# Memory of the import and cost of mixed delays, on a synthetic BMTK-style network.
#
# Run (one process per measurement: the peak RSS only grows within a process; the fixture
# is written by a separate `write` process so that its memory does not count):
#     julia --project=examples examples/glif_psc_import/memory_and_delays.jl write <dir> <n_v1> <k_total> [n_types] [per_edge_delays]
#     julia --project=examples examples/glif_psc_import/memory_and_delays.jl memory <dir>
#     julia --project=examples -t 1 examples/glif_psc_import/memory_and_delays.jl delays <dir> <common|mixed>
#
# Inputs:  `mode`; `<dir>`: directory of the fixture; the number of V1 neurons, the total
#          in-degree `k_total` (V1 + LGN + background, split 60/30/10 %) and the number of node
#          types of the fixture; for `delays` the delay mode.
# Outputs: one JSON line on stdout.
#   memory: edges, stored synapses, peak RSS growth (MiB) caused by reading and by building
#           (after a warm-up on a tiny fixture, so that compilation is not counted), bytes per
#           edge for the read and the build, and the persistent bytes per stored synapse.
#   delays: wall time per simulated step (ms) for the same network with all delays equal
#           (`common`: every delay set to 1.0 ms, constant-delay spike ring) or as written
#           (`mixed`: `n_types^2` edge types with up to 53 distinct delays, one delay per
#           synapse in the multi-receptor object), the number of synapse objects, the maximum
#           delay in steps (ring buffer length), and the model build time.
#
# Fixture: test/fixtures/glif_psc_network.jl (written to a temporary directory).

using SNNSonata
using SNNModels
using HDF5
using JSON
using Random

include(joinpath(@__DIR__, "..", "..", "test", "fixtures", "small_circuit.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "fixtures", "glif_psc_network.jl"))

# Current resident set size (MiB) from /proc (Linux); `Sys.maxrss()` is useless here because
# the compiled packages already set a peak of more than 1 GiB.
rss_mib() = parse(Int, split(read("/proc/self/statm", String))[2]) * 4096 / 2^20

# Peak of `rss_mib()` while `f` runs, sampled every 2 ms by a task on the interactive thread
# (start Julia with `-t 1,1`). Returns (result, peak MiB).
function with_peak_rss(f)
    peak = Ref(rss_mib())
    running = Ref(true)
    sampler = Threads.@spawn :interactive begin
        while running[]
            peak[] = max(peak[], rss_mib())
            sleep(0.002)
        end
    end
    result = f()
    running[] = false
    wait(sampler)
    return result, max(peak[], rss_mib())
end

function write_fixture(dir, n_v1, k_total, n_types; delay_dataset = false)
    k_v1, k_lgn, k_bkg = round(Int, 0.6k_total), round(Int, 0.3k_total), max(1, round(Int, 0.1k_total))
    return write_glif_psc_network(dir; n_v1, n_lgn = max(k_lgn, 50), n_bkg = max(k_bkg, 5), k_v1, k_lgn, k_bkg,
                                  n_types, tstop = 100.0, dt = 0.25, delay_dataset)
end

# Copy of the fixture whose v1 -> v1 edge types all have the delay 1.0 ms (the `common` mode).
function make_delays_common_copy(dir)
    copy = mktempdir()
    cp(dir, copy; force = true)
    make_delays_common!(copy)
    # The copy's config refers to its own directory through ${configdir}; the variables file
    # points to the original inputs, which are only read.
    return copy
end

# Set the delay of every row of the v1 -> v1 edge type table to one value.
function make_delays_common!(dir)
    for file in ("v1_v1_edge_types.csv",)
        path = joinpath(dir, "network", file)
        lines = readlines(path)
        fields = split(lines[1])
        column = findfirst(==("delay"), fields)
        out = [lines[1]]
        for line in lines[2:end]
            parts = split(line)
            parts[column] = "1.0"
            push!(out, join(parts, " "))
        end
        write(path, join(out, "\n") * "\n")
    end
end

# The config and variables of a fixture directory written by `write`.
fixture_paths(dir) = (config = joinpath(dir, "config.json"),
                      variables = JSON.parsefile(joinpath(dir, "config_vars.json")))

# Edges of the fixture, from the edge files.
function count_edges(circuit)
    return sum(length(p.source_node_id) for p in values(circuit.edges))
end

function memory(dir)
    # Warm-up on a tiny fixture: compile the read and build code before the baseline.
    warm = mktempdir()
    fw = write_glif_psc_network(warm)
    build_network(read_circuit(fw.config; variables = JSON.parsefile(fw.variables)); dt = 0.25)
    GC.gc()
    baseline = rss_mib()

    fx = fixture_paths(dir)
    t0 = time()
    circuit, peak_read = with_peak_rss(() -> read_circuit(fx.config; variables = fx.variables))
    t_read = time() - t0
    held_read = rss_mib()                                 # circuit alive, before the build
    t0 = time()
    net, peak_build = with_peak_rss(() -> build_network(circuit; dt = 0.25))
    t_build = time() - t0
    n_edges = count_edges(circuit)
    stored = sum(length(s.W) for s in values(net.model.syn))
    circuit = nothing
    GC.gc()
    after_release = rss_mib()                             # the model alone
    println(JSON.json(Dict("mode" => "memory", "edges" => n_edges, "synapses_stored" => stored,
        "synapse_objects" => length(net.model.syn), "baseline_mib" => baseline,
        "read_peak_mib" => peak_read, "read_held_mib" => held_read, "build_peak_mib" => peak_build,
        "model_alone_mib" => after_release,
        "read_peak_bytes_per_edge" => (peak_read - baseline) * 2^20 / n_edges,
        "total_peak_bytes_per_edge" => (peak_build - baseline) * 2^20 / n_edges,
        "build_extra_bytes_per_edge" => (peak_build - held_read) * 2^20 / n_edges,
        "model_bytes_per_edge" => (after_release - baseline) * 2^20 / n_edges,
        "model_bytes_per_stored_synapse" => (after_release - baseline) * 2^20 / stored,
        "synapse_summarysize_bytes_per_edge" => Base.summarysize(net.model.syn) / n_edges,
        "read_seconds" => t_read, "build_seconds" => t_build)))
end

function delays(dir, mode)
    # `common` rewrites the delays of the edge-type table in place: use a copy of the fixture.
    mode == "common" && (dir = make_delays_common_copy(dir))
    fx = fixture_paths(dir)
    t_build = @elapsed net = import_bmtk_config(fx.config; dt = 0.25, variables = fx.variables)
    n_syn = length(net.model.syn)
    stored = sum(length(s.W) for s in values(net.model.syn))
    # Run: a warm-up step, then 400 steps (100 ms) timed.
    sim!(net.model, 1.0; dt = Float32(net.dt))
    t_run = @elapsed sim!(net.model, 100.0; dt = Float32(net.dt))
    n_single = count(s -> length(unique(s.param.delaytime)) == 1, values(net.model.syn))
    max_steps = maximum(r["max_delay_steps"] for r in values(net.report))
    println(JSON.json(Dict("mode" => "delays-$mode", "synapse_objects" => n_syn,
        "synapses_stored" => stored, "objects_with_one_delay" => n_single,
        "max_delay_steps" => max_steps, "build_seconds" => t_build,
        "ms_per_step" => 1000t_run / 400)))
end

mode = ARGS[1]
if mode == "write"
    dir = ARGS[2]
    mkpath(dir)
    n_types = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 3
    fx = write_fixture(dir, parse(Int, ARGS[3]), parse(Int, ARGS[4]), n_types;
                       delay_dataset = length(ARGS) >= 6 && ARGS[6] == "per_edge_delays")
    println(JSON.json(Dict("mode" => "write", "edges" => length(fx.v1.sources) + length(fx.lgn.sources) +
                           length(fx.bkg.sources), "dir" => dir)))
elseif mode == "memory"
    memory(ARGS[2])
elseif mode == "delays"
    delays(ARGS[2], ARGS[3])
else
    error("mode must be write, memory or delays")
end
