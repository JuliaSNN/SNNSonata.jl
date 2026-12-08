# Reader and builder speed on a circuit with 1e3 nodes and about 1e5 edges.
#
#     julia --project=bench -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#     julia --project=bench bench/read_bench.jl
#
# Inputs:  none. A random IF network (1000 neurons, connection probability 0.1, random
#          per-synapse delays) is written with `export_network` into a temporary folder.
# Outputs: a Markdown table on stdout: median wall time (s) and allocated memory (MiB) of
#          `read_circuit` and `build_network` over 5 warm repetitions.

using SNNSonata
using SNNModels
using Distributions: Uniform
using Random
using Statistics: median

const N_NEURONS = 1000
const P_CONNECT = 0.1
const REPETITIONS = 5

# ---------------------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------------------

function write_bench_circuit(dir)
    Random.seed!(1)
    E = IF(N = N_NEURONS, name = "E")
    EE = SpikingSynapse(E, E, :ge; conn = (p = P_CONNECT, μ = 1.0), delay_dist = Uniform(1.0, 3.0))
    return export_network(compose(; E, EE, silent = true), dir)
end

# ---------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------

# Median time and allocation of `f()` over REPETITIONS runs, after one warm-up run (which
# includes compilation and is discarded).
function measure(f)
    f()
    stats = [@timed(f()) for _ in 1:REPETITIONS]
    return median(s.time for s in stats), median(s.bytes for s in stats) / 2^20
end

cfg = write_bench_circuit(mktempdir())
circuit = read_circuit(cfg)
n_edges = length(circuit.edges["EE"].source_node_id)

read_time, read_mib = measure(() -> read_circuit(cfg))
build_time, build_mib = measure(() -> build_network(circuit))
roundtrip_time, roundtrip_mib = measure(() -> build_network(cfg))

println("Circuit: $N_NEURONS nodes, $n_edges edges, Julia $VERSION, $(Threads.nthreads()) thread(s)\n")
println("| step | median time (s) | allocated (MiB) |")
println("|---|---|---|")
for (name, t, mib) in (("read_circuit(cfg)", read_time, read_mib),
                       ("build_network(circuit)", build_time, build_mib),
                       ("build_network(cfg)", roundtrip_time, roundtrip_mib))
    println("| `", name, "` | ", round(t; digits = 4), " | ", round(mib; digits = 1), " |")
end
