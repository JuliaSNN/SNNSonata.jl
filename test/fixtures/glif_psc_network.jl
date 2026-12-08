# Generator of a small BMTK-style network of `nest:glif_psc_double_alpha` point neurons, with
# the layout of the cluster network `small_nll` (V1 + LGN + background), written with HDF5.jl
# directly so that the reader meets foreign-shaped files:
#   - one BMTK run config (`config.json`: manifest, components, networks, inputs, run) and no
#     circuit_config.json; the input directories are manifest variables `$LGNINPUT_DIR` and
#     `$BKGINPUT_DIR`, defined in `config_vars.json` and left undefined in `config.json`;
#   - node population `v1` with three node types of different receptor arrays (2, 3 and 2
#     ports), model_type point_process, per-node group columns that are not dynamics;
#   - virtual populations `lgn` and `bkg`;
#   - edge populations `v1_to_v1` (`n_syns_` column, which BMTK ignores), `lgn_to_v1` (float64
#     weights) and `bkg_to_v1` (`nsyns` column and float32 weights, which BMTK multiplies);
#     delay and receptor_type per edge type; spike files in the SONATA layout.
# Every count is a keyword so that tests and benchmarks can scale the network.
#
# Uses `write_node_population!`, `write_edge_population!`, `write_json`, `write_lines` and
# `fixture_root_attributes!` from fixtures/small_circuit.jl.

using Random

# ---------------------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------------------

# Dynamics of the three V1 node types (NEST glif_psc_double_alpha, GLIF 3 = LIF-ASC).
# Potentials mV, C pF, g nS, t_ref ms, asc_decay 1/ms, asc_amps pA.
function glif_fixture_dynamics(type_index::Integer; variant::Integer = 0)
    base = Dict{String,Any}(
        "spike_dependent_threshold" => false, "after_spike_currents" => true,
        "adapting_threshold" => false,
        "C_m" => 70.0 + 20type_index, "g" => 6.0 + 2type_index, "E_L" => -75.0 - type_index,
        "V_m" => -75.0 - type_index, "V_th" => -50.0 - type_index, "V_reset" => -75.0 - type_index,
        "t_ref" => 2.0 + 0.5type_index,
        "asc_init" => [0.0, 0.0], "asc_decay" => [0.003 * type_index, 0.1], "asc_r" => [1.0, 1.0],
        "asc_amps" => [-9.0 * type_index, -30.0 * type_index])
    ports = [2, 3, 2][type_index]
    # A variant keeps the port kinetics and changes the neuron parameters (same class, other set).
    base["V_th"] -= 2.0variant; base["C_m"] += 7.0variant; base["g"] += 0.5variant
    base["t_ref"] += 0.25variant; base["asc_amps"] = base["asc_amps"] .* (1 + 0.3variant)
    base["tau_syn_fast"] = [2.0 + 0.5k + 0.1type_index for k in 1:ports]
    base["tau_syn_slow"] = [6.0 + 1.5k + 0.2type_index for k in 1:ports]
    base["amp_slow"] = [0.3 - 0.05k + 0.02type_index for k in 1:ports]
    return base
end

# (type id, file name, number of ports) of the first `n_types` node types; type `t` uses the
# dynamics of base type `1 + (t - 1) % 3`.
glif_fixture_types(n_types = 3) = [(99 + t, "type$(99 + t)_glif_lif_asc_config.json", (2, 3, 2)[1 + (t - 1) % 3])
                                   for t in 1:n_types]
const GLIF_FIXTURE_TYPES = glif_fixture_types(3)

# ---------------------------------------------------------------------------------------
# Edge types: (edge type id, delay ms, receptor port) per population
# ---------------------------------------------------------------------------------------

# Edge type of a v1 -> v1 edge from source type index a to target type index b (1-based):
# a distinct delay for every pair, receptor port 1 or 2 (every type has at least two ports); port 2
# carries inhibitory (negative) weights, port 1 excitatory ones, as in small_nll where a port is one
# presynaptic group (which source group has port 2 depends on the target type: two permutations).
glif_fixture_v1_edge_type(a, b, n_types = 3) = 100 + n_types * (a - 1) + (b - 1)
glif_fixture_v1_delay(a, b, n_types = 3) = round(0.88 + 0.04 * ((n_types * (a - 1) + b - 1) * 7 % 53); digits = 3)
glif_fixture_v1_port(a, b) = 1 + (a + b) % 2

const GLIF_FIXTURE_LGN_EDGE_TYPE = (100, 1.7, 1)
# Second LGN edge type of `lgn_multi = true`: (id, delay ms, port, file); weights differ per edge.
const GLIF_FIXTURE_LGN_EDGE_TYPE_2 = (101, 1.62, 1, "lgn_rec2.json")
const GLIF_FIXTURE_BKG_EDGE_TYPE = (100, 1.0, 1)

# ---------------------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------------------

# `count` distinct (source, target) pairs drawn without replacement (by rejection when the
# pair space is much larger than `count`, so that large fixtures stay cheap).
function glif_fixture_pairs(rng, sources, targets, count)
    space = length(sources) * length(targets)
    count = min(count, space)
    picks = if space <= 8count
        randperm(rng, space)[1:count]
    else
        chosen = Set{Int}()
        while length(chosen) < count
            push!(chosen, rand(rng, 1:space))
        end
        collect(chosen)
    end
    pairs = [(sources[(p - 1) ÷ length(targets) + 1], targets[(p - 1) % length(targets) + 1])
             for p in picks]
    return first.(pairs), last.(pairs)
end

"""
    write_glif_psc_network(dir; n_v1 = 60, n_lgn = 20, n_bkg = 5, k_v1 = 8, k_lgn = 6,
                           k_bkg = 2, n_types = 3, tstop = 200.0, dt = 0.25, seed = 1,
                           multapse = false, delay_dataset = false, classes = :per_type,
                           variants = false, lgn_multi = false, rich_synaptic = false) -> NamedTuple

Write the network and one run config under `dir`; `k_*` is the mean in-degree of every V1
neuron from V1, LGN and background; `n_types` V1 node types (parameters cycle through the
three base types) give `n_types^2` v1 -> v1 edge types with 53 distinct delays.
`delay_dataset = true` writes a per-edge `delay` dataset in the v1 edges (the edge-type delay
plus 0, 0.25 or 0.5 ms), so that one block holds several delays. `multapse = true` repeats the first V1 edge.
`classes = :by_base` gives node types that share a base type (type `t` and `t + 3`) the same
`pop_name` class, so that they merge into one GLIF population; `variants = true` gives type `t`
the neuron parameters of its base type shifted by `(t - 1) ÷ 3` (same kinetics, other parameter
set). `lgn_multi = true` adds a second LGN edge type (other delay, same port) and 1 to 3 extra
edges with other weights for a third of the LGN pairs (several SONATA edges per pair). `rich_synaptic = true`
writes one synaptic json file per v1 edge type, each with `receptor_type` and keys that differ between files
but are irrelevant to a static synapse (`delay`, `weight`, `syn_weight`), and extra edge-types columns
(`weight_function`, a descriptive `pop_descr`). Returns the
paths (`config`, `variables`, `lgn_spikes`, `bkg_spikes`), the node type of every V1 row and
the edge lists (`v1`, `lgn`, `bkg`: sources, targets, types, weights, nsyns, delays).
"""
function write_glif_psc_network(dir; n_v1 = 60, n_lgn = 20, n_bkg = 5, k_v1 = 8, k_lgn = 6,
                                k_bkg = 2, n_types = 3, tstop = 200.0, dt = 0.25, seed = 1, multapse = false,
                                delay_dataset = false, classes = :per_type, variants = false,
                                lgn_multi = false, rich_synaptic = false)
    rng = Xoshiro(seed)
    net = joinpath(dir, "network")
    mkpath(net)

    # ---- nodes -------------------------------------------------------------------------
    types = glif_fixture_types(n_types)
    type_index = [1 + (i - 1) % n_types for i in 1:n_v1]         # 1, 2, 3, 1, 2, 3, ...
    type_ids = [types[t][1] for t in type_index]
    columns = Dict{String,Any}("x" => 100 .* rand(rng, n_v1), "y" => 100 .* rand(rng, n_v1),
                               "z" => 100 .* rand(rng, n_v1), "tuning_angle" => 360 .* rand(rng, n_v1),
                               "target_sizes" => rand(rng, n_v1))
    h5open(joinpath(net, "v1_nodes.h5"), "w") do file
        fixture_root_attributes!(file)
        write_node_population!(file, "v1"; type_ids, group_columns = columns)
    end
    write_lines(joinpath(net, "v1_node_types.csv"),
                ["node_type_id model_type model_template dynamics_params pop_name";
                 ["$id point_process nest:glif_psc_double_alpha $file class$(classes == :by_base ? 1 + (t - 1) % 3 : id)"
                  for (t, (id, file, _)) in enumerate(types)]])
    for (name, n) in (("lgn", n_lgn), ("bkg", n_bkg))
        h5open(joinpath(net, "$(name)_nodes.h5"), "w") do file
            fixture_root_attributes!(file)
            write_node_population!(file, name; type_ids = fill(100, n))
        end
        write_lines(joinpath(net, "$(name)_node_types.csv"),
                    ["node_type_id model_type", "100 virtual"])
    end

    # ---- edges -------------------------------------------------------------------------
    rows_of_type = [findall(==(t), type_index) .- 1 for t in 1:n_types]    # 0-based node ids
    v1_blocks = []
    for a in 1:n_types, b in 1:n_types
        n_edges = max(1, round(Int, k_v1 * length(rows_of_type[b]) / n_types))
        s, t = glif_fixture_pairs(rng, rows_of_type[a], rows_of_type[b], n_edges)
        keep = s .!= t                                               # no autapses in the file
        push!(v1_blocks, (a = a, b = b, sources = s[keep], targets = t[keep]))
    end
    v1 = glif_fixture_assemble(rng, v1_blocks, (blk -> glif_fixture_v1_edge_type(blk.a, blk.b, n_types)),
                               (blk -> glif_fixture_v1_delay(blk.a, blk.b, n_types)),
                               (blk -> glif_fixture_v1_port(blk.a, blk.b) == 2 ? -1.0 : 1.0); nsyns_column = false)
    multapse && length(v1.sources) > 0 &&
        glif_fixture_repeat_first!(v1)
    delay_dataset && (v1 = merge(v1, (delays = v1.delays .+ 0.25 .* rand(rng, 0:2, length(v1.delays)),)))
    lgn_block = [(a = 0, b = 0, zip((:sources, :targets), glif_fixture_pairs(rng, 0:n_lgn-1, 0:n_v1-1, k_lgn * n_v1))...)]
    lgn = glif_fixture_assemble(rng, lgn_block, (_ -> GLIF_FIXTURE_LGN_EDGE_TYPE[1]),
                                (_ -> GLIF_FIXTURE_LGN_EDGE_TYPE[2]), (_ -> 1.0); nsyns_column = false)
    bkg_block = [(a = 0, b = 0, zip((:sources, :targets), glif_fixture_pairs(rng, 0:n_bkg-1, 0:n_v1-1, k_bkg * n_v1))...)]
    bkg = glif_fixture_assemble(rng, bkg_block, (_ -> GLIF_FIXTURE_BKG_EDGE_TYPE[1]),
                                (_ -> GLIF_FIXTURE_BKG_EDGE_TYPE[2]), (_ -> 1.0); nsyns_column = true)

    lgn_multi && (lgn = glif_fixture_add_lgn_multi(rng, lgn))
    v1_extra = Dict{String,Any}("n_syns_" => rand(rng, 1:5, length(v1.sources)))
    delay_dataset && (v1_extra["delay"] = v1.delays)
    glif_fixture_write_edges(net, "v1_v1_edges.h5", "v1_to_v1", "v1", "v1", v1; extra = v1_extra)
    glif_fixture_write_edges(net, "lgn_v1_edges.h5", "lgn_to_v1", "lgn", "v1", lgn)
    glif_fixture_write_edges(net, "bkg_v1_edges.h5", "bkg_to_v1", "bkg", "v1", bkg;
                             extra = Dict("nsyns" => bkg.nsyns), weight_type = Float32)

    rich_file(a, b) = "syn_v1_$(glif_fixture_v1_edge_type(a, b, n_types)).json"
    write_lines(joinpath(net, "v1_v1_edge_types.csv"),
                ["edge_type_id target_query source_query delay dynamics_params model_template" * (rich_synaptic ? " weight_function pop_descr PSP_correction PSP_lognorm_scale PSP_lognorm_shape" : "");
                 ["$(glif_fixture_v1_edge_type(a, b, n_types)) t$b t$a $(glif_fixture_v1_delay(a, b, n_types)) " *
                  "$(rich_synaptic ? rich_file(a, b) : "rec$(glif_fixture_v1_port(a, b)).json") static_synapse" *
                  (rich_synaptic ? " weight_function_recurrent d$(a)_$(b) " *
                   "$(1 + glif_fixture_v1_edge_type(a, b, n_types) / 7) $(glif_fixture_v1_edge_type(a, b, n_types) / 3) " *
                   "$(glif_fixture_v1_edge_type(a, b, n_types) / 11)" : "")
                  for a in 1:n_types for b in 1:n_types]])
    if rich_synaptic
        for a in 1:n_types, b in 1:n_types
            id = glif_fixture_v1_edge_type(a, b, n_types)
            write_json(joinpath(dir, "components", "synaptic_models", rich_file(a, b)),
                       Dict("receptor_type" => glif_fixture_v1_port(a, b), "delay" => 0.5 + id / 100,
                            "weight" => 3.0 + id, "syn_weight" => 7.0 - id / 10))
        end
    end
    write_lines(joinpath(net, "lgn_v1_edge_types.csv"),
                ["edge_type_id target_query source_query delay dynamics_params model_template";
                 "100 * * $(GLIF_FIXTURE_LGN_EDGE_TYPE[2]) rec$(GLIF_FIXTURE_LGN_EDGE_TYPE[3]).json static_synapse";
                 lgn_multi ? ["101 * * $(GLIF_FIXTURE_LGN_EDGE_TYPE_2[2]) $(GLIF_FIXTURE_LGN_EDGE_TYPE_2[4]) static_synapse"] : String[]])
    write_lines(joinpath(net, "bkg_v1_edge_types.csv"),
                ["edge_type_id target_query source_query delay dynamics_params model_template",
                 "100 * * $(GLIF_FIXTURE_BKG_EDGE_TYPE[2]) rec$(GLIF_FIXTURE_BKG_EDGE_TYPE[3]).json static_synapse"])

    # ---- components --------------------------------------------------------------------
    for (t, (_, file, _)) in enumerate(types)
        write_json(joinpath(dir, "components", "cell_models", file),
                   glif_fixture_dynamics(1 + (t - 1) % 3; variant = variants ? (t - 1) ÷ 3 : 0))
    end
    write_json(joinpath(dir, "components", "synaptic_models", GLIF_FIXTURE_LGN_EDGE_TYPE_2[4]),
               Dict("receptor_type" => GLIF_FIXTURE_LGN_EDGE_TYPE_2[3]))
    for k in 1:3
        write_json(joinpath(dir, "components", "synaptic_models", "rec$k.json"),
                   Dict("receptor_type" => k))
    end

    # ---- inputs and configs ------------------------------------------------------------
    lgn_spikes = glif_fixture_spikes(rng, joinpath(dir, "inputs", "lgn", "spikes.h5"), "lgn", n_lgn, 12, tstop)
    bkg_spikes = glif_fixture_spikes(rng, joinpath(dir, "inputs", "bkg", "bkg_spikes.h5"), "bkg", n_bkg, 20, tstop)
    config = glif_fixture_write_config(dir, tstop, dt)
    variables = write_json(joinpath(dir, "config_vars.json"),
                           Dict("LGNINPUT_DIR" => joinpath(dir, "inputs", "lgn"),
                                "BKGINPUT_DIR" => joinpath(dir, "inputs", "bkg")))
    return (config = config, variables = variables, lgn_spikes = lgn_spikes, bkg_spikes = bkg_spikes,
            type_index = type_index, v1 = v1, lgn = lgn, bkg = bkg, dir = dir)
end

# Concatenate blocks into one edge list sorted by target then source, with weights
# `sign * (0.5 + rand)` pA times 20, an `nsyns` (1..4) and the delay of the block.
function glif_fixture_assemble(rng, blocks, type_of, delay_of, sign_of; nsyns_column)
    sources = reduce(vcat, [b.sources for b in blocks])
    targets = reduce(vcat, [b.targets for b in blocks])
    types = reduce(vcat, [fill(type_of(b), length(b.sources)) for b in blocks])
    delays = Float64.(reduce(vcat, [fill(delay_of(b), length(b.sources)) for b in blocks]))
    signs = reduce(vcat, [fill(sign_of(b), length(b.sources)) for b in blocks])
    weights = signs .* 20 .* (0.5 .+ rand(rng, length(sources)))
    nsyns = rand(rng, 1:4, length(sources))
    order = sortperm(Int64.(targets) .* (maximum(sources) + 1) .+ Int64.(sources))
    return (sources = sources[order], targets = targets[order], types = types[order],
            weights = weights[order], nsyns = nsyns[order], delays = delays[order])
end

# LGN edges of the second edge type and extra edges on a third of the pairs: every pair that gets
# extras ends up with 2 to 4 SONATA edges of different weights (some under the second edge type).
function glif_fixture_add_lgn_multi(rng, lgn)
    sources, targets, types = copy(lgn.sources), copy(lgn.targets), copy(lgn.types)
    weights, nsyns, delays = copy(lgn.weights), copy(lgn.nsyns), copy(lgn.delays)
    for p in 1:3:length(lgn.sources), _ in 1:rand(rng, 1:3)
        second = rand(rng, Bool)
        push!(sources, lgn.sources[p]); push!(targets, lgn.targets[p])
        push!(types, second ? GLIF_FIXTURE_LGN_EDGE_TYPE_2[1] : GLIF_FIXTURE_LGN_EDGE_TYPE[1])
        push!(weights, 20 * (0.5 + rand(rng))); push!(nsyns, 1)
        push!(delays, second ? GLIF_FIXTURE_LGN_EDGE_TYPE_2[2] : GLIF_FIXTURE_LGN_EDGE_TYPE[2])
    end
    order = sortperm(Int64.(targets) .* (maximum(sources) + 1) .+ Int64.(sources); alg = Base.Sort.DEFAULT_STABLE)
    return (sources = sources[order], targets = targets[order], types = types[order],
            weights = weights[order], nsyns = nsyns[order], delays = delays[order])
end

# A second copy of the first edge (a multapse with the same delay).
function glif_fixture_repeat_first!(edges)
    for name in propertynames(edges)
        push!(getproperty(edges, name), first(getproperty(edges, name)))
    end
    return edges
end

function glif_fixture_write_edges(net, file_name, pop, source, target, edges; extra = Dict{String,Any}(),
                                  weight_type = Float64)
    h5open(joinpath(net, file_name), "w") do file
        fixture_root_attributes!(file)
        columns = Dict{String,Any}("syn_weight" => weight_type.(edges.weights))
        merge!(columns, extra)
        write_edge_population!(file, pop; source, target, sources = edges.sources,
                               targets = edges.targets, type_ids = edges.types, columns)
    end
end

# SONATA spike file of one population: `per_node` spikes per node, uniform in (0, tstop).
function glif_fixture_spikes(rng, path, pop, n, per_node, tstop)
    ids = repeat(0:n-1, inner = per_node)
    times = tstop .* rand(rng, length(ids))
    order = sortperm(times)
    mkpath(dirname(path))
    h5open(path, "w") do file
        group = create_group(file, "spikes/$pop")
        group["timestamps"] = times[order]
        group["node_ids"] = Vector{UInt64}(ids[order])
        attributes(group)["sorting"] = "by_time"
        attributes(group["timestamps"])["units"] = "ms"
    end
    return path
end

# BMTK run config: everything in one file; the input directories are manifest variables
# that the caller must define (`variables`).
function glif_fixture_write_config(dir, tstop, dt)
    write_json(joinpath(dir, "config.json"), Dict(
        "target_simulator" => "NEST",
        "manifest" => Dict("\$BASE_DIR" => "\${configdir}", "\$NETWORK_DIR" => "\$BASE_DIR/network",
                           "\$COMPONENTS_DIR" => "\$BASE_DIR/components",
                           "\$OUTPUT_DIR" => "\$BASE_DIR/output"),
        "run" => Dict("tstop" => tstop, "dt" => dt),
        "components" => Dict("point_neuron_models_dir" => "\$COMPONENTS_DIR/cell_models",
                             "synaptic_models_dir" => "\$COMPONENTS_DIR/synaptic_models"),
        "networks" => Dict(
            "nodes" => [Dict("nodes_file" => "\$NETWORK_DIR/v1_nodes.h5", "node_types_file" => "\$NETWORK_DIR/v1_node_types.csv"),
                        Dict("nodes_file" => "\$NETWORK_DIR/lgn_nodes.h5", "node_types_file" => "\$NETWORK_DIR/lgn_node_types.csv"),
                        Dict("nodes_file" => "\$NETWORK_DIR/bkg_nodes.h5", "node_types_file" => "\$NETWORK_DIR/bkg_node_types.csv")],
            "edges" => [Dict("edges_file" => "\$NETWORK_DIR/v1_v1_edges.h5", "edge_types_file" => "\$NETWORK_DIR/v1_v1_edge_types.csv"),
                        Dict("edges_file" => "\$NETWORK_DIR/lgn_v1_edges.h5", "edge_types_file" => "\$NETWORK_DIR/lgn_v1_edge_types.csv"),
                        Dict("edges_file" => "\$NETWORK_DIR/bkg_v1_edges.h5", "edge_types_file" => "\$NETWORK_DIR/bkg_v1_edge_types.csv")]),
        "inputs" => Dict(
            "LGN_spikes" => Dict("input_type" => "spikes", "module" => "sonata",
                                 "input_file" => "\$LGNINPUT_DIR/spikes.h5", "node_set" => "lgn"),
            "BKG_spikes" => Dict("input_type" => "spikes", "module" => "sonata",
                                 "input_file" => "\$BKGINPUT_DIR/bkg_spikes.h5", "node_set" => "bkg")),
        "output" => Dict("output_dir" => "\$OUTPUT_DIR", "spikes_file" => "spikes.h5")))
    return joinpath(dir, "config.json")
end
