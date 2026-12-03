# Generator of a circuit with the layout of AllenInstitute/sonata examples/300_pointneurons
# (BMTK-generated), written with HDF5.jl directly so that the reader meets foreign-shaped
# files: no `population` column in the type tables, `point_process` model type, legacy
# spike input, edges sorted by target, an `indices/` group, delays only in a types table.
#
# Counts follow the original example. Connectivity is random (seeded) with the original
# number of distinct pairs per edge type. Only the 472363762 parameter set is copied from
# the original; the other four parameter sets are synthetic but plausible.
#
# Uses `write_node_population!`, `write_edge_population!`, `write_json`, `write_lines` and
# `fixture_root_attributes!` from fixtures/small_circuit.jl.

using Random

# ---------------------------------------------------------------------------------------
# Constants of the example
# ---------------------------------------------------------------------------------------

# Internal node types in row order: (type id, count, ei, dynamics file).
const P300_NODE_TYPES = [(100, 80, "e", "472363762_point.json"),
                         (101, 80, "e", "473863510_point.json"),
                         (102, 80, "e", "473863035_point.json"),
                         (103, 30, "i", "472912177_point.json"),
                         (104, 30, "i", "473862421_point.json")]

const P300_N_INTERNAL = 300
const P300_N_EXTERNAL = 100
const P300_EXC_IDS = 0:239     # rows of types 100-102
const P300_INH_IDS = 240:299   # rows of types 103-104

# Internal edge types: (type id, sources, targets, count, weight, synapse file).
const P300_INTERNAL_EDGES = [(100, P300_EXC_IDS, P300_EXC_IDS, 11428, 2.5, "ExcToExc.json"),
                             (101, P300_EXC_IDS, P300_INH_IDS, 7188, 7.0, "ExcToInh.json"),
                             (102, P300_INH_IDS, P300_EXC_IDS, 7171, -7.5, "InhToExc.json"),
                             (103, P300_INH_IDS, P300_INH_IDS, 1801, -3.0, "InhToInh.json")]

# External edge types: (type id, targets, count, weight, synapse file).
const P300_EXTERNAL_EDGES = [(100, P300_EXC_IDS, 16669, 50.0, "ExcToExc.json"),
                             (101, P300_INH_IDS, 4175, 65.0, "ExcToInh.json")]

const P300_N_INPUT_SPIKES = 4334

# NEST iaf_psc_alpha parameters; the first set is the original 472363762_point.json.
const P300_DYNAMICS = Dict(
    "472363762_point.json" => Dict("I_e" => 0.0, "tau_m" => 44.9, "C_m" => 239.0, "t_ref" => 3.0,
                                   "E_L" => -78.0, "V_th" => -43.0, "V_reset" => -55.0),
    "473863510_point.json" => Dict("I_e" => 0.0, "tau_m" => 22.2, "C_m" => 47.1, "t_ref" => 3.0,
                                   "E_L" => -73.0, "V_th" => -51.0, "V_reset" => -62.0),
    "473863035_point.json" => Dict("I_e" => 0.0, "tau_m" => 26.5, "C_m" => 72.1, "t_ref" => 3.0,
                                   "E_L" => -73.5, "V_th" => -49.5, "V_reset" => -61.0),
    "472912177_point.json" => Dict("I_e" => 0.0, "tau_m" => 7.3, "C_m" => 21.6, "t_ref" => 2.0,
                                   "E_L" => -79.0, "V_th" => -48.5, "V_reset" => -65.0),
    "473862421_point.json" => Dict("I_e" => 0.0, "tau_m" => 8.1, "C_m" => 30.2, "t_ref" => 2.0,
                                   "E_L" => -77.5, "V_th" => -47.0, "V_reset" => -64.0))

# ---------------------------------------------------------------------------------------
# Random connectivity
# ---------------------------------------------------------------------------------------

# `count` distinct (source, target) pairs drawn without replacement; self pairs allowed.
function p300_pairs(rng, sources, targets, count)
    picks = randperm(rng, length(sources) * length(targets))[1:count]
    pairs = [(sources[(p - 1) ÷ length(targets) + 1], targets[(p - 1) % length(targets) + 1])
             for p in picks]
    return first.(pairs), last.(pairs)
end

# Concatenate edge types and sort all edges by target (then source), as BMTK writes them.
function p300_sorted_edges(blocks)
    sources = reduce(vcat, [b.sources for b in blocks])
    targets = reduce(vcat, [b.targets for b in blocks])
    types = reduce(vcat, [fill(b.type_id, length(b.sources)) for b in blocks])
    weights = reduce(vcat, [fill(b.weight, length(b.sources)) for b in blocks])
    order = sortperm(collect(zip(targets, sources)))
    return (sources = sources[order], targets = targets[order], types = types[order],
            weights = weights[order])
end

# ---------------------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------------------

function p300_write_nodes(dir)
    rng = Xoshiro(7)
    internal_types = reduce(vcat, [fill(t, n) for (t, n, _, _) in P300_NODE_TYPES])
    positions = Dict{String,Any}(c => 100 .* rand(rng, P300_N_INTERNAL) for c in ("x", "y", "z"))
    positions["rotation_angle_yaxis"] = 2π .* rand(rng, P300_N_INTERNAL)

    h5open(joinpath(dir, "network", "internal_nodes.h5"), "w") do file
        fixture_root_attributes!(file)
        write_node_population!(file, "internal"; type_ids = internal_types, group_columns = positions)
    end
    h5open(joinpath(dir, "network", "external_nodes.h5"), "w") do file
        fixture_root_attributes!(file)
        write_node_population!(file, "external"; type_ids = fill(100, P300_N_EXTERNAL))
    end

    write_lines(joinpath(dir, "network", "internal_node_types.csv"),
                ["node_type_id ei model_template model_type dynamics_params model_name";
                 # Row order of the original file: 104 first.
                 ["$t $ei nest:iaf_psc_alpha point_process $f cell$t"
                  for (t, _, ei, f) in P300_NODE_TYPES[[5, 1, 2, 3, 4]]]])
    write_lines(joinpath(dir, "network", "external_node_types.csv"),
                ["node_type_id model_type ei", "100 virtual e"])
end

function p300_write_edges(dir, rng)
    internal = p300_sorted_edges([(type_id = t, weight = w, zip((:sources, :targets),
                                   p300_pairs(rng, s, g, n))...)
                                  for (t, s, g, n, w, _) in P300_INTERNAL_EDGES])
    external = p300_sorted_edges([(type_id = t, weight = w, zip((:sources, :targets),
                                   p300_pairs(rng, 0:P300_N_EXTERNAL-1, g, n))...)
                                  for (t, g, n, w, _) in P300_EXTERNAL_EDGES])

    for (file_name, pop, source, edges) in
        (("internal_internal_edges.h5", "internal_to_internal", "internal", internal),
         ("external_internal_edges.h5", "external_to_internal", "external", external))
        h5open(joinpath(dir, "network", file_name), "w") do file
            fixture_root_attributes!(file)
            group = write_edge_population!(file, pop; source, target = "internal",
                                           sources = edges.sources, targets = edges.targets,
                                           type_ids = edges.types,
                                           columns = Dict{String,Any}("syn_weight" => edges.weights))
            # BMTK index structure: must be ignored by the reader.
            create_group(group, "indices/source_to_target")["node_id_to_range"] = zeros(UInt64, 3, 2)
        end
    end

    write_lines(joinpath(dir, "network", "internal_internal_edge_types.csv"),
                ["edge_type_id target_query source_query delay dynamics_params model_template";
                 ["$t ei=='x' ei=='y' 2.0 $f static_synapse" for (t, _, _, _, _, f) in P300_INTERNAL_EDGES]])
    write_lines(joinpath(dir, "network", "external_internal_edge_types.csv"),
                ["edge_type_id target_query source_query dynamics_params model_template";
                 ["$t ei=='x' * $f static_synapse" for (t, _, _, _, f) in P300_EXTERNAL_EDGES]])
    return internal, external
end

# Legacy BMTK spike layout: /spikes/gids and /spikes/timestamps, sorted by id.
function p300_write_spikes(dir, rng)
    ids = rand(rng, 0:P300_N_EXTERNAL-1, P300_N_INPUT_SPIKES)
    times = 3000.0 .* rand(rng, P300_N_INPUT_SPIKES)
    order = sortperm(collect(zip(ids, times)))
    mkpath(joinpath(dir, "inputs"))
    h5open(joinpath(dir, "inputs", "external_spike_trains.h5"), "w") do file
        group = create_group(file, "spikes")
        group["gids"] = Vector{UInt64}(ids[order])
        group["timestamps"] = times[order]
        attributes(group)["sorting"] = "by_gid"
    end
end

function p300_write_configs(dir)
    write_json(joinpath(dir, "config.json"),
               Dict("network" => "./circuit_config.json", "simulation" => "./simulation_config.json"))
    write_json(joinpath(dir, "circuit_config.json"), Dict(
        "manifest" => Dict("\$NETWORK_DIR" => "./network", "\$COMPONENT_DIR" => "./components"),
        "components" => Dict("point_neuron_models_dir" => "\$COMPONENT_DIR/cell_models",
                             "synaptic_models_dir" => "\$COMPONENT_DIR/synaptic_models"),
        "networks" => Dict(
            "nodes" => [Dict("nodes_file" => "\$NETWORK_DIR/internal_nodes.h5",
                             "node_types_file" => "\$NETWORK_DIR/internal_node_types.csv"),
                        Dict("nodes_file" => "\$NETWORK_DIR/external_nodes.h5",
                             "node_types_file" => "\$NETWORK_DIR/external_node_types.csv")],
            "edges" => [Dict("edges_file" => "\$NETWORK_DIR/internal_internal_edges.h5",
                             "edge_types_file" => "\$NETWORK_DIR/internal_internal_edge_types.csv",
                             "enabled" => true),
                        Dict("edges_file" => "\$NETWORK_DIR/external_internal_edges.h5",
                             "edge_types_file" => "\$NETWORK_DIR/external_internal_edge_types.csv")]),
        "target_simulator" => "NEST"))
    write_json(joinpath(dir, "simulation_config.json"), Dict(
        "manifest" => Dict("\$BASE_DIR" => ".", "\$OUTPUT_DIR" => "\$BASE_DIR/output",
                           "\$INPUT_DIR" => "\$BASE_DIR/inputs"),
        "run" => Dict("tstop" => 1500.0, "dt" => 0.01, "nsteps_block" => 5000),
        "conditions" => Dict("celsius" => 34.0, "v_init" => -80),
        "node_sets_file" => "\$BASE_DIR/node_sets.json",
        "inputs" => Dict("external_spike_trains" => Dict(
            "input_type" => "spikes", "module" => "h5",
            "input_file" => "\$INPUT_DIR/external_spike_trains.h5", "node_set" => "external")),
        "output" => Dict("output_dir" => "\$OUTPUT_DIR", "spikes_file" => "spikes.h5"),
        "reports" => Dict("membrane_potential" => Dict("cells" => "recorded_cells",
                                                       "variable_name" => "V_m",
                                                       "module" => "multimeter_report"))))
    write_json(joinpath(dir, "node_sets.json"), Dict(
        "external" => Dict("population" => "external"),
        "recorded_cells" => Dict("population" => "internal", "node_type_id" => [100, 103])))
end

function p300_write_components(dir)
    for (file, params) in P300_DYNAMICS
        write_json(joinpath(dir, "components", "cell_models", file), params)
    end
    for file in ("ExcToExc.json", "ExcToInh.json", "InhToExc.json", "InhToInh.json")
        write_json(joinpath(dir, "components", "synaptic_models", file), Dict{String,Any}())
    end
end

"""
    write_pointneurons300(dir; seed = 1) -> (internal, external)

Write the whole circuit under `dir`; return the internal and external edge lists
(sources, targets, types, weights) for the assertions.
"""
function write_pointneurons300(dir; seed = 1)
    rng = Xoshiro(seed)
    mkpath(joinpath(dir, "network"))
    p300_write_nodes(dir)
    edges = p300_write_edges(dir, rng)
    p300_write_spikes(dir, rng)
    p300_write_configs(dir)
    p300_write_components(dir)
    return edges
end
