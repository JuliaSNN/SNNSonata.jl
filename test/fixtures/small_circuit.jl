# Generator of a small hand-written SONATA circuit, written with HDF5.jl directly (not with
# the package writers) so that the readers are tested on independently made files.
#
# Default circuit (all files under `dir`):
#   node population "cortex": 5 point neurons, node types 100 (rows 1, 3, 5) and 101
#     (rows 2, 4), template nest:iaf_psc_exp, group 0 with a float column `x`;
#   node population "input": 3 virtual nodes, node type 200;
#   edge population "cortex_to_cortex" and "input_to_cortex" (weights and delays in group 0);
#   circuit_config.json, simulation_config.json, node_sets.json, inputs/input_spikes.h5,
#   components/cell_models/{exc,inh}.json.
# Every part can be replaced through keywords, so that build tests can craft variants.

using HDF5
using JSON

# ---------------------------------------------------------------------------------------
# Low-level writers
# ---------------------------------------------------------------------------------------

# Write SONATA root attributes like BMTK does.
function fixture_root_attributes!(file)
    attributes(file)["magic"] = UInt32(0x0A7A)
    attributes(file)["version"] = UInt32[0, 1]
end

# One node population. `group_columns` go to group 0; `node_ids = nothing` omits node_id.
function write_node_population!(file, name; type_ids, node_ids = collect(0:length(type_ids)-1),
                                group_columns = Dict{String,Any}())
    n = length(type_ids)
    group = create_group(file, "nodes/$name")
    node_ids === nothing || (group["node_id"] = Vector{UInt64}(node_ids))
    group["node_type_id"] = Vector{UInt64}(type_ids)
    group["node_group_id"] = zeros(UInt32, n)
    group["node_group_index"] = Vector{UInt64}(0:n-1)
    columns = create_group(group, "0")
    for (column, values) in group_columns
        columns[column] = values
    end
    return group
end

# One edge population; `columns` (e.g. syn_weight, delay) go to group 0.
function write_edge_population!(file, name; source, target, sources, targets, type_ids,
                                columns = Dict{String,Any}())
    e = length(sources)
    group = create_group(file, "edges/$name")
    group["source_node_id"] = Vector{UInt64}(sources)
    attributes(group["source_node_id"])["node_population"] = source
    group["target_node_id"] = Vector{UInt64}(targets)
    attributes(group["target_node_id"])["node_population"] = target
    group["edge_type_id"] = Vector{UInt32}(type_ids)
    group["edge_group_id"] = zeros(UInt16, e)
    group["edge_group_index"] = Vector{UInt32}(0:e-1)
    data = create_group(group, "0")
    for (column, values) in columns
        data[column] = values
    end
    return group
end

write_json(path, value) = (mkpath(dirname(path)); write(path, JSON.json(value; pretty = 2)); path)

write_lines(path, lines) = (mkpath(dirname(path)); write(path, join(lines, "\n") * "\n"); path)

# ---------------------------------------------------------------------------------------
# Default parts
# ---------------------------------------------------------------------------------------

const SMALL_CORTEX_TYPES = [100, 101, 100, 101, 100]

# cortex -> cortex: (source, target, weight, delay); given in target order on purpose.
const SMALL_CORTEX_EDGES = [
    (1, 0, 2.0, 1.5), (3, 0, -4.0, 2.0), (0, 1, 3.0, 1.0),
    (2, 1, 1.0, 2.5), (4, 2, -1.0, 1.0), (0, 4, 5.0, 3.0),
]

# input -> cortex: (source, target, weight, delay)
const SMALL_INPUT_EDGES = [(0, 0, 10.0, 1.0), (1, 2, 10.0, 1.0), (2, 3, 12.0, 1.0)]

function default_node_types()
    return ["node_type_id population model_type model_template dynamics_params ei",
            "100 cortex point_neuron nest:iaf_psc_exp exc.json e",
            "101 cortex point_neuron nest:iaf_psc_exp inh.json i",
            "200 input virtual NULL NULL e"]
end

function default_edge_types()
    return ["edge_type_id population model_template",
            "1 cortex_to_cortex static_synapse",
            "2 input_to_cortex static_synapse"]
end

const SMALL_EXC_PARAMS = Dict("C_m" => 200.0, "tau_m" => 20.0, "E_L" => -70.0,
                              "V_th" => -50.0, "V_reset" => -65.0, "t_ref" => 2.0)
const SMALL_INH_PARAMS = Dict("C_m" => 100.0, "tau_m" => 10.0, "E_L" => -70.0,
                              "V_th" => -52.0, "V_reset" => -60.0, "t_ref" => 1.0)

# Unpack a tuple list into the columns of an edge population.
edge_columns(edges) = (sources = [e[1] for e in edges], targets = [e[2] for e in edges],
                       weights = [Float64(e[3]) for e in edges], delays = [Float64(e[4]) for e in edges])

# ---------------------------------------------------------------------------------------
# Whole circuit
# ---------------------------------------------------------------------------------------

"""
    write_small_circuit(dir; kwargs...) -> path of simulation_config.json

Write the default small circuit; keywords replace parts (see the file header).
"""
function write_small_circuit(dir;
                             cortex_types = SMALL_CORTEX_TYPES,
                             cortex_node_ids = collect(0:length(cortex_types)-1),
                             cortex_edges = SMALL_CORTEX_EDGES,
                             input_edges = SMALL_INPUT_EDGES,
                             node_types = default_node_types(),
                             edge_types = default_edge_types(),
                             with_delays = true,
                             input_spikes = ([0, 1, 2, 0], [5.0, 10.0, 15.0, 20.0]),
                             inputs = nothing,
                             extra_circuit = Dict{String,Any}(),
                             extra_simulation = Dict{String,Any}())
    mkpath(joinpath(dir, "network"))

    h5open(joinpath(dir, "network", "nodes.h5"), "w") do file
        fixture_root_attributes!(file)
        write_node_population!(file, "cortex"; type_ids = cortex_types, node_ids = cortex_node_ids,
                               group_columns = Dict("x" => collect(1.0:length(cortex_types))))
        write_node_population!(file, "input"; type_ids = fill(200, 3))
    end

    h5open(joinpath(dir, "network", "edges.h5"), "w") do file
        fixture_root_attributes!(file)
        for (name, source, edges, type_id) in (("cortex_to_cortex", "cortex", cortex_edges, 1),
                                               ("input_to_cortex", "input", input_edges, 2))
            c = edge_columns(edges)
            columns = Dict{String,Any}("syn_weight" => c.weights)
            with_delays && (columns["delay"] = c.delays)
            write_edge_population!(file, name; source, target = "cortex", sources = c.sources,
                                   targets = c.targets, type_ids = fill(type_id, length(edges)),
                                   columns)
        end
    end

    write_lines(joinpath(dir, "network", "node_types.csv"), node_types)
    write_lines(joinpath(dir, "network", "edge_types.csv"), edge_types)
    write_json(joinpath(dir, "components", "cell_models", "exc.json"), SMALL_EXC_PARAMS)
    write_json(joinpath(dir, "components", "cell_models", "inh.json"), SMALL_INH_PARAMS)
    mkpath(joinpath(dir, "components", "synaptic_models"))

    circuit = Dict{String,Any}(
        "manifest" => Dict("\$NETWORK_DIR" => "./network", "\$COMPONENT_DIR" => "./components"),
        "components" => Dict("point_neuron_models_dir" => "\$COMPONENT_DIR/cell_models",
                             "synaptic_models_dir" => "\$COMPONENT_DIR/synaptic_models"),
        "networks" => Dict(
            "nodes" => [Dict("nodes_file" => "\$NETWORK_DIR/nodes.h5",
                             "node_types_file" => "\$NETWORK_DIR/node_types.csv")],
            "edges" => [Dict("edges_file" => "\${NETWORK_DIR}/edges.h5",
                             "edge_types_file" => "\$NETWORK_DIR/edge_types.csv")]),
        "target_simulator" => "NEST")
    merge!(circuit, extra_circuit)
    write_json(joinpath(dir, "circuit_config.json"), circuit)

    # Input spikes in the current layout, population "input".
    ids, times = input_spikes
    mkpath(joinpath(dir, "inputs"))
    h5open(joinpath(dir, "inputs", "input_spikes.h5"), "w") do file
        fixture_root_attributes!(file)
        group = create_group(file, "spikes/input")
        group["node_ids"] = Vector{UInt64}(ids)
        group["timestamps"] = Vector{Float64}(times)
        attributes(group["timestamps"])["units"] = "ms"
    end

    write_json(joinpath(dir, "node_sets.json"), Dict(
        "input_nodes" => Dict("population" => "input"),
        "excitatory" => Dict("population" => "cortex", "ei" => "e"),
        "type101" => Dict("node_type_id" => 101),
        "some_ids" => Dict("population" => "cortex", "node_id" => [0, 4]),
        "all_e" => Dict("ei" => "e"),
        "union" => ["type101", "input_nodes"],
        "self_loop" => ["self_loop"],
        "bad_key" => Dict("layer" => 4)))

    simulation = Dict{String,Any}(
        "manifest" => Dict("\$BASE_DIR" => "."),
        "network" => "\$BASE_DIR/circuit_config.json",
        "run" => Dict("tstop" => 100.0, "dt" => 0.1),
        "node_sets_file" => "\$BASE_DIR/node_sets.json",
        "inputs" => something(inputs, Dict(
            "input_spikes" => Dict("input_type" => "spikes", "module" => "sonata",
                                   "input_file" => "\$BASE_DIR/inputs/input_spikes.h5",
                                   "node_set" => "input_nodes"))),
        "output" => Dict("output_dir" => "\$BASE_DIR/output", "spikes_file" => "spikes.h5"))
    merge!(simulation, extra_simulation)
    return write_json(joinpath(dir, "simulation_config.json"), simulation)
end
