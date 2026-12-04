# Config and input files of an exported model: `circuit_config.json`,
# `simulation_config.json`, `node_sets.json` and `inputs/<pop>_spikes.h5`.
#
# Inputs:  the export plan of `_inspect_model`, the export directory and the run options
#          (`duration`, `dt` in ms, `target_simulator`, `overwrite`).
# Outputs: the files above; nothing is returned.
#
# All paths inside the configs are relative to the export directory, through the manifest
# variables `$BASE_DIR` (simulation), `$NETWORK_DIR` and `$COMPONENT_DIR` (circuit), so the
# directory can be moved or shared as a whole.

# ---------------------------------------------------------------------------------------
# Circuit config
# ---------------------------------------------------------------------------------------

function _circuit_config(plan, target_simulator::String)
    networks = Dict{String,Any}("nodes" => [Dict(
        "nodes_file" => "\$NETWORK_DIR/nodes.h5",
        "node_types_file" => "\$NETWORK_DIR/node_types.csv")])
    # A model without synapses has no edge files and no edges entry.
    if !isempty(plan.synapses)
        networks["edges"] = [Dict("edges_file" => "\$NETWORK_DIR/edges.h5",
                                  "edge_types_file" => "\$NETWORK_DIR/edge_types.csv")]
    end

    return Dict{String,Any}(
        "manifest" => Dict("\$NETWORK_DIR" => "./network", "\$COMPONENT_DIR" => "./components"),
        "components" => Dict(
            "point_neuron_models_dir" => "\$COMPONENT_DIR/point_neuron_models",
            "synaptic_models_dir" => "\$COMPONENT_DIR/synaptic_models"),
        "networks" => networks,
        "target_simulator" => target_simulator)
end

# ---------------------------------------------------------------------------------------
# Simulation config
# ---------------------------------------------------------------------------------------

# Spike-file name of the input of Identity population `key`.
_input_file_name(key::AbstractString) = "$(key)_spikes.h5"

function _simulation_config(plan, duration::Float64, dt::Float64, target_simulator::String)
    config = Dict{String,Any}(
        "manifest" => Dict("\$BASE_DIR" => "."),
        "network" => "\$BASE_DIR/circuit_config.json",
        "run" => Dict("tstart" => 0.0, "tstop" => duration, "dt" => dt),
        "target_simulator" => target_simulator,
        "node_sets_file" => "\$BASE_DIR/node_sets.json",
        "output" => Dict("output_dir" => "\$BASE_DIR/output", "spikes_file" => "spikes.h5"))

    # One spike input per driven Identity, selected by the node set named after it.
    if !isempty(plan.inputs)
        config["inputs"] = Dict(key => Dict(
            "input_type" => "spikes", "module" => "sonata",
            "input_file" => "\$BASE_DIR/inputs/$(_input_file_name(target))",
            "node_set" => target) for (key, (_, target)) in plan.inputs)
    end
    return config
end

# One node set per population, named after it.
_node_sets(plan) = Dict(key => Dict("population" => key) for (key, _) in plan.populations)

# ---------------------------------------------------------------------------------------
# Input spike files
# ---------------------------------------------------------------------------------------

# The stimulus parameter lists spikes in time order (SNNModels walks it in order): input
# neuron `j` is SONATA node `j - 1`, times are written as Float64 (exact for Float32).
function _input_spikes(stim)
    param = stim.param
    return PopulationSpikes(param.neurons .- 1, Float64.(param.spiketimes), :by_time)
end

function _write_inputs(plan, dir::AbstractString, overwrite::Bool)
    for (_, (stim, target)) in plan.inputs
        path = joinpath(dir, "inputs", _input_file_name(target))
        # by_time is a stable sort: spikes at equal times keep the stimulus order.
        write_spikes(path, Dict(target => _input_spikes(stim)); sorting = :by_time, overwrite)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _write_configs(plan, dir, duration, dt, target_simulator, overwrite)

Write the configs, node sets and input spike files of the export plan under `dir`.
"""
function _write_configs(plan, dir::AbstractString, duration::Float64, dt::Float64,
                        target_simulator::String, overwrite::Bool)
    _write_json(joinpath(dir, "circuit_config.json"), _circuit_config(plan, target_simulator))
    _write_json(joinpath(dir, "simulation_config.json"),
                _simulation_config(plan, duration, dt, target_simulator))
    _write_json(joinpath(dir, "node_sets.json"), _node_sets(plan))
    _write_inputs(plan, dir, overwrite)
    return nothing
end
