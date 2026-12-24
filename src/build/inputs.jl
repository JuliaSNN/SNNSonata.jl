# Spike inputs of virtual populations -> SNNModels `SpikeTimeStimulusIdentity`.
#
# Inputs:  a `SonataCircuit` (simulation `inputs`, node sets), the built populations, and an
#          optional `Dict` of spikes that overrides the config inputs per population.
# Outputs: stimulus key => stimulus driving the `Identity` relay of each virtual population.
#
# Each virtual population gets at most one stimulus. Its spikes come from the `spikes`
# keyword, else from every simulation input whose node set selects nodes of the population: the spikes
# of the selected nodes, the other nodes of the file stay silent (several inputs are concatenated). Spikes are delivered at the first step whose end is >= t and
# relayed by the `Identity` one step later: this latency is not compensated.

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

# Spike-file modules accepted in `inputs.<name>.module` (SONATA, BMTK h5, hdf5).
const _SPIKE_INPUT_MODULES = ("sonata", "h5", "hdf5")

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _build_inputs(circuit, built, spikes) -> Dict{Symbol,Any}

Spike stimuli for the virtual populations (see the file header).
"""
function _build_inputs(circuit, built, spikes::Union{Nothing,AbstractDict}, descriptor = nothing)
    from_config = _config_spike_inputs(circuit, built, descriptor)
    stimuli = Dict{Symbol,Any}()
    for popname in sort!(collect(built.virtual))
        if spikes !== nothing && haskey(spikes, popname)
            key, data = Symbol(popname, "_input"), PopulationSpikes[spikes[popname]]
        elseif haskey(from_config, popname)
            names, data = from_config[popname]
            # One stimulus per population: several inputs share it, named after all of them.
            key = Symbol(join(names, "__"))
        else
            @info "virtual population $popname has no spike input"
            continue
        end
        stimuli[key] = _spike_stimulus(circuit, built, popname, data, key)
    end
    return stimuli
end

# ---------------------------------------------------------------------------------------
# Simulation config inputs
# ---------------------------------------------------------------------------------------

# Virtual population => (input names, spikes of each input), from `simulation.inputs`.
function _config_spike_inputs(circuit, built, descriptor = nothing)
    result = Dict{String,Tuple{Vector{String},Vector{PopulationSpikes}}}()
    circuit.simulation === nothing && return result
    inputs = get(circuit.simulation, "inputs", nothing)
    inputs isa AbstractDict || return result

    for name in sort!(collect(keys(inputs)))
        entry = inputs[name]
        _check_spike_input(entry, name)
        for (popname, selected) in sort!(collect(_resolve_node_set(circuit, entry["node_set"])); by = first)
            popname in built.virtual || throw(ArgumentError(
                "input $name targets population $popname: spike inputs must target virtual populations"))
            # Legacy files need the population name; current files are filtered by it.
            format = descriptor === nothing ? nothing : get(descriptor.inputs, popname, nothing)
            layout = format === nothing ? :auto : format == "sonata_spikes" ? :sonata : :bmtk_legacy
            data = read_spikes(entry["input_file"]; population = popname, layout)[popname]
            names, spikes = get!(() -> (String[], PopulationSpikes[]), result, popname)
            push!(names, name)
            push!(spikes, _spikes_of_nodes(data, selected, circuit.nodes[popname], name))
        end
    end
    return result
end

# The spikes of the `selected` node ids. A spike of a node that is not in the population is an error.
function _spikes_of_nodes(data::PopulationSpikes, selected::Vector{Int}, pop, input)
    unknown = setdiff(data.node_ids, pop.node_id)
    isempty(unknown) || throw(ArgumentError("spike input $input: node id $(first(unknown)) is not in population $(pop.name)"))
    length(selected) == length(pop.node_id) && return data
    keep = in(Set(selected)).(data.node_ids)
    return PopulationSpikes(data.node_ids[keep], data.timestamps[keep])
end

# Tier 1 knows spike inputs only; the input_type dispatch is where Tier 2 adds others.
function _check_spike_input(entry, name)
    entry isa AbstractDict || throw(ArgumentError("input $name must be an object"))
    input_type = get(entry, "input_type", nothing)
    input_type == "spikes" ||
        throw(ArgumentError("input $name has input_type $(repr(input_type)): Tier 1 supports spike inputs only"))
    module_name = get(entry, "module", nothing)
    module_name in _SPIKE_INPUT_MODULES ||
        throw(ArgumentError("input $name: spike module $(repr(module_name)) is not supported " *
                            "(expected one of $(join(_SPIKE_INPUT_MODULES, ", ")))"))
    for key in ("input_file", "node_set")
        get(entry, key, nothing) isa AbstractString ||
            throw(ArgumentError("input $name: \"$key\" must be a string"))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Stimulus
# ---------------------------------------------------------------------------------------

function _spike_stimulus(circuit, built, popname, data::Vector{PopulationSpikes}, key::Symbol)
    pop = circuit.nodes[popname]
    index = _row_of_node_id(pop)
    ids = reduce(vcat, [d.node_ids for d in data])
    times = reduce(vcat, [d.timestamps for d in data])

    # SONATA node id -> local neuron index of the Identity (row order).
    neurons = Vector{Int}(undef, length(ids))
    for (k, id) in enumerate(ids)
        row = _lookup_row(index, id, length(pop.node_id))
        row == 0 && throw(ArgumentError("spike input $key: node id $id is not in population $popname"))
        neurons[k] = built.row_local[popname][row]
    end

    # The keyword constructor does not sort: sort stably by time here. The times stay Float64, as in
    # the SONATA file: Float32 is coarser than 0.1 ms beyond 2^20 ms (17 min).
    order = sortperm(times; alg = Base.Sort.DEFAULT_STABLE)
    param = SpikeTimeParameter(; spiketimes = Vector{Float64}(times[order]), neurons = neurons[order])
    return SpikeTimeStimulusIdentity(built.populations[Symbol(popname)], :g; param, name = String(key))
end
