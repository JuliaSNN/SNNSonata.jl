# SONATA circuit -> SNNModels model: `SonataNetwork` and `build_network`.
#
# Inputs:  a `SonataCircuit` (or a config path) and build options.
# Outputs: a `SonataNetwork` holding the composed SNNModels model and the map from SNN
#          neurons back to SONATA node ids.
#
# The three steps live in build/populations.jl, build/synapses.jl and build/inputs.jl.

# ---------------------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------------------

"""
    SonataNetwork

Result of [`build_network`](@ref).

Fields: `model` (the SNNModels `compose` NamedTuple, run it with `sim!`); `node_map`
(SNN population key => (SONATA population, SONATA node id of each neuron 1..N)); `dt`
(ms, from the simulation config or 0.125); `tstop` (ms, from `run.tstop`, or `nothing`);
`report` (counts of the import: for every edge population built onto GLIF double-alpha
populations the number of edges, synapse objects, stored synapses, self-connections (kept),
edge-type groups and the delay histogram in steps; empty for other networks).

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
net = build_network(cfg)
net.node_map[:E]

# output

("E", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
```
"""
struct SonataNetwork{M<:NamedTuple}
    model::M
    node_map::Dict{Symbol,Tuple{String,Vector{Int}}}
    dt::Float64
    tstop::Union{Nothing,Float64}
    report::Dict{String,Any}
end

SonataNetwork(model, node_map, dt, tstop) = SonataNetwork(model, node_map, dt, tstop, Dict{String,Any}())

function Base.show(io::IO, net::SonataNetwork)
    print(io, "SonataNetwork($(length(net.model.pop)) populations, $(length(net.model.syn)) ",
          "synapses, $(length(net.model.stim)) stimuli, dt = $(net.dt) ms)")
end

# ---------------------------------------------------------------------------------------
# Options from the simulation config
# ---------------------------------------------------------------------------------------

# Number `<section>.<key>` of the simulation config as Float64, or `nothing` if it is not there.
function _config_number(circuit, section, key)
    circuit.simulation === nothing && return nothing
    entries = get(circuit.simulation, section, nothing)
    entries isa AbstractDict || return nothing
    value = get(entries, key, nothing)
    value === nothing && return nothing
    value isa Real && !(value isa Bool) ||
        throw(ArgumentError("simulation config: $section.$key must be a number, got $(repr(value))"))
    return Float64(value)
end

# Initial potential: the keyword, else `conditions.v_init`, else none (SNNModels default).
_initial_potential(circuit, v_init) =
    v_init === nothing ? _config_number(circuit, "conditions", "v_init") : v_init

# ---------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------

"""
    build_network(circuit::SonataCircuit; templates = default_templates(), dt = nothing,
                  default_delay = 1.0, v_init = nothing, spikes = nothing,
                  merge_classes = Dict(), class_column = nothing, weight_functions = Dict(),
                  descriptor = nothing, name = "sonata") -> SonataNetwork
    build_network(config_path; kwargs...)

Build an SNNModels model from a SONATA circuit: virtual populations become `Identity`
relays driven by their spike inputs, point-neuron populations become one `IF` population
per node type (through `templates`, or exactly for `snn:IF` node types), edges become
static `SpikingSynapse`s with per-synapse delays. Node types of model
`nest:glif_psc_double_alpha` become one `GLIF` population per class (the node-type column
`class_column`, relabelled by `merge_classes`) with heterogeneous parameters, and their edges
multi-receptor `SpikingSynapse`s onto a `DoubleAlphaCurrentSynapse` (see the documentation page
"GLIF import").

- `dt` (ms): defaults to `run.dt` of the simulation config, else 0.125; used by the weight
  scale of delta-synapse templates and stored in the result.
- `default_delay` (ms): delay of foreign edges that have none (with a warning).
- `v_init`: initial membrane potential of every simulated neuron; defaults to
  `conditions.v_init`, else the SNNModels initialisation.
- `spikes`: `Dict{String,PopulationSpikes}` replacing the inputs of virtual populations.
- `class_column`, `merge_classes`: GLIF node types are grouped into one population per value of
  the node-type column `class_column` (default: none, every node type is its own class); `merge_classes` maps labels to class names (for example
  `Dict("typeA1" => "A", "typeA2" => "A")`). Types of one class must share their port
  kinetics, model level flags and number of after-spike currents, else an `ArgumentError`.
- `descriptor`: an [`SnnDescriptor`](@ref) or the path of a `.snn.yaml` file (see "GLIF import"): it gives the class
  merge and column, the weight, delay and receptor rules, the edge-type columns that split synapse objects, the
  spike-file formats and `dt`. `build_network(config_path)` reads `<config>.snn.yaml` next to the config when it
  exists (`descriptor = nothing` to skip it). The keywords `merge_classes`, `class_column`, `weight_functions` and
  `dt` override the descriptor. Without a descriptor the GLIF path uses a conservative default, with a warning.

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
net = build_network(cfg)
sim!(net.model, net.tstop; dt = Float32(net.dt))
net

# output

SonataNetwork(1 populations, 1 synapses, 0 stimuli, dt = 0.125 ms)
```
"""
function build_network(circuit::SonataCircuit; templates::AbstractDict = default_templates(),
                       dt::Union{Nothing,Real} = nothing, default_delay::Real = 1.0,
                       v_init::Union{Nothing,Real} = nothing,
                       spikes::Union{Nothing,AbstractDict} = nothing, name::AbstractString = "sonata",
                       merge_classes::AbstractDict = Dict{String,String}(),
                       class_column::Union{Nothing,AbstractString} = nothing,
                       weight_functions::AbstractDict = Dict{String,Symbol}(),
                       descriptor::Union{Nothing,SnnDescriptor,AbstractString} = nothing)
    descriptor = descriptor isa AbstractString ? read_descriptor(descriptor) : descriptor
    descriptor === nothing || _check_descriptor(descriptor, circuit)
    desc_merge, desc_column = descriptor === nothing ? (Dict{String,String}(), nothing) :
                              _descriptor_node_options(descriptor)
    merge_classes = merge!(desc_merge, Dict{String,String}(string(k) => string(v) for (k, v) in merge_classes))
    class_column = class_column === nothing ? desc_column : class_column
    isempty(merge_classes) || class_column !== nothing || throw(ArgumentError(
        "merge_classes needs class_column (the node-type column whose values are merged), " *
        "or population_by in the descriptor"))
    rules = _GlifRules(descriptor, Dict{String,Symbol}(string(k) => Symbol(v) for (k, v) in weight_functions))
    # keyword, else descriptor, else simulation config, else 0.125 ms
    dt === nothing && descriptor !== nothing && (dt = descriptor.dt)
    dt === nothing && (dt = _config_number(circuit, "run", "dt"))
    step = Float64(something(dt, 0.125))
    (isfinite(step) && step > 0) ||
        throw(ArgumentError("dt must be a positive finite number of ms, got $step"))
    (isfinite(default_delay) && default_delay >= 0) ||
        throw(ArgumentError("default_delay must be a finite number of ms >= 0, got $default_delay"))

    built = _build_populations(circuit, templates, step, _initial_potential(circuit, v_init);
                               merge_classes, class_column, rules)
    synapses = _build_synapses(circuit, built, step, Float64(default_delay), rules)
    stimuli = _build_inputs(circuit, built, spikes, descriptor)

    # compose stores everything in one keyword namespace: a shared key would be lost.
    names = [collect(keys(built.populations)); collect(keys(synapses)); collect(keys(stimuli))]
    clashes = unique(filter(k -> count(==(k), names) > 1, names))
    isempty(clashes) || throw(ArgumentError("component names used twice: $(join(sort!(clashes), ", "))"))
    reserved = intersect(names, _COMPOSE_KEYWORDS)
    isempty(reserved) ||
        throw(ArgumentError("component names reserved by SNNModels compose: $(join(reserved, ", "))"))

    # Containers are passed as positional arguments: splatting thousands of components as
    # keywords would make Julia compile a method for a NamedTuple of that many fields.
    model = compose(built.populations, synapses, stimuli; name = String(name), silent = true)
    return SonataNetwork(model, built.node_map, step, _config_number(circuit, "run", "tstop"), built.stats)
end

function build_network(config_path::AbstractString; descriptor = :auto, kwargs...)
    descriptor === :auto && (descriptor = find_descriptor(config_path))
    return build_network(read_circuit(config_path); descriptor, kwargs...)
end

# ---------------------------------------------------------------------------------------
# Spikes of a built network
# ---------------------------------------------------------------------------------------

"""
    write_spikes(path, net::SonataNetwork; kwargs...) -> path

Write the spikes recorded in `net.model` (populations with a `:fire` record) under their
SONATA population names and node ids (`net.node_map`): the SNN populations a SONATA
population was split into (one per node type or class) are written together. Keywords as for the
`Dict` method.
"""
function write_spikes(path::AbstractString, net::SonataNetwork; kwargs...)
    ids = Dict{String,Vector{Int}}()
    times = Dict{String,Vector{Float64}}()
    # Sorted keys: the merged data, hence a :none-sorted file, do not depend on Dict order.
    for key in sort!(collect(keys(net.node_map)))
        pop = net.model.pop[key]
        _has_fire_record(pop) || continue
        sonata_name, node_ids = net.node_map[key]
        s = _recorded_spikes(pop, node_ids)
        append!(get!(Vector{Int}, ids, sonata_name), s.node_ids)
        append!(get!(Vector{Float64}, times, sonata_name), s.timestamps)
    end
    spikes = Dict(name => PopulationSpikes(ids[name], times[name]) for name in keys(ids))
    return write_spikes(path, spikes; kwargs...)
end
