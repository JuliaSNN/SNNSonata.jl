# Circuit and simulation configs: `SonataCircuit` and `read_circuit`.
#
# Inputs:  a circuit config (`networks`), a simulation config (`network` + `run`) or a
#          BMTK top-level config (`network` + `simulation`, both paths).
# Outputs: a `SonataCircuit` with every node and edge population, the node sets and the
#          simulation config (paths resolved).
#
# Each config's own manifest is expanded and its relative paths are resolved against the
# directory of that config file. Dynamics parameter files and spike files are not read here
# (`build_network` reads them when it needs them).

# ---------------------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------------------

"""
    SonataCircuit

A SONATA circuit read by [`read_circuit`](@ref).

Fields: `config_path` (absolute path of the config given to `read_circuit`); `components`
(component directories, absolute); `nodes` and `edges` (population name =>
[`NodePopulation`](@ref) / [`EdgePopulation`](@ref)); `node_sets` (raw JSON, empty if
none); `simulation` (raw simulation config with paths resolved, or `nothing`);
`target_simulator` (`""` if absent).

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
circuit = read_circuit(cfg)
sort!(collect(keys(circuit.nodes)))

# output

1-element Vector{String}:
 "E"
```
"""
struct SonataCircuit
    config_path::String
    components::Dict{String,String}
    nodes::Dict{String,NodePopulation}
    edges::Dict{String,EdgePopulation}
    node_sets::Dict{String,Any}
    simulation::Union{Nothing,Dict{String,Any}}
    target_simulator::String
end

function Base.show(io::IO, c::SonataCircuit)
    nnodes = sum((length(p.node_id) for p in values(c.nodes)); init = 0)
    nedges = sum((length(p.source_node_id) for p in values(c.edges)); init = 0)
    print(io, "SonataCircuit($(length(c.nodes)) node populations ($nnodes nodes), ",
          "$(length(c.edges)) edge populations ($nedges edges), ",
          "simulation config: $(c.simulation === nothing ? "no" : "yes"))")
end

# ---------------------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------------------

"""
    _read_json(path) -> Dict{String,Any}

Parse a JSON file that must contain an object.
"""
function _read_json(path::AbstractString)
    isfile(path) || throw(ArgumentError("file not found: $path"))
    value = try
        JSON.parsefile(path)
    catch err
        throw(ArgumentError("$path: invalid JSON ($(sprint(showerror, err)))"))
    end
    value isa AbstractDict || throw(ArgumentError("$path: expected a JSON object"))
    return Dict{String,Any}(value)
end

# A string value of a config, with a clear error otherwise.
function _string_entry(dict::AbstractDict, key::AbstractString, where)
    value = get(dict, key, nothing)
    value isa AbstractString ||
        throw(ArgumentError("$where: \"$key\" must be a string, got $(repr(value))"))
    return String(value)
end

"""
    _manifest_of(config, config_path) -> Dict{String,String}

Expanded manifest of `config`, read from `config_path`. As in BMTK, the built-in variable
`\${configdir}` (or `\$configdir`) is the directory of the config file, unless the manifest
defines `configdir` itself. Variables given to `read_circuit(...; variables)` are added to
every manifest and win over a manifest entry of the same name.
"""
function _manifest_of(config::AbstractDict, config_path::AbstractString)
    builtins = Dict("configdir" => dirname(abspath(config_path)))
    manifest = Dict{String,Any}(String(lstrip(String(k), '\$')) => v
                                for (k, v) in get(config, "manifest", Dict{String,Any}()))
    merge!(manifest, _EXTRA_VARIABLES[])
    return _expand_manifest(manifest; builtins)
end

# Variables supplied by the caller of `read_circuit`, visible to every `_manifest_of` call
# made while it runs (a scoped value: no argument is threaded through the readers).
const _EXTRA_VARIABLES = ScopedValue(Dict{String,Any}())

# ---------------------------------------------------------------------------------------
# Which config was given
# ---------------------------------------------------------------------------------------

"""
    _load_configs(path) -> (circuit, circuit_path, simulation, simulation_path)

Find the circuit config (and simulation config, if any) from any of the four config
forms (circuit config; simulation config; BMTK top-level config; BMTK run config with
`networks` and `run` or `inputs` in one file). `simulation` is `nothing` for a bare circuit config.
"""
function _load_configs(path::AbstractString)
    path = abspath(path)
    config = _read_json(path)
    isa_string(key) = get(config, key, nothing) isa AbstractString

    if haskey(config, "networks") && (haskey(config, "run") || haskey(config, "inputs"))
        # BMTK run config: circuit and simulation in one file (no circuit_config.json).
        return config, path, config, path
    elseif haskey(config, "networks")
        return config, path, nothing, ""
    elseif isa_string("network") && isa_string("simulation")
        # BMTK top-level config: both entries are paths relative to this file.
        vars = _manifest_of(config, path)
        circuit_path = _resolve_path(config["network"], vars, dirname(path))
        simulation_path = _resolve_path(config["simulation"], vars, dirname(path))
        return _read_circuit_config(circuit_path), circuit_path,
               _read_json(simulation_path), simulation_path
    elseif isa_string("network") && haskey(config, "run")
        circuit_path = _resolve_path(config["network"], _manifest_of(config, path), dirname(path))
        return _read_circuit_config(circuit_path), circuit_path, config, path
    end
    throw(ArgumentError("$path is not a SONATA circuit or simulation config " *
                        "(expected \"networks\", or \"network\" with \"run\" or \"simulation\")"))
end

function _read_circuit_config(path::AbstractString)
    config = _read_json(path)
    haskey(config, "networks") ||
        throw(ArgumentError("$path is not a SONATA circuit config (no \"networks\")"))
    return config
end

# ---------------------------------------------------------------------------------------
# Simulation config: resolve the path entries
# ---------------------------------------------------------------------------------------

# Copy of the simulation config with its path entries made absolute. Only entries known to
# be paths are touched, so unrelated strings containing `$` are left alone.
function _resolve_simulation(simulation::AbstractDict, simulation_path, circuit_path)
    vars = _manifest_of(simulation, simulation_path)
    dir = dirname(simulation_path)
    where = simulation_path
    resolved = Dict{String,Any}(simulation)
    resolved["network"] = circuit_path

    haskey(resolved, "node_sets_file") &&
        (resolved["node_sets_file"] = _resolve_path(_string_entry(resolved, "node_sets_file", where), vars, dir))

    output = get(resolved, "output", nothing)
    if output isa AbstractDict && haskey(output, "output_dir")
        output = resolved["output"] = Dict{String,Any}(output)
        output["output_dir"] = _resolve_path(_string_entry(output, "output_dir", where), vars, dir)
    end

    inputs = get(resolved, "inputs", nothing)
    if inputs isa AbstractDict
        resolved["inputs"] = Dict{String,Any}(name => _resolve_input(entry, vars, dir, "$where: inputs.$name")
                                              for (name, entry) in inputs)
    end
    return resolved
end

function _resolve_input(entry, vars, dir, where)
    entry isa AbstractDict || throw(ArgumentError("$where must be an object"))
    entry = Dict{String,Any}(entry)
    haskey(entry, "input_file") &&
        (entry["input_file"] = _resolve_path(_string_entry(entry, "input_file", where), vars, dir))
    return entry
end

# ---------------------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------------------

# Entries of `networks.nodes` / `networks.edges` (an array of objects; may be absent).
function _network_entries(networks::AbstractDict, key, where)
    entries = get(networks, key, Any[])
    entries isa AbstractVector || throw(ArgumentError("$where: networks.$key must be an array"))
    for entry in entries
        entry isa AbstractDict || throw(ArgumentError("$where: networks.$key entries must be objects"))
    end
    return entries
end

function _read_all_nodes(networks, vars, dir, where)
    nodes = Dict{String,NodePopulation}()
    for entry in _network_entries(networks, "nodes", where)
        h5path = _resolve_path(_string_entry(entry, "nodes_file", where), vars, dir)
        types_path = _resolve_path(_string_entry(entry, "node_types_file", where), vars, dir)
        for pop in _read_node_populations(h5path, types_path)
            haskey(nodes, pop.name) &&
                throw(ArgumentError("$where: duplicate node population \"$(pop.name)\""))
            nodes[pop.name] = pop
        end
    end
    return nodes
end

function _read_all_edges(networks, vars, dir, nodes, where)
    edges = Dict{String,EdgePopulation}()
    for entry in _network_entries(networks, "edges", where)
        h5path = _resolve_path(_string_entry(entry, "edges_file", where), vars, dir)
        # An entry may be switched off without being removed from the config.
        if get(entry, "enabled", true) === false
            @info "$where: edges file $h5path is disabled (\"enabled\": false), skipped"
            continue
        end
        types_path = _resolve_path(_string_entry(entry, "edge_types_file", where), vars, dir)
        for pop in _read_edge_populations(h5path, types_path)
            haskey(edges, pop.name) &&
                throw(ArgumentError("$where: duplicate edge population \"$(pop.name)\""))
            _check_edge_endpoints(pop, nodes, h5path)
            edges[pop.name] = pop
        end
    end
    return edges
end

# The node populations named by an edge population must have been read.
function _check_edge_endpoints(pop::EdgePopulation, nodes, h5path)
    for side in (pop.source, pop.target)
        haskey(nodes, side) ||
            throw(ArgumentError("$h5path: edge population \"$(pop.name)\" refers to unknown " *
                                "node population \"$side\" (node_population attribute)"))
    end
    return nothing
end

# Node sets file: from the simulation config, else from the circuit config, else none; sets
# written inline as `node_sets` objects of the configs are added (the file wins on a clash).
function _read_node_sets(simulation, circuit, circuit_vars, circuit_dir)
    path = if simulation !== nothing && haskey(simulation, "node_sets_file")
        simulation["node_sets_file"]
    elseif haskey(circuit, "node_sets_file")
        _resolve_path(_string_entry(circuit, "node_sets_file", "circuit config"), circuit_vars, circuit_dir)
    else
        nothing
    end
    sets = Dict{String,Any}()
    for config in (circuit, simulation)
        inline = config === nothing ? nothing : get(config, "node_sets", nothing)
        inline isa AbstractDict && merge!(sets, Dict{String,Any}(inline))
    end
    path === nothing || merge!(sets, _read_json(path))
    return sets
end

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    read_circuit(config_path; variables = Dict()) -> SonataCircuit

Read a SONATA circuit from a circuit config, a simulation config (the circuit it points to
is read), a BMTK top-level `config.json` or a BMTK run config that holds `networks` and
`run` or `inputs` in one file. Reads every node and edge population, the type
tables, the node sets and the simulation config; dynamics parameter files and spike files
are read later by [`build_network`](@ref).

Paths in the configs may use `manifest` variables (`\$NAME` or `\${NAME}`) and the BMTK
built-in `\${configdir}`, the directory of the config file that contains the path.
`variables` (name => value, with or without a leading `\$`) defines further variables, for
example the input directories that BMTK run scripts substitute before running; they win
over manifest entries of the same name. Node sets given inline (`node_sets` object of a
config) are read; a node set name that is not defined but is the name of a node population
selects that whole population.

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
read_circuit(cfg)

# output

SonataCircuit(1 node populations (10 nodes), 1 edge populations (90 edges), simulation config: yes)
```
"""
function read_circuit(config_path::AbstractString; variables::AbstractDict = Dict{String,String}())
    extra = Dict{String,Any}(String(lstrip(String(k), '\$')) => String(v) for (k, v) in variables)
    return @with _EXTRA_VARIABLES => extra _read_circuit(config_path)
end

function _read_circuit(config_path::AbstractString)
    isfile(config_path) || throw(ArgumentError("config file not found: $config_path"))
    circuit, circuit_path, simulation, simulation_path = _load_configs(config_path)

    vars = _manifest_of(circuit, circuit_path)
    dir = dirname(circuit_path)
    networks = get(circuit, "networks", nothing)
    networks isa AbstractDict ||
        throw(ArgumentError("$circuit_path: \"networks\" must be an object"))

    components = _resolve_components(get(circuit, "components", Dict{String,Any}()), vars, dir)
    nodes = _read_all_nodes(networks, vars, dir, circuit_path)
    edges = _read_all_edges(networks, vars, dir, nodes, circuit_path)

    resolved_simulation = simulation === nothing ? nothing :
                          _resolve_simulation(simulation, simulation_path, circuit_path)
    node_sets = _read_node_sets(resolved_simulation, circuit, vars, dir)

    return SonataCircuit(abspath(config_path), components, nodes, edges, node_sets,
                         resolved_simulation, _target_simulator(circuit, simulation))
end

# Component directories (only string entries are paths).
function _resolve_components(components, vars, dir)
    components isa AbstractDict || throw(ArgumentError("\"components\" must be an object"))
    return Dict{String,String}(String(k) => _resolve_path(v, vars, dir)
                               for (k, v) in components if v isa AbstractString)
end

# `target_simulator` of the circuit config, else of the simulation config, else "".
function _target_simulator(circuit, simulation)
    for config in (circuit, simulation)
        config === nothing && continue
        value = get(config, "target_simulator", nothing)
        value isa AbstractString && return String(value)
    end
    return ""
end
