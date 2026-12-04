# Structural validator of SONATA circuits, simulation configs and spike files.
#
# Inputs:  the path of a circuit config, a simulation config (or BMTK top-level config) or
#          a spike `.h5` file.
# Outputs: human-readable messages "<file>: <object>: <problem>"; an empty vector means the
#          files are structurally valid.
#
# The checks are independent so that one failure does not hide the others. A malformed file
# never makes `validate_sonata` throw: every exception raised while checking becomes a
# message (see `_guard!`). Only a non-existent `path` throws.

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    validate_sonata(path) -> Vector{String}

Check the structure of a SONATA circuit config, simulation config or spike file (and every
file they reference). Returns one message per problem; empty means valid. Throws only if
`path` does not exist.

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
validate_sonata(cfg)

# output

String[]
```
"""
function validate_sonata(path::AbstractString)
    ispath(path) || throw(ArgumentError("path not found: $path"))
    messages = String[]
    _guard!(messages, path) do
        if HDF5.ishdf5(path)
            _validate_spike_file!(messages, path; allow_legacy = false)
        else
            _validate_config!(messages, abspath(path))
        end
    end
    return messages
end

# ---------------------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------------------

_problem!(messages, file, object, problem) = (push!(messages, "$file: $object: $problem"); nothing)

# Run `check()`; any exception becomes one message (the validator must never throw).
function _guard!(check, messages, file)
    try
        check()
    catch err
        # A user interrupt (Ctrl-C) must stop the validation, not become a message.
        err isa InterruptException && rethrow()
        text = err isa ArgumentError ? err.msg : sprint(showerror, err)
        push!(messages, "$file: $text")
    end
    return nothing
end

# A file referenced by a config must exist.
function _check_file_exists!(messages, file, object, path)
    isfile(path) && return true
    _problem!(messages, file, object, "referenced file not found: $path")
    return false
end

# ---------------------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------------------

function _validate_config!(messages, path)
    config = _read_json(path)
    isa_string(key) = get(config, key, nothing) isa AbstractString

    if haskey(config, "networks")
        _validate_circuit_config!(messages, config, path)
    elseif isa_string("network") && isa_string("simulation")
        # BMTK top-level config: validate the two files it points to.
        vars = _manifest_of(config, path)
        circuit = _resolve_path(config["network"], vars, dirname(path))
        simulation = _resolve_path(config["simulation"], vars, dirname(path))
        _check_file_exists!(messages, path, "network", circuit) &&
            _guard!(() -> _validate_circuit_config!(messages, _read_json(circuit), circuit), messages, circuit)
        _check_file_exists!(messages, path, "simulation", simulation) &&
            _guard!(() -> _validate_simulation_config!(messages, _read_json(simulation), simulation;
                                                       has_network = true), messages, simulation)
    elseif isa_string("network") && haskey(config, "run")
        _validate_simulation_config!(messages, config, path; has_network = false)
    else
        _problem!(messages, path, "config", "not a SONATA circuit or simulation config")
    end
    return nothing
end

# Simulation config: network, run, node sets file, inputs.
# `has_network`: the circuit was already validated through a top-level config.
function _validate_simulation_config!(messages, config, path; has_network::Bool)
    vars = _manifest_of(config, path)
    dir = dirname(path)

    if !has_network
        circuit = _resolve_path(_string_entry(config, "network", path), vars, dir)
        _check_file_exists!(messages, path, "network", circuit) &&
            _guard!(() -> _validate_circuit_config!(messages, _read_json(circuit), circuit), messages, circuit)
    end

    _validate_run!(messages, get(config, "run", nothing), path)

    if haskey(config, "node_sets_file")
        node_sets = _resolve_path(_string_entry(config, "node_sets_file", path), vars, dir)
        _check_file_exists!(messages, path, "node_sets_file", node_sets) &&
            _guard!(() -> _read_json(node_sets), messages, node_sets)
    end

    inputs = get(config, "inputs", Dict{String,Any}())
    inputs isa AbstractDict || return _problem!(messages, path, "inputs", "must be an object")
    for (name, entry) in inputs
        _guard!(() -> _validate_input!(messages, name, entry, vars, dir, path), messages, path)
    end
    return nothing
end

function _validate_run!(messages, run, path)
    run isa AbstractDict || return _problem!(messages, path, "run", "missing or not an object")
    for key in ("tstop", "dt")
        value = get(run, key, nothing)
        (value isa Real && isfinite(value) && value > 0) ||
            _problem!(messages, path, "run.$key", "must be a positive number, got $(repr(value))")
    end
    return nothing
end

function _validate_input!(messages, name, entry, vars, dir, path)
    object = "inputs.$name"
    entry isa AbstractDict || return _problem!(messages, path, object, "must be an object")
    for key in ("input_type", "node_set")
        haskey(entry, key) || _problem!(messages, path, object, "missing \"$key\"")
    end
    haskey(entry, "input_file") || return nothing

    # Input spike files are validated as spike files; the legacy BMTK layout is accepted.
    file = _resolve_path(_string_entry(entry, "input_file", path), vars, dir)
    _check_file_exists!(messages, path, object, file) &&
        _guard!(() -> _validate_spike_file!(messages, file; allow_legacy = true), messages, file)
    return nothing
end

# Circuit config: manifest, node and edge entries, and every file they reference.
function _validate_circuit_config!(messages, config, path)
    vars = _manifest_of(config, path)
    dir = dirname(path)
    networks = get(config, "networks", nothing)
    networks isa AbstractDict || return _problem!(messages, path, "networks", "must be an object")

    node_entries = get(networks, "nodes", nothing)
    (node_entries isa AbstractVector && !isempty(node_entries)) ||
        return _problem!(messages, path, "networks.nodes", "must be a non-empty array")

    # Node populations first: the edge checks need their names and ids.
    node_ids = Dict{String,Vector{Int}}()
    for (k, entry) in enumerate(node_entries)
        _guard!(messages, path) do
            files = _entry_files!(messages, entry, ("nodes_file", "node_types_file"), vars, dir,
                                  path, "networks.nodes[$k]")
            files === nothing || _validate_nodes_file!(messages, files..., node_ids)
        end
    end

    edge_entries = get(networks, "edges", Any[])
    edge_entries isa AbstractVector || return _problem!(messages, path, "networks.edges", "must be an array")
    for (k, entry) in enumerate(edge_entries)
        _guard!(messages, path) do
            files = _entry_files!(messages, entry, ("edges_file", "edge_types_file"), vars, dir,
                                  path, "networks.edges[$k]")
            files === nothing || _validate_edges_file!(messages, files..., node_ids)
        end
    end
    return nothing
end

# Resolve the two file entries of a nodes/edges entry; `nothing` (with messages) if one is
# missing or does not exist.
function _entry_files!(messages, entry, keys, vars, dir, path, object)
    entry isa AbstractDict || return _problem!(messages, path, object, "must be an object")
    files = String[]
    for key in keys
        haskey(entry, key) || (_problem!(messages, path, object, "missing \"$key\""); continue)
        file = _resolve_path(_string_entry(entry, key, path), vars, dir)
        _check_file_exists!(messages, path, "$object.$key", file) && push!(files, file)
    end
    return length(files) == length(keys) ? files : nothing
end

# ---------------------------------------------------------------------------------------
# HDF5 helpers
# ---------------------------------------------------------------------------------------

function _validate_root_attributes!(messages, file::HDF5.File, path)
    attrs = attributes(file)
    magic = haskey(attrs, "magic") ? read(attrs["magic"]) : nothing
    magic isa Integer && magic == _SONATA_MAGIC ||
        _problem!(messages, path, "/", "root attribute magic must be 0x0A7A, got $(repr(magic))")
    version = haskey(attrs, "version") ? read(attrs["version"]) : nothing
    (version isa AbstractVector{<:Integer} && length(version) == 2) ||
        _problem!(messages, path, "/", "root attribute version must be 2 integers, got $(repr(version))")
    return nothing
end

# A required 1-D integer dataset, or `nothing` with a message.
function _checked_ints!(messages, group::HDF5.Group, name, path, object; required = true)
    if !_has_dataset(group, name)
        required && _problem!(messages, path, object, "missing dataset $name")
        return nothing
    end
    try
        return _read_ints(_dataset(group, name, object))
    catch err
        _problem!(messages, path, object, "$name: $(err isa ArgumentError ? err.msg : sprint(showerror, err))")
        return nothing
    end
end

# Equal lengths of named vectors (entries that are `nothing` were already reported).
function _same_length!(messages, datasets, path, object)
    present = [(name, v) for (name, v) in datasets if v !== nothing]
    lengths = [length(v) for (_, v) in present]
    allequal(lengths) && return true
    _problem!(messages, path, object, "datasets differ in length: " *
              join(("$name = $(length(v))" for (name, v) in present), ", "))
    return false
end

# Groups used by the group ids: exist, equal dataset lengths, indices in range.
function _validate_groups!(messages, pop_group, group_ids, group_index, path, object)
    for gid in sort!(unique(group_ids))
        name = string(gid)
        if !_has_group(pop_group, name)
            _problem!(messages, path, object, "missing group $name used by the group ids")
            continue
        end
        _guard!(messages, path) do
            columns, _ = _read_group_datasets(_group(pop_group, name, object), "$object/$name")
            _same_length!(messages, collect(columns), path, "$object/$name") || return
            isempty(columns) && return
            len = length(first(values(columns)))
            bad = count(i -> group_ids[i] == gid && group_index[i] >= len, eachindex(group_ids))
            bad > 0 && _problem!(messages, path, "$object/$name",
                                 "$bad group indices out of range (group has $len rows)")
        end
    end
    return nothing
end

# Types table rows for a population, or `nothing` with a message.
function _checked_types!(messages, types_path, id_column, population)
    try
        return _types_by_id(types_path, id_column, population)
    catch err
        push!(messages, err isa ArgumentError ? err.msg : "$types_path: $(sprint(showerror, err))")
        return nothing
    end
end

function _check_type_ids!(messages, type_ids, types, column, path, object)
    (type_ids === nothing || types === nothing) && return nothing
    for id in unique(type_ids)
        haskey(types, id) || _problem!(messages, path, object, "$column $id is not in the types table")
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------------------

function _validate_nodes_file!(messages, h5path, types_path, node_ids)
    h5open(h5path, "r") do file
        _validate_root_attributes!(messages, file, h5path)
        _has_group(file, "nodes") || return _problem!(messages, h5path, "/nodes", "missing group")
        root = _group(file, "nodes", h5path)
        for name in keys(root)
            _guard!(messages, h5path) do
                population = _group(root, name, "$h5path: /nodes")
                ids = _validate_node_population!(messages, population, name, h5path, types_path)
                node_ids[name] = something(ids, Int[])
            end
        end
    end
    return nothing
end

# Returns the node ids of the population (or `nothing` if they could not be read).
function _validate_node_population!(messages, group, name, path, types_path)
    object = "/nodes/$name"
    type_ids = _checked_ints!(messages, group, "node_type_id", path, object)
    group_ids = _checked_ints!(messages, group, "node_group_id", path, object)
    group_index = _checked_ints!(messages, group, "node_group_index", path, object)
    ids = _checked_ints!(messages, group, "node_id", path, object; required = false)
    ids === nothing && type_ids !== nothing && (ids = collect(0:length(type_ids)-1))

    lengths_ok = _same_length!(messages, ("node_type_id" => type_ids, "node_id" => ids,
                                          "node_group_id" => group_ids,
                                          "node_group_index" => group_index), path, object)
    ids !== nothing && !allunique(ids) && _problem!(messages, path, object, "node_id values are not unique")
    lengths_ok && group_ids !== nothing && group_index !== nothing &&
        _validate_groups!(messages, group, group_ids, group_index, path, object)

    types = _checked_types!(messages, types_path, "node_type_id", name)
    _check_type_ids!(messages, type_ids, types, "node_type_id", path, object)
    lengths_ok && types !== nothing && type_ids !== nothing && group_ids !== nothing &&
        _check_model_type!(messages, group, type_ids, group_ids, types, path, object)
    return ids
end

# Every node needs a model_type, from its group or from the node types table.
function _check_model_type!(messages, group, type_ids, group_ids, types, path, object)
    in_group(gid) = haskey(group, string(gid)) && haskey(group[string(gid)], "model_type")
    in_table(tid) = haskey(types, tid) && !_is_missing_value(get(types[tid], "model_type", ""))
    missing_count = count(i -> !in_group(group_ids[i]) && !in_table(type_ids[i]), eachindex(type_ids))
    missing_count > 0 &&
        _problem!(messages, path, object, "$missing_count nodes have no model_type")
    return nothing
end

# ---------------------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------------------

function _validate_edges_file!(messages, h5path, types_path, node_ids)
    h5open(h5path, "r") do file
        _validate_root_attributes!(messages, file, h5path)
        _has_group(file, "edges") || return _problem!(messages, h5path, "/edges", "missing group")
        root = _group(file, "edges", h5path)
        for name in keys(root)
            _guard!(() -> _validate_edge_population!(messages, _group(root, name, h5path), name, h5path,
                                                     types_path, node_ids), messages, h5path)
        end
    end
    return nothing
end

function _validate_edge_population!(messages, group, name, path, types_path, node_ids)
    object = "/edges/$name"
    names = ("source_node_id", "target_node_id", "edge_type_id", "edge_group_id", "edge_group_index")
    data = Dict(n => _checked_ints!(messages, group, n, path, object) for n in names)
    lengths_ok = _same_length!(messages, [n => data[n] for n in names], path, object)

    for side in ("source_node_id", "target_node_id")
        _validate_edge_endpoint!(messages, group, side, data[side], node_ids, path, object)
    end
    lengths_ok && data["edge_group_id"] !== nothing && data["edge_group_index"] !== nothing &&
        _validate_groups!(messages, group, data["edge_group_id"], data["edge_group_index"], path, object)

    types = _checked_types!(messages, types_path, "edge_type_id", name)
    _check_type_ids!(messages, data["edge_type_id"], types, "edge_type_id", path, object)
    return nothing
end

# The node_population attribute names a known population and the ids exist in it.
function _validate_edge_endpoint!(messages, group, side, ids, node_ids, path, object)
    _has_dataset(group, side) || return nothing
    population = _string_attribute(_dataset(group, side, object), "node_population")
    population === nothing &&
        return _problem!(messages, path, "$object/$side", "missing node_population attribute")
    haskey(node_ids, population) ||
        return _problem!(messages, path, "$object/$side", "node_population \"$population\" is not a node population of the circuit")
    ids === nothing && return nothing

    known = Set(node_ids[population])
    unknown = unique(filter(!in(known), ids))
    isempty(unknown) ||
        _problem!(messages, path, "$object/$side",
                  "ids not in node population $population: $(join(first(unknown, 5), ", "))")
    return nothing
end

# ---------------------------------------------------------------------------------------
# Spike files
# ---------------------------------------------------------------------------------------

function _validate_spike_file!(messages, path; allow_legacy::Bool)
    h5open(path, "r") do file
        _has_group(file, "spikes") || return _problem!(messages, path, "/spikes", "missing group")
        spikes = _group(file, "spikes", path)
        if haskey(spikes, "gids")
            allow_legacy ||
                return _problem!(messages, path, "/spikes", "legacy BMTK layout (/spikes/gids), not SONATA")
            ids = _checked_ints!(messages, spikes, "gids", path, "/spikes")
            times = _checked_floats!(messages, spikes, "timestamps", path, "/spikes")
            return _same_length!(messages, ("gids" => ids, "timestamps" => times), path, "/spikes")
        end
        _validate_root_attributes!(messages, file, path)
        for name in keys(spikes)
            _has_group(spikes, name) || continue
            _guard!(() -> _validate_spike_population!(messages, _group(spikes, name, path), path,
                                                      "/spikes/$name"),
                    messages, path)
        end
    end
    return nothing
end

function _checked_floats!(messages, group, name, path, object)
    _has_dataset(group, name) || return _problem!(messages, path, object, "missing dataset $name")
    try
        return _read_floats(_dataset(group, name, object))
    catch err
        return _problem!(messages, path, object, "$name: $(err isa ArgumentError ? err.msg : sprint(showerror, err))")
    end
end

function _validate_spike_population!(messages, group, path, object)
    ids = _checked_ints!(messages, group, "node_ids", path, object)
    times = _checked_floats!(messages, group, "timestamps", path, object)
    _same_length!(messages, ("node_ids" => ids, "timestamps" => times), path, object) || return nothing
    _has_dataset(group, "timestamps") &&
        _string_attribute(_dataset(group, "timestamps", object), "units") === nothing &&
        _problem!(messages, path, "$object/timestamps", "missing units attribute")

    sorting = try
        _read_sorting(group)
    catch err
        return _problem!(messages, path, object, "invalid sorting attribute ($(err.msg))")
    end
    (ids === nothing || times === nothing) && return nothing
    sorting == :by_time && !issorted(times) &&
        _problem!(messages, path, object, "sorting is by_time but timestamps are not sorted")
    sorting == :by_id && !issorted(ids) &&
        _problem!(messages, path, object, "sorting is by_id but node_ids are not sorted")
    return nothing
end
