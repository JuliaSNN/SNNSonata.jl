# SONATA edge populations onto GLIF double-alpha classes -> multi-receptor SNNModels `SpikingSynapse`s.
#
# Inputs:  a `SonataCircuit`, the populations built by `build/populations.jl` (one GLIF
#          population per class, with one port per NEST `receptor_type`), the run `dt` and the
#          delay used for edges without one.
# Outputs: synapse key => `SpikingSynapse`, one per (presynaptic population, postsynaptic
#          population, edge-type group), and counts for the build report (`built.stats`).
#
# BMTK PointNet conventions reproduced here (see `docs/src/glif_import.md`):
#   weight   = nsyns * syn_weight  (`nsyns` is the dataset or edge-type column named exactly
#                                   `nsyns`, else 1; `n_syns_` is ignored, as in BMTK); signed
#   receptor = `receptor_type` of the edge type's dynamics_params file (1-based, NEST port)
#   delay    = per-edge `delay` dataset, else the edge-type column, rounded to the NEAREST
#              multiple of `dt` (midpoints up), at least one step (NEST `ld_round`)
#
# One object holds every synapse of a (pre, post, group) triple with its own receptor index,
# weight and delay. Edges are never merged or deduplicated: LGN pairs with several separate
# edges keep each of them (NEST creates separate connections), and a repeated pair stays two
# synapses. The group of an edge is its edge type's signature (synapse model and every
# edge-type property that could change the dynamics, see `_SYNAPSE_FILE_PER_SYNAPSE_KEYS`): edge
# types with different signatures between the same two populations go to different objects
# (suffix `__g<k>`). Names of synaptic-model files and per-edge values (weight, delay, nsyns,
# receptor) do not split groups.

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

# `weight_function` names of BMTK PointNet that compute `syn_weight * nsyns`.
const _BMTK_WEIGHT_FUNCTIONS = ("default_weight_fnc", "set_syn_weight", "wmax")

# What enters the grouping signature of an edge type (what could change the dynamics of a static
# synapse) and what does not.
#   - always: `model_template`;
#   - entries of the synaptic dynamics_params file: all except the per-synapse values that the importer takes
#     from the edge itself or that have no effect on a static current synapse (`receptor_type` becomes the
#     per-synapse receptor index; `delay`, `weight`, `syn_weight`, `nsyns` are per edge) and the file name;
#   - columns of the edge-types table: only those whose name marks a short-term or long-term plasticity
#     parameter (`_EDGE_DYNAMICS_COLUMNS`); every other column (node selectors, ids, per-type weight, delay and
#     nsyns values, `weight_function`, descriptive labels) is metadata and is listed in the report
#     (`ignored_edge_type_columns`), never merged on silently without being named.
const _SYNAPSE_FILE_PER_SYNAPSE_KEYS = ("receptor_type", "delay", "weight", "syn_weight", "nsyns")
const _EDGE_DYNAMICS_COLUMNS = ("synapse_model", "plasticity", "stp", "stdp", "tau_fac", "tau_rec", "tau_f", "tau_d",
                                "tau_psc", "U", "Wmax", "lambda", "alpha", "mu_plus", "mu_minus", "tau_plus",
                                "tau_minus", "tau_x", "tau_y", "A_plus", "A_minus")
const _EDGE_TYPE_KNOWN_COLUMNS = ("edge_type_id", "target_query", "source_query", "delay", "syn_weight", "nsyns",
                                  "dynamics_params", "model_template", "weight_function")

# ---------------------------------------------------------------------------------------
# Delay rounding (NEST)
# ---------------------------------------------------------------------------------------

"""
    nest_delay_steps(delay_ms, dt) -> Int

Delay in steps as NEST 3.6 stores it (`Time::delay_ms_to_steps`: `ld_round(delay * steps_per_ms)`,
the nearest step with midpoints rounded up). NEST refuses delays shorter than one step.
"""
function nest_delay_steps(delay_ms::Real, dt::Real)
    steps = floor(Int, delay_ms * (1 / dt) + 0.5)
    steps >= 1 || throw(ArgumentError("delay $delay_ms ms is shorter than one step of dt = $dt ms " *
                                      "(it rounds to $steps steps; NEST refuses it)"))
    return steps
end

# ---------------------------------------------------------------------------------------
# Edge attributes
# ---------------------------------------------------------------------------------------

# A numeric edge attribute: group datasets (typed, not copied when already Float64) and
# edge-type column values; the dataset wins, as in BMTK.
struct _EdgeNumber
    name::String
    columns::Dict{Int,Vector{Float64}}   # edge group id => column
    per_type::Dict{Int,Float64}          # edge type id => value of the types table
    default::Union{Nothing,Float64}
end

function _edge_number(pop::EdgePopulation, name::AbstractString; default = nothing, truncate = false)
    columns = Dict{Int,Vector{Float64}}()
    for (group_id, group) in pop.groups
        haskey(group, name) || continue
        column = group[name]
        eltype(column) <: Real || throw(ArgumentError("edge population $(pop.name): $name is not numeric"))
        values = convert(Vector{Float64}, column)
        columns[group_id] = truncate ? trunc.(values) : values
    end
    per_type = Dict{Int,Float64}()
    for type_id in keys(pop.types)
        value = _parse_type_float(pop, type_id, name)
        value === nothing || (per_type[type_id] = value)
    end
    return _EdgeNumber(String(name), columns, per_type, default)
end

# Value of the attribute for edge `e` (1-based row of the edge population).
@inline function _edge_value(c::_EdgeNumber, pop::EdgePopulation, e::Integer)
    column = get(c.columns, pop.edge_group_id[e], nothing)
    column === nothing || return @inbounds column[pop.edge_group_index[e]+1]
    value = get(c.per_type, pop.edge_type_id[e], nothing)
    value === nothing || return value
    c.default === nothing && throw(ArgumentError(
        "edge population $(pop.name): edge $(e - 1) has no $(c.name) (neither dataset nor edge-type column)"))
    return c.default
end

# Does any edge have the attribute (dataset or type column)?
_edge_has(c::_EdgeNumber) = !isempty(c.columns) || !isempty(c.per_type)

# Receptor port and grouping signature of every edge type. The port is the receptor key of the
# type's synaptic dynamics_params file (descriptor `receptor`; default `receptor_type`, base 1). The signature
# holds the value of each column of `group_by` (descriptor): `model_template`, `dynamics_params` (the file's entries
# without the per-synapse keys, see `_SYNAPSE_FILE_PER_SYNAPSE_KEYS`) or a column of the edge-types table. Without a
# descriptor the plasticity-like columns (`_EDGE_DYNAMICS_COLUMNS`) are added.
function _edge_type_info(circuit, edges::EdgePopulation, rules::_GlifRules)
    er = _edge_rules(rules, edges.name)
    dir = get(circuit.components, "synaptic_models_dir", nothing)
    ports = Dict{Int,Int}()
    signatures = Dict{Int,Any}()
    plain = filter(c -> !(c in ("model_template", "dynamics_params")), er.group_by)
    rules.descriptor === nothing && (plain = union(plain, _EDGE_DYNAMICS_COLUMNS))
    for type_id in sort!(unique(edges.edge_type_id))
        where = "edge population $(edges.name), edge type $type_id"
        file = _edge_type_value(edges, type_id, "dynamics_params")
        file === nothing && throw(ArgumentError("$where: no dynamics_params file with a $(er.receptor_key) " *
                                                "(NEST glif_psc_double_alpha needs one)"))
        dir === nothing && throw(ArgumentError(
            "circuit config has no components.synaptic_models_dir (needed for $file)"))
        path = _component_file(dir, file, "$where: dynamics_params")
        isfile(path) || throw(ArgumentError("synaptic dynamics_params file not found: $path"))
        dynamics = _read_json(path)
        value = get(dynamics, er.receptor_key, nothing)
        (value isa Real && isinteger(value) && value >= er.receptor_base) || throw(ArgumentError(
            "$path: $(er.receptor_key) must be an integer >= $(er.receptor_base) (NEST ports are 1-based), " *
            "got $(repr(value))"))
        ports[type_id] = Int(value) - er.receptor_base + 1
        extra = [k => dynamics[k] for k in sort!(collect(keys(dynamics)))
                 if !(k in _SYNAPSE_FILE_PER_SYNAPSE_KEYS) && k != er.receptor_key]
        signature = Any[]
        "model_template" in er.group_by && push!(signature, _edge_type_value(edges, type_id, "model_template"))
        # the dynamics content is always read (to report an ignored difference), and enters the signature on request
        ("dynamics_params" in er.group_by || rules.descriptor === nothing) && push!(signature, JSON.json(extra))
        columns = [k => v for (k, v) in sort!(collect(edges.types[type_id]); by = first)
                   if k in plain && !_is_missing_value(v)]
        push!(signature, columns)
        signatures[type_id] = (Tuple(signature), JSON.json(extra))
    end
    return ports, signatures
end

# Group number (1..G) of every edge type: equal signatures share a group.
function _edge_type_groups(signatures::Dict{Int,Any})
    distinct = unique(first(signatures[t]) for t in sort!(collect(keys(signatures))))
    return Dict(t => findfirst(==(first(signatures[t])), distinct) for t in keys(signatures)), length(distinct)
end

# What the weight of each edge type is. BMTK PointNet's built-in weight functions give
# `syn_weight * nsyns`; `weight_functions` (name => symbol, opt-in) maps the names of other
# functions: `:syn_weight` (the per-edge syn_weight alone, no nsyns factor, as the Allen
# run_pointnet.py functions that just return it) or `:syn_weight_nsyns` (the product). A name that
# is neither built in nor mapped is an error: nothing is accepted silently. For IF targets it is a warning
# (`unknown = :warn`): the function is not evaluated and the weight is the product.
const _WEIGHT_FUNCTION_MODES = (:syn_weight, :syn_weight_nsyns)

# edge type id => does the weight carry the nsyns factor?
function _weight_modes(edges::EdgePopulation, rules::_GlifRules; unknown = :error)
    weight_functions = rules.weight_functions
    er = _edge_rules(rules, edges.name)
    for (name, mode) in weight_functions
        mode in _WEIGHT_FUNCTION_MODES || throw(ArgumentError(
            "weight_functions[$(repr(name))] = $(repr(mode)): the value must be one of " *
            "$(join(repr.(_WEIGHT_FUNCTION_MODES), ", "))"))
    end
    modes = Dict{Int,Bool}()
    for type_id in unique(edges.edge_type_id)
        name = _edge_type_value(edges, type_id, "weight_function")
        if haskey(weight_functions, something(name, ""))                  # keyword override
            modes[type_id] = weight_functions[name] === :syn_weight_nsyns
        elseif rules.descriptor !== nothing
            # The descriptor's weight rule replaces the function: built-in and listed names only.
            (name === nothing || name in _BMTK_WEIGHT_FUNCTIONS || name in er.ignore_weight_function) ||
                throw(ArgumentError("edge population $(edges.name), edge type $type_id: weight_function " *
                                    "$(repr(name)) is not listed in edges.$(edges.name).ignore_weight_function of the " *
                                    "descriptor $(rules.descriptor.path)"))
            modes[type_id] = er.multiply_by_nsyns
        elseif name === nothing || name in _BMTK_WEIGHT_FUNCTIONS
            modes[type_id] = true
        elseif unknown === :warn
            @warn "edge population $(edges.name), edge type $type_id: weight_function $(repr(name)) is not evaluated, the " *
                  "weight is syn_weight * nsyns (built in: $(join(_BMTK_WEIGHT_FUNCTIONS, ", ")); see `weight_functions` " *
                  "of build_network)"
            modes[type_id] = true
        else
            throw(ArgumentError("edge population $(edges.name), edge type $type_id: weight_function " *
                                "$(repr(name)) is not supported (built in: $(join(_BMTK_WEIGHT_FUNCTIONS, ", "))). " *
                                "If it returns the per-edge syn_weight, list it in a descriptor " *
                                "(edges.$(edges.name).ignore_weight_function) or map it explicitly: " *
                                "build_network(...; weight_functions = Dict($(repr(String(name))) => :syn_weight)) " *
                                "(`:syn_weight_nsyns` for syn_weight * nsyns)"))
        end
    end
    return modes
end

# Weight of edge `e`: per-edge syn_weight (dataset) or the type column, times nsyns when the type's
# weight function carries it.
@inline function _edge_weight_value(weight, nsyns, modes, edges, e)
    return _edge_weight_value(_edge_value(weight, edges, e), nsyns, modes, edges, e)
end

@inline function _edge_weight_value(w::Float64, nsyns, modes, edges, e)
    n = _edge_value(nsyns, edges, e)
    modes[edges.edge_type_id[e]] && return w * n
    # The weight function ignores nsyns: a multiplicity other than 1 would be lost silently.
    n == 1 || throw(ArgumentError("edge population $(edges.name): edge $(e - 1) has nsyns = $n but the weight function " *
                                  "of its edge type takes syn_weight alone (:syn_weight); map it to :syn_weight_nsyns " *
                                  "or fix the data"))
    return w
end

# ---------------------------------------------------------------------------------------
# One side (source or target) of an edge population
# ---------------------------------------------------------------------------------------

# Node id -> row -> (SNN key index, local index), as compact arrays.
struct _Side
    name::String
    index::Union{Nothing,Dict{Int,Int}}   # node id -> row (`nothing` when ids are 0..n-1)
    n::Int                                # rows of the SONATA population
    key_index::Vector{UInt16}             # row -> index in `keys`
    local_index::Vector{Int32}            # row -> index inside the SNN population
    keys::Vector{Symbol}
end

function _edge_side(circuit, built, popname::String)
    pop = circuit.nodes[popname]
    row_key = built.row_key[popname]
    keys = unique(row_key)
    length(keys) < typemax(UInt16) ||
        throw(ArgumentError("population $popname: more than $(typemax(UInt16)) node types"))
    position = Dict(key => i for (i, key) in enumerate(keys))
    return _Side(popname, _row_of_node_id(pop), length(pop.node_id),
                 UInt16[position[k] for k in row_key], Int32.(built.row_local[popname]), keys)
end

@inline function _side_row(side::_Side, id::Int, edgename)
    row = _lookup_row(side.index, id, side.n)
    row == 0 && throw(ArgumentError("edge population $edgename: node id $id is not in " *
                                    "node population $(side.name)"))
    return row
end

# ---------------------------------------------------------------------------------------
# Edge populations that target GLIF classes
# ---------------------------------------------------------------------------------------

# Are the targets of `edges` GLIF classes? All of them or none.
function _targets_glif(built, edges::EdgePopulation)
    keys = unique(built.row_key[edges.target])
    glif = count(k -> haskey(built.glif, k), keys)
    glif == 0 && return false
    glif == length(keys) && return true
    throw(ArgumentError("edge population $(edges.name): its target population $(edges.target) mixes " *
                        "GLIF double-alpha node types with other models; split the population"))
end

# The edge attributes read by the GLIF path.
function _glif_edge_attributes(edges::EdgePopulation, default_delay::Float64, rules::_GlifRules)
    er = _edge_rules(rules, edges.name)
    _check_edge_templates(edges)
    modes = _weight_modes(edges, rules)
    _check_fits_int32(length(edges.source_node_id), "edges of population $(edges.name)")
    weight = _edge_number(edges, er.weight_column)
    _edge_has(weight) || throw(ArgumentError("edge population $(edges.name) has no $(er.weight_column)"))
    nsyns = _edge_number(edges, "nsyns"; default = 1.0, truncate = true)
    delay = _edge_number(edges, er.delay_column; default = default_delay)
    return weight, nsyns, delay, modes
end

"""
    _scan_glif_polarity(circuit, built) -> Dict{Symbol,Union{Nothing,Vector{Symbol}}}

For every pending GLIF class the polarity of each port (`:exc` or `:inh`) from the signs of the
weights of the edges that end on it: a port that only receives negative weights is `:inh`, one
that receives positive weights or nothing is `:exc`. A port with weights of both signs makes the
polarity of the class undeclared (`nothing`, with a warning).
"""
function _scan_glif_polarity(circuit, built, rules::_GlifRules)
    signs = Dict(key => zeros(UInt8, pending.n_ports) for (key, pending) in built.glif)
    for name in sort!(collect(keys(circuit.edges)))
        edges = circuit.edges[name]
        _targets_glif(built, edges) || continue
        weight, nsyns, _, modes = _glif_edge_attributes(edges, 1.0, rules)
        ports, _ = _edge_type_info(circuit, edges, rules)
        post = _edge_side(circuit, built, edges.target)
        for e in eachindex(edges.source_node_id)
            row = _side_row(post, edges.target_node_id[e], edges.name)
            key = post.keys[post.key_index[row]]
            port = ports[edges.edge_type_id[e]]
            port <= length(signs[key]) || throw(ArgumentError(
                "edge population $(edges.name): edge $(e - 1) uses receptor_type $port but the target " *
                "population $key has $(length(signs[key])) ports"))
            w = _edge_weight_value(weight, nsyns, modes, edges, e)
            signs[key][port] |= w > 0 ? 0x01 : w < 0 ? 0x02 : 0x00
        end
    end
    result = Dict{Symbol,Union{Nothing,Vector{Symbol}}}()
    for (key, bits) in signs
        if any(==(0x03), bits)
            @warn "GLIF class $key: receptor(s) $(findall(==(0x03), bits)) receive weights of both signs; " *
                  "the polarity of the class is not declared"
            result[key] = nothing
        else
            result[key] = [b == 0x02 ? :inh : :exc for b in bits]
        end
    end
    return result
end

"""
    _build_glif_edge_population(circuit, edges, built, dt, default_delay, rules) -> Dict{Symbol,Any}

Build the synapses of one edge population whose targets are GLIF classes (see the file
header). Counts go to `built.stats[edges.name]`.
"""
function _build_glif_edge_population(circuit, edges::EdgePopulation, built, dt::Float64,
                                     default_delay::Float64, rules::_GlifRules)
    er = _edge_rules(rules, edges.name)
    weight, nsyns, delay, modes = _glif_edge_attributes(edges, default_delay, rules)
    n = length(edges.source_node_id)
    _edge_has(delay) ||
        @warn "edge population $(edges.name) has no delay: default_delay = $default_delay ms used"

    ports, signatures = _edge_type_info(circuit, edges, rules)
    group_of, n_groups = _edge_type_groups(signatures)
    pre = _edge_side(circuit, built, edges.source)
    post = _edge_side(circuit, built, edges.target)
    # `n_syns_` (trailing underscore) is not read by BMTK: ignored; any value other than 1 is counted and warned.
    n_syns_values = [g["n_syns_"] for g in values(edges.groups) if haskey(g, "n_syns_")]
    n_syns_other = sum(count(!=(1), v) for v in n_syns_values; init = 0)
    n_syns_other > 0 && @warn "edge population $(edges.name): $n_syns_other edges have n_syns_ != 1; BMTK ignores " *
                              "that column (only `nsyns` multiplies), so does this importer"
    # Edge-type columns that do not split objects: the whitelist is `group_by` of the descriptor (without a descriptor:
    # the plasticity-like columns, with a warning that the conservative default applies).
    split_on = rules.descriptor === nothing ? union(er.group_by, _EDGE_DYNAMICS_COLUMNS) : er.group_by
    known = union(_EDGE_TYPE_KNOWN_COLUMNS, [er.weight_column, er.delay_column])
    ignored_columns = sort!(unique(k for t in keys(edges.types) for k in keys(edges.types[t])
                                   if !(k in known) && !(k in split_on)))
    isempty(ignored_columns) || @warn "edge population $(edges.name): edge-type columns $(join(ignored_columns, ", ")) " *
                                      "are not in group_by: ignored (they do not split synapse objects)"
    if rules.descriptor === nothing
        @warn "edge population $(edges.name): no import descriptor; objects are split by model_template and the " *
              "synaptic dynamics file content (conservative default). Write a <circuit>.snn.yaml to choose."
    elseif !("dynamics_params" in er.group_by) && length(unique(last(signatures[t]) for t in keys(signatures))) > 1
        @warn "edge population $(edges.name): the synaptic dynamics files differ beyond $(er.receptor_key) but " *
              "dynamics_params is not in group_by: the differences are ignored"
    end
    stats = Dict{String,Any}("edges" => n, "nsyns_column" => _edge_has(nsyns),
                             "n_syns_ignored" => !isempty(n_syns_values), "n_syns_not_one" => n_syns_other,
                             "edge_type_groups" => n_groups, "ignored_edge_type_columns" => ignored_columns)

    # Pass 1: object of every edge, object sizes, delay histogram.
    n_post, n_pre = length(post.keys), length(pre.keys)
    n_objects = n_pre * n_post * n_groups
    n_objects < typemax(Int32) || throw(ArgumentError("edge population $(edges.name): too many objects"))
    ports_of_key = [built.glif[k].n_ports for k in post.keys]
    object_of = Vector{Int32}(undef, n)
    counts = zeros(Int32, n_objects)
    histogram = Dict{Int,Int}()
    for e in 1:n
        row_s = _side_row(pre, edges.source_node_id[e], edges.name)
        row_t = _side_row(post, edges.target_node_id[e], edges.name)
        kt = Int(post.key_index[row_t])
        type_id = edges.edge_type_id[e]
        ports[type_id] <= ports_of_key[kt] || throw(ArgumentError(
            "edge population $(edges.name): edge $(e - 1) uses receptor_type $(ports[type_id]) but the target " *
            "population $(post.keys[kt]) has $(ports_of_key[kt]) ports"))
        b = ((Int(pre.key_index[row_s]) - 1) * n_post + (kt - 1)) * n_groups + group_of[type_id]
        object_of[e] = b
        counts[b] += 1
        steps = nest_delay_steps(_edge_value(delay, edges, e), dt)
        histogram[steps] = get(histogram, steps, 0) + 1
    end
    stats["delay_steps"] = histogram
    stats["max_delay_steps"] = maximum(keys(histogram))

    # Pass 2: counting sort of the edges by object, then one SpikingSynapse per object.
    perm, starts = _sort_into_blocks(object_of, counts)
    synapses = Dict{Symbol,Any}()
    total, autapses = 0, 0
    for b in 1:n_objects
        starts[b] == starts[b+1] && continue
        g = (b - 1) % n_groups + 1
        r = (b - 1) ÷ n_groups
        kt, ks = r % n_post + 1, r ÷ n_post + 1
        pre_key, post_key = pre.keys[ks], post.keys[kt]
        stem = Symbol(edges.name, "__", pre_key, "__", post_key)
        name = n_groups == 1 ? stem : Symbol(stem, "__g", g)
        members = view(perm, starts[b]:(starts[b+1]-1))
        i, j, w, receptor, delays = _glif_object_arrays(edges, pre, post, members, ports, weight, nsyns, modes, delay, dt)
        pre_key == post_key && (autapses += count(k -> i[k] == j[k], eachindex(i)))
        synapses[name] = SpikingSynapse(built.populations[pre_key], built.populations[post_key];
                                        i, j, w, receptor, delaytime = delays, name = String(name))
        total += length(i)
    end
    stats["objects"] = length(synapses)
    stats["synapses"] = total
    stats["autapses"] = autapses
    built.stats[edges.name] = stats
    return synapses
end

# `perm[starts[b]:starts[b+1]-1]` are the edges of object `b`, in file order.
function _sort_into_blocks(block_of::Vector{Int32}, counts::Vector{Int32})
    starts = Vector{Int}(undef, length(counts) + 1)
    starts[1] = 1
    for b in eachindex(counts)
        starts[b+1] = starts[b] + counts[b]
    end
    next = copy(starts)
    perm = Vector{Int32}(undef, length(block_of))
    for e in eachindex(block_of)
        b = block_of[e]
        perm[next[b]] = e
        next[b] += 1
    end
    return perm, starts
end

# Edge-list arrays of the edges `members` of one object: postsynaptic and presynaptic local
# indices, weights (Float32, nsyns * syn_weight), receptor indices and delays in ms (whole steps
# of `dt`, NEST rounding).
function _glif_object_arrays(edges, pre, post, members, ports, weight, nsyns, modes, delay, dt)
    m = length(members)
    i = Vector{Int32}(undef, m)
    j = Vector{Int32}(undef, m)
    w = Vector{Float32}(undef, m)
    receptor = Vector{UInt8}(undef, m)
    delays = Vector{Float64}(undef, m)
    for (k, e) in enumerate(members)
        j[k] = pre.local_index[_side_row(pre, edges.source_node_id[e], edges.name)]
        i[k] = post.local_index[_side_row(post, edges.target_node_id[e], edges.name)]
        value = _edge_weight_value(weight, nsyns, modes, edges, e)
        isfinite(value) || throw(ArgumentError("edge population $(edges.name): non-finite weight"))
        w[k] = value
        receptor[k] = _port_byte(ports[edges.edge_type_id[e]])
        delays[k] = nest_delay_steps(_edge_value(delay, edges, e), dt) * dt
    end
    return i, j, w, receptor, delays
end

_port_byte(port::Int) = port <= typemax(UInt8) ? UInt8(port) : throw(ArgumentError(
    "receptor_type $port exceeds $(typemax(UInt8)) (the importer stores receptor indices in a byte)"))
