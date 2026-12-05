# SONATA edge populations onto GLIF double-alpha populations -> SNNModels `SpikingSynapse`s.
#
# Inputs:  a `SonataCircuit`, the populations built by `build/populations.jl` (with the
#          receptor amplitudes of every GLIF population), the run `dt` and the delay used for
#          edges without one.
# Outputs: synapse key => `SpikingSynapse`, two per block (fast and slow alpha receptor), and
#          counts for the build report (`built.stats`).
#
# BMTK PointNet conventions reproduced here (see `docs/src/glif_import.md`):
#   weight  = nsyns * syn_weight    (`nsyns` is the dataset or edge-type column named exactly
#                                    `nsyns`, else 1; `n_syns_` is ignored, as in BMTK)
#   port    = `receptor_type` of the edge type's dynamics_params file (1-based, NEST)
#   delay   = per-edge `delay` dataset, else the edge-type column, rounded to the NEAREST
#             multiple of `dt` (midpoints up), at least one step (NEST `ld_round`)
# A NEST connection on port k with weight w acts as w on receptor `fast<k>` and
# `amp_slow[k] * w` on receptor `slow<k>` of the target type.
#
# One block = one (source population, target population, port); a block holds the synapses
# of all edges of that triple, with one delay per synapse (stored once when all are equal,
# which selects the constant-delay spike ring of SNNModels). Edges are sorted into blocks
# with two counting passes over compact `Int32` arrays, so no per-edge `Symbol`s, dense
# matrices or copies of the edge file are made.

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

# `weight_function` names of BMTK PointNet that compute `syn_weight * nsyns`.
const _BMTK_WEIGHT_FUNCTIONS = ("default_weight_fnc", "set_syn_weight", "wmax")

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

# Receptor port of every edge type: `receptor_type` of its synaptic dynamics_params file.
function _edge_type_ports(circuit, edges::EdgePopulation)
    dir = get(circuit.components, "synaptic_models_dir", nothing)
    ports = Dict{Int,Int}()
    for type_id in sort!(unique(edges.edge_type_id))
        where = "edge population $(edges.name), edge type $type_id"
        file = _edge_type_value(edges, type_id, "dynamics_params")
        file === nothing && throw(ArgumentError("$where: no dynamics_params file with a receptor_type " *
                                                "(NEST glif_psc_double_alpha needs one)"))
        dir === nothing && throw(ArgumentError(
            "circuit config has no components.synaptic_models_dir (needed for $file)"))
        path = _component_file(dir, file, "$where: dynamics_params")
        isfile(path) || throw(ArgumentError("synaptic dynamics_params file not found: $path"))
        value = get(_read_json(path), "receptor_type", nothing)
        (value isa Real && isinteger(value) && value >= 1) || throw(ArgumentError(
            "$path: receptor_type must be an integer >= 1 (NEST ports are 1-based), got $(repr(value))"))
        ports[type_id] = Int(value)
    end
    return ports
end

# Only the BMTK weight function that is `syn_weight * nsyns` is understood.
function _check_weight_function(edges::EdgePopulation)
    for type_id in unique(edges.edge_type_id)
        name = _edge_type_value(edges, type_id, "weight_function")
        (name === nothing || name in _BMTK_WEIGHT_FUNCTIONS) && continue
        throw(ArgumentError("edge population $(edges.name), edge type $type_id: weight_function " *
                            "$(repr(name)) is not supported (known: $(join(_BMTK_WEIGHT_FUNCTIONS, ", ")))"))
    end
    return nothing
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
# Entry points
# ---------------------------------------------------------------------------------------

# Are the targets of `edges` GLIF double-alpha populations? All of them or none.
function _targets_glif(built, edges::EdgePopulation)
    keys = unique(built.row_key[edges.target])
    glif = count(k -> haskey(built.ports, k), keys)
    glif == 0 && return false
    glif == length(keys) && return true
    throw(ArgumentError("edge population $(edges.name): its target population $(edges.target) mixes " *
                        "GLIF double-alpha node types with other models; split the population"))
end

"""
    _build_glif_edge_population(circuit, edges, built, dt, default_delay) -> Dict{Symbol,Any}

Build the synapses of one edge population whose targets are GLIF double-alpha populations
(see the file header). Counts go to `built.stats[edges.name]`.
"""
function _build_glif_edge_population(circuit, edges::EdgePopulation, built, dt::Float64,
                                     default_delay::Float64)
    _check_edge_templates(edges)
    _check_weight_function(edges)
    n = length(edges.source_node_id)
    _check_fits_int32(n, "edges of population $(edges.name)")

    ports = _edge_type_ports(circuit, edges)
    weight = _edge_number(edges, "syn_weight")
    _edge_has(weight) || throw(ArgumentError("edge population $(edges.name) has no syn_weight"))
    nsyns = _edge_number(edges, "nsyns"; default = 1.0, truncate = true)
    delay = _edge_number(edges, "delay"; default = default_delay)
    _edge_has(delay) ||
        @warn "edge population $(edges.name) has no delay: default_delay = $default_delay ms used"

    pre = _edge_side(circuit, built, edges.source)
    post = _edge_side(circuit, built, edges.target)
    stats = Dict{String,Any}("edges" => n, "nsyns_column" => _edge_has(nsyns),
                             "n_syns_ignored" => any(g -> haskey(g, "n_syns_"), values(edges.groups)))

    block_of, counts, max_port = _count_glif_blocks!(edges, built, pre, post, ports, delay, dt, stats)
    perm, starts = _sort_into_blocks(block_of, counts)
    return _emit_glif_blocks(edges, built, pre, post, ports, weight, nsyns, delay, dt, max_port,
                             block_of, perm, starts, stats)
end

# ---------------------------------------------------------------------------------------
# Pass 1: block of every edge, block sizes, delay histogram
# ---------------------------------------------------------------------------------------

# Block number (1-based) of (source key, target key, port).
@inline _block_number(ks, kt, port, n_post_keys, max_port) = ((ks - 1) * n_post_keys + (kt - 1)) * max_port + port

function _count_glif_blocks!(edges, built, pre, post, ports, delay, dt, stats)
    n = length(edges.source_node_id)
    max_port = maximum(length(built.ports[k]) for k in post.keys)
    n_post_keys = length(post.keys)
    n_blocks = length(pre.keys) * n_post_keys * max_port
    n_blocks < typemax(Int32) || throw(ArgumentError("edge population $(edges.name): too many blocks"))
    ports_of_key = [length(built.ports[k]) for k in post.keys]

    block_of = Vector{Int32}(undef, n)
    counts = zeros(Int32, n_blocks)
    histogram = Dict{Int,Int}()
    for e in 1:n
        row_s = _side_row(pre, edges.source_node_id[e], edges.name)
        row_t = _side_row(post, edges.target_node_id[e], edges.name)
        kt = Int(post.key_index[row_t])
        port = ports[edges.edge_type_id[e]]
        port <= ports_of_key[kt] || throw(ArgumentError(
            "edge population $(edges.name): edge $(e - 1) uses receptor_type $port but the target " *
            "population $(post.keys[kt]) has $(ports_of_key[kt]) ports"))
        b = _block_number(Int(pre.key_index[row_s]), kt, port, n_post_keys, max_port)
        block_of[e] = b
        counts[b] += 1
        steps = nest_delay_steps(_edge_value(delay, edges, e), dt)
        histogram[steps] = get(histogram, steps, 0) + 1
    end
    stats["delay_steps"] = histogram
    stats["max_delay_steps"] = maximum(keys(histogram))
    return block_of, counts, max_port
end

# ---------------------------------------------------------------------------------------
# Pass 2: counting sort of the edges by block
# ---------------------------------------------------------------------------------------

# `perm[starts[b]:starts[b+1]-1]` are the edges of block `b`, in file order.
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

# ---------------------------------------------------------------------------------------
# Pass 3: one pair of synapses per block
# ---------------------------------------------------------------------------------------

function _emit_glif_blocks(edges, built, pre, post, ports, weight, nsyns, delay, dt, max_port,
                           block_of, perm, starts, stats)
    n_post_keys = length(post.keys)
    synapses = Dict{Symbol,Any}()
    totals = (autapses = 0, merged = 0, synapses = 0, blocks = 0)
    for b in 1:(length(starts)-1)
        starts[b] == starts[b+1] && continue
        port = (b - 1) % max_port + 1
        r = (b - 1) ÷ max_port
        kt, ks = r % n_post_keys + 1, r ÷ n_post_keys + 1
        pre_key, post_key = pre.keys[ks], post.keys[kt]

        members = view(perm, starts[b]:(starts[b+1]-1))
        block = _glif_block(edges, pre, post, pre_key == post_key, members, weight, nsyns, delay, dt,
                            built.populations[pre_key].N, built.populations[post_key].N)
        totals = (autapses = totals.autapses + block.autapses, merged = totals.merged + block.merged,
                  synapses = totals.synapses + length(block.weights), blocks = totals.blocks + 1)
        isempty(block.weights) && continue

        # Fast receptor with weight w, slow receptor with amp_slow * w (same structure and delays).
        amp = built.ports[post_key][port]
        stem = Symbol(edges.name, "__", pre_key, "__", post_key, "__p", port)
        for (suffix, receptor, scale) in ((:fast, _fast_receptor(port), 1.0), (:slow, _slow_receptor(port), amp))
            name = Symbol(stem, "_", suffix)
            W = SparseMatrixCSC(Int(block.npost), Int(block.npre), block.colptr, block.rowval,
                                scale == 1.0 ? block.weights : block.weights .* Float32(scale))
            synapses[name] = _spiking_synapse(built.populations[pre_key], built.populations[post_key],
                                              receptor, W, block.delays, name)
        end
    end
    stats["autapses_dropped"] = totals.autapses
    stats["multapses_merged"] = totals.merged
    stats["blocks"] = totals.blocks
    stats["synapses_per_receptor"] = totals.synapses
    built.stats[edges.name] = stats
    totals.autapses > 0 &&
        @warn "edge population $(edges.name): dropped $(totals.autapses) self-connections: SNNModels " *
              "SpikingSynapse cannot hold autapses"
    totals.merged > 0 &&
        @info "edge population $(edges.name): merged $(totals.merged) repeated (source, target, port) " *
              "edges into one synapse each (weights summed)"
    return synapses
end

"""
    _glif_block(...) -> NamedTuple

Gather the edges `members` of one block into CSC arrays over the SNN populations
(`Int32` indices, `Float32` weights = nsyns * syn_weight, per-synapse delays in ms rounded to
whole steps, in CSC order). Self-connections are dropped; repeated (source, target) pairs
are summed (an error when their delays differ).
"""
function _glif_block(edges, pre, post, same_population, members, weight, nsyns, delay, dt,
                     npre, npost)
    m = length(members)
    src = Vector{Int32}(undef, m)
    dst = Vector{Int32}(undef, m)
    w = Vector{Float64}(undef, m)
    steps = Vector{Int32}(undef, m)
    for (i, e) in enumerate(members)
        src[i] = pre.local_index[_side_row(pre, edges.source_node_id[e], edges.name)]
        dst[i] = post.local_index[_side_row(post, edges.target_node_id[e], edges.name)]
        w[i] = _edge_value(weight, edges, e) * _edge_value(nsyns, edges, e)
        steps[i] = nest_delay_steps(_edge_value(delay, edges, e), dt)
    end
    all(isfinite, w) || throw(ArgumentError("edge population $(edges.name): non-finite weight"))

    # Autapses cannot be stored: drop them.
    keep = same_population ? (src .!= dst) : trues(m)
    autapses = count(!, keep)
    keep_all = autapses == 0
    keep_all || ((src, dst, w, steps) = (src[keep], dst[keep], w[keep], steps[keep]))

    # CSC order: by source (column), then target (row); merge repeated pairs.
    order = sortperm(Int64.(src) .* Int64(npost + 1) .+ Int64.(dst))
    rowval = Vector{Int32}(undef, length(order))
    weights = Vector{Float32}(undef, length(order))
    kept_steps = Vector{Int32}(undef, length(order))
    colptr = zeros(Int32, Int(npre) + 1)
    n_out, merged, last_src, last_dst = 0, 0, Int32(0), Int32(0)
    for o in order
        if n_out > 0 && src[o] == last_src && dst[o] == last_dst
            steps[o] == kept_steps[n_out] || throw(ArgumentError(
                "edge population $(edges.name): two edges between source $(src[o]) and target $(dst[o]) " *
                "of one port have different delays; they cannot be merged"))
            weights[n_out] = Float32(Float64(weights[n_out]) + w[o])
            merged += 1
        else
            n_out += 1
            rowval[n_out], weights[n_out], kept_steps[n_out] = dst[o], Float32(w[o]), steps[o]
            colptr[src[o]+1] += 1
            last_src, last_dst = src[o], dst[o]
        end
    end
    resize!(rowval, n_out); resize!(weights, n_out); resize!(kept_steps, n_out)
    colptr[1] = 1
    cumsum!(colptr, colptr)
    delays = Float64.(kept_steps) .* dt
    return (npre = npre, npost = npost, colptr = colptr, rowval = rowval, weights = weights,
            delays = delays, autapses = autapses, merged = merged)
end
