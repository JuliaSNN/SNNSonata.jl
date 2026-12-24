# SONATA edge populations -> SNNModels `SpikingSynapse`s.
#
# Inputs:  a `SonataCircuit`, the populations built by `build/populations.jl`, the delay used
#          for edges without one.
# Outputs: synapse key => `SpikingSynapse`.
#
# One edge population can connect several SNN populations (node types are split) and use
# both receptors, so its edges are partitioned into blocks (pre key, post key, receptor);
# each block is one `SpikingSynapse`. Edges are static (Tier 1: no plasticity). Edge
# populations that target GLIF double-alpha populations take the path of
# `build/glif_synapses.jl`.

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

# Edge model templates built as static synapses; anything else (e.g. stdp_synapse) is refused.
const _STATIC_EDGE_TEMPLATES = ("snn:SpikingSynapse", "static_synapse", "nest:static_synapse")

# Receptor names written by users in the `snn_target` column become Symbols: keep them plain.
# `\A ... \z` anchor at the true string ends (PCRE `$` also matches before a final "\n").
const _RECEPTOR_NAME = r"\A[A-Za-z0-9_]+\z"

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _build_synapses(circuit, built, dt, default_delay) -> Dict{Symbol,Any}

Build every edge population of `circuit` (sorted by name) as static `SpikingSynapse`s.
"""
function _build_synapses(circuit, built, dt::Float64, default_delay::Float64,
                         rules::_GlifRules = _GlifRules(nothing, Dict{String,Symbol}()))
    synapses = Dict{Symbol,Any}()
    for name in sort!(collect(keys(circuit.edges)))
        edges = circuit.edges[name]
        if isempty(edges.source_node_id)
            @info "edge population $name has no edges"
            continue
        end
        part = _targets_glif(built, edges) ?
               _build_glif_edge_population(circuit, edges, built, dt, default_delay, rules) :
               _build_edge_population(circuit, edges, built, default_delay, rules)
        merge!(synapses, part)
    end
    return synapses
end

function _build_edge_population(circuit, edges::EdgePopulation, built, default_delay, rules)
    _check_edge_templates(edges)
    _warn_synaptic_dynamics(circuit, edges)
    weights = _edge_weights(edges, rules)
    delays = _edge_delays(edges, default_delay)

    # SONATA ids -> (SNN key, local index) on both sides.
    pre_keys, pre_local = _map_edge_nodes(circuit, built, edges.source, edges.source_node_id, edges.name)
    post_keys, post_local = _map_edge_nodes(circuit, built, edges.target, edges.target_node_id, edges.name)
    receptors, weights = _edge_receptors(edges, weights, post_keys, built)

    # Weights are expressed in the input unit of the target population's template.
    weights .*= [built.weight_scale[k] for k in post_keys]

    blocks = _partition_blocks(pre_keys, post_keys, receptors)
    synapses = Dict{Symbol,Any}()
    autapses = 0
    for ((pre, post, receptor), members) in sort!(collect(blocks); by = first)
        block_name = length(blocks) == 1 ? Symbol(edges.name) :
                     Symbol(edges.name, "__", pre, "__", post, "__", receptor)
        syn, dropped = _build_block(built, pre, post, receptor, block_name, pre_local[members],
                                    post_local[members], weights[members],
                                    delays === nothing ? nothing : delays[members])
        autapses += dropped
        syn === nothing || (synapses[block_name] = syn)
    end
    autapses > 0 &&
        @warn "edge population $(edges.name): dropped $autapses self-connections: SNNModels " *
              "SpikingSynapse cannot hold autapses"
    return synapses
end

# ---------------------------------------------------------------------------------------
# Edge attributes
# ---------------------------------------------------------------------------------------

function _check_edge_templates(edges::EdgePopulation)
    for template in unique(_edge_string_attribute(edges, "model_template"))
        (template === nothing || template in _STATIC_EDGE_TEMPLATES) && continue
        throw(ArgumentError("edge population $(edges.name): synapse model $template is not " *
                            "supported (Tier 1 builds static synapses; plasticity is not supported)"))
    end
    return nothing
end

# Synaptic dynamics files are read but not used by static synapses: say so if non-empty.
function _warn_synaptic_dynamics(circuit, edges::EdgePopulation)
    for type_id in sort!(unique(edges.edge_type_id))
        file = _edge_type_value(edges, type_id, "dynamics_params")
        file === nothing && continue
        # No fallback directory: a missing entry would resolve the name against the CWD.
        dir = get(circuit.components, "synaptic_models_dir", nothing)
        dir === nothing && throw(ArgumentError(
            "circuit config has no components.synaptic_models_dir (needed for $file)"))
        path = _component_file(dir, file, "edge population $(edges.name): dynamics_params")
        isfile(path) || throw(ArgumentError("synaptic dynamics_params file not found: $path"))
        params = _read_json(path)
        isempty(params) ||
            @warn "edge population $(edges.name), edge type $type_id: synaptic parameters " *
                  "$(join(sort!(collect(keys(params))), ", ")) ignored (static synapses)"
    end
    return nothing
end

# Weight of every edge: `syn_weight * nsyns`, as BMTK PointNet and the GLIF path (`nsyns` is the number of synapses of
# the edge: dataset or edge-type column, else 1).
function _edge_weights(edges::EdgePopulation, rules)
    weights = _edge_float_attribute(edges, "syn_weight")
    weights === nothing && throw(ArgumentError("edge population $(edges.name) has no syn_weight"))
    all(isfinite, weights) ||
        throw(ArgumentError("edge population $(edges.name): non-finite syn_weight"))
    # a descriptor gives the weight rule of the edge populations it lists
    listed = rules.descriptor !== nothing && haskey(rules.descriptor.edges, edges.name)
    modes = _weight_modes(edges, listed ? rules : _GlifRules(nothing, rules.weight_functions); unknown = :warn)
    nsyns = _edge_number(edges, "nsyns"; default = 1.0, truncate = true)
    return [_edge_weight_value(weights[e], nsyns, modes, edges, e) for e in eachindex(weights)]
end

# Delays in ms, or `nothing` for SNNModels synapses exported without delays
# (foreign edges without a delay get `default_delay`, with a warning).
function _edge_delays(edges::EdgePopulation, default_delay::Float64)
    delays = _edge_float_attribute(edges, "delay")
    if delays === nothing
        templates = _edge_string_attribute(edges, "model_template")
        all(==("snn:SpikingSynapse"), templates) && return nothing
        @warn "edge population $(edges.name) has no delay: default_delay = $default_delay ms used"
        return fill(default_delay, length(edges.source_node_id))
    end
    all(d -> isfinite(d) && d >= 0, delays) ||
        throw(ArgumentError("edge population $(edges.name): negative or non-finite delay"))
    return delays
end

# ---------------------------------------------------------------------------------------
# Node ids and receptors
# ---------------------------------------------------------------------------------------

# SNN key and local index of every node id of one edge side.
function _map_edge_nodes(circuit, built, popname::String, ids::Vector{Int}, edgename)
    pop = circuit.nodes[popname]
    index = _row_of_node_id(pop)
    keys_out = Vector{Symbol}(undef, length(ids))
    local_out = Vector{Int}(undef, length(ids))
    for (e, id) in enumerate(ids)
        row = _lookup_row(index, id, length(pop.node_id))
        row == 0 && throw(ArgumentError("edge population $edgename: node id $id is not in " *
                                        "node population $popname"))
        keys_out[e] = built.row_key[popname][row]
        local_out[e] = built.row_local[popname][row]
    end
    return keys_out, local_out
end

# Receptor of every edge and the weights to use with it (the sign picks the receptor
# when the file does not name one: `w >= 0` is `:glu`, `w < 0` is `:gaba`, and inhibitory
# weights are made positive, as SNNModels expects).
function _edge_receptors(edges::EdgePopulation, weights::Vector{Float64}, post_keys, built)
    named = _edge_string_attribute(edges, "snn_target")
    receptors = Vector{Symbol}(undef, length(weights))
    signed = copy(weights)
    for e in eachindex(weights)
        target = named[e]
        if target !== nothing
            occursin(_RECEPTOR_NAME, target) ||
                throw(ArgumentError("edge population $(edges.name): invalid snn_target $(repr(target))"))
            receptors[e] = Symbol(target)
        elseif built.populations[post_keys[e]] isa Identity
            receptors[e] = :g
        else
            receptors[e] = weights[e] >= 0 ? :glu : :gaba
            signed[e] = abs(weights[e])
        end
    end
    return receptors, signed
end

function _partition_blocks(pre_keys, post_keys, receptors)
    blocks = Dict{Tuple{Symbol,Symbol,Symbol},Vector{Int}}()
    for e in eachindex(pre_keys)
        push!(get!(Vector{Int}, blocks, (pre_keys[e], post_keys[e], receptors[e])), e)
    end
    return blocks
end

# ---------------------------------------------------------------------------------------
# One block
# ---------------------------------------------------------------------------------------

# Build the SpikingSynapse of one block; return it (or `nothing` if empty) and the number of
# dropped self-connections.
function _build_block(built, pre_key, post_key, receptor, name, pre, post, weights, delays)
    # Autapses: SNNModels removes the diagonal of a recurrent matrix, so drop them here and
    # keep weights and delays aligned with the remaining edges.
    keep = pre_key == post_key ? pre .!= post : trues(length(pre))
    dropped = count(!, keep)
    pre, post, weights = pre[keep], post[keep], weights[keep]
    delays = delays === nothing ? nothing : delays[keep]
    isempty(pre) && return nothing, dropped

    pre_pop = built.populations[pre_key]
    post_pop = built.populations[post_key]
    _check_fits_int32(length(pre), "synapses of block $name")
    W, order = _assemble_csc(Int(post_pop.N), Int(pre_pop.N), pre, post, weights, String(name))
    sorted_delays = delays === nothing ? nothing : delays[order]
    return _spiking_synapse(pre_pop, post_pop, receptor, W, sorted_delays, name), dropped
end

"""
    _assemble_csc(npost, npre, pre, post, weights, name) -> (W, order)

The `npost × npre` sparse matrix with `W[post[e], pre[e]] = weights[e]`, built directly in
CSC order, and the permutation `order` from edge order to CSC order (apply it to the
delays). `sparse(I, J, V)` is not used: it would sum duplicate pairs and hide the
permutation. Duplicate (pre, post) pairs are an error.
"""
function _assemble_csc(npost::Int, npre::Int, pre::Vector{Int}, post::Vector{Int},
                       weights::Vector{Float64}, name::AbstractString)
    # CSC order = by presynaptic neuron (column), then postsynaptic neuron (row).
    keys = (pre .- 1) .* npost .+ post
    order = sortperm(keys)
    duplicates = count(i -> keys[order[i]] == keys[order[i-1]], 2:length(order))
    duplicates > 0 && throw(ArgumentError(
        "block $name: $duplicates duplicate (source, target) pairs: multapses are not supported"))

    # colptr by counting sort over the presynaptic index.
    colptr = zeros(Int, npre + 1)
    for j in pre
        colptr[j+1] += 1
    end
    colptr[1] = 1
    cumsum!(colptr, colptr)
    return SparseMatrixCSC(npost, npre, colptr, post[order], weights[order]), order
end

# Construct the synapse, then set per-synapse delays (the constructor only draws delays
# from a distribution, so a Dirac placeholder is overwritten with the file values, in CSC
# order; a delay common to all synapses is stored once, as the constructor does).
function _spiking_synapse(pre_pop, post_pop, receptor, W, delays, name)
    if delays === nothing
        syn = SpikingSynapse(pre_pop, post_pop, receptor; conn = W, name = String(name))
        _check_stored_structure(syn, W, name)
    else
        syn = SpikingSynapse(pre_pop, post_pop, receptor; conn = W, name = String(name),
                             delay_dist = Dirac(delays[1]))
        # The delays are in the CSC order of `W`: they are valid only if SNNModels kept it.
        _check_stored_structure(syn, W, name)
        _set_delays!(syn, delays, name)
    end
    return syn
end

# Error unless SNNModels stored the synapses of `syn` with the CSC structure of `W` (same
# column pointers and row indices, hence the same synapse order and count). Probed on
# SNNModels 2.3.1, src/connections/spiking_synapse.jl:74-76 (fields `colptr`, `I`) and
# :227 (`_csc_int32(w)` keeps the CSC order of the given matrix).
function _check_stored_structure(syn, W::SparseMatrixCSC, name)
    (syn.colptr == W.colptr && syn.I == W.rowval) || throw(ArgumentError(
        "block $name: SNNModels stored the synapses with a different CSC structure than " *
        "the assembled matrix ($(length(syn.I)) synapses, expected $(nnz(W))); per-synapse " *
        "values would be misaligned"))
    return nothing
end

# Write the per-synapse delays (ms, CSC order) into the delay parameter of `syn`.
# SNNModels has no public per-synapse delay argument, so delays are written into
# `syn.param.delaytime` after construction with a `Dirac` placeholder; the field
# `delaytime::Vector{FT}` of `SpikingSynapseDelayParameter` (SNNModels 2.3.1,
# src/connections/spiking_synapse.jl:32-36) holds one delay per synapse or one common
# delay, and is converted to steps at the first `forward!` (:43-49).
function _set_delays!(syn, delays::AbstractVector{<:Real}, name)
    syn.param isa SNNModels.SpikingSynapseDelayParameter || throw(ArgumentError(
        "block $name: the SNNModels synapse has no per-synapse delay parameter " *
        "(got $(typeof(syn.param)))"))

    FT = eltype(syn.W)
    delaytime = allequal(delays) ? FT[delays[1]] : FT.(delays)
    length(delaytime) in (1, length(syn.W)) || throw(ArgumentError(
        "block $name: $(length(delays)) delays for $(length(syn.W)) synapses"))
    syn.param.delaytime = delaytime
    return syn
end
