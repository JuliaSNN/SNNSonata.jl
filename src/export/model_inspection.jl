# Classification of an SNNModels model before export: what can be written as SONATA.
#
# Inputs:  a `compose` NamedTuple (fields `pop`, `syn`, `stim`).
# Outputs: an export plan (NamedTuple) listing, in key order, the populations (IF or
#          Identity), the static synapses with their pre/post population keys, and the
#          spike inputs with the Identity they drive.
#
# Everything is checked here, before any file is written: an unsupported component is an
# `ArgumentError` naming its key and type, so a failed export leaves the directory as it was.
# What passes re-imports exactly through `build_network` (Tier 1, see docs/src/format.md).

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

# Model keys become SONATA population names, HDF5 group names and file names, so they must match `[A-Za-z][A-Za-z0-9_]*`.
# `\A ... \z` anchor at the true string ends: PCRE `$` also matches before a final "\n",
# so `^...$` would accept "E\n".
const _EXPORT_KEY = r"\A[A-Za-z][A-Za-z0-9_]*\z"

# Receptor names written to the `snn_target` column; the builder accepts the same set.
const _EXPORT_RECEPTOR = r"\A[A-Za-z0-9_]+\z"

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _inspect_model(model) -> NamedTuple

Check that every component of `model` is exportable and return the export plan:
`populations` (key => population), `synapses` (key => (synapse, pre key, post key)) and
`inputs` (stimulus key => (stimulus, Identity key)), each a `Vector` of `Pair`s sorted by
key. See the file header.
"""
function _inspect_model(model)
    model isa NamedTuple && all(f -> hasproperty(model, f), (:pop, :syn, :stim)) ||
        throw(ArgumentError("model must be an SNNModels compose NamedTuple with fields pop, syn, stim"))

    populations = _inspect_populations(model.pop)
    # Components refer to populations by their random `id` string, not by key.
    key_of_id = Dict{String,String}(pop.id => key for (key, pop) in populations)
    synapses = _inspect_synapses(model.syn, key_of_id)
    inputs = _inspect_inputs(model.stim, key_of_id, Dict(populations))

    _check_distinct_keys(populations, synapses, inputs)
    _check_case_distinct_population_keys(populations)
    return (; populations, synapses, inputs)
end

# Keys sorted as strings (the order of node and edge type ids).
_sorted_keys(nt) = sort!([String(k) for k in keys(nt)])

function _check_export_key(key::AbstractString, what::AbstractString)
    occursin(_EXPORT_KEY, key) || throw(ArgumentError(
        "$what key $(repr(key)) is invalid for export: keys must match " *
        "[A-Za-z][A-Za-z0-9_]* (they become SONATA population and file names)"))
    return key
end

# The builder composes populations, synapses and stimuli in one keyword namespace: a key
# shared by two kinds of component would not re-import.
function _check_distinct_keys(populations, synapses, inputs)
    names = [first.(populations); first.(synapses); first.(inputs)]
    shared = sort!(unique(filter(k -> count(==(k), names) > 1, names)))
    isempty(shared) || throw(ArgumentError(
        "keys used by more than one kind of component (population, synapse, stimulus): " *
        "$(join(shared, ", ")); they would not re-import as distinct components"))
    return nothing
end

# Population keys become file names (`<key>.json`, `<key>_spikes.h5`): on a
# case-insensitive file system (macOS, Windows) "E" and "e" would overwrite each other.
function _check_case_distinct_population_keys(populations)
    groups = Dict{String,Vector{String}}()
    for (key, _) in populations
        push!(get!(groups, lowercase(key), String[]), key)
    end
    clashes = sort!([join(names, "/") for names in values(groups) if length(names) > 1])
    isempty(clashes) || throw(ArgumentError(
        "population keys that differ only in case cannot be exported ($(join(clashes, ", "))): " *
        "their file names would collide on case-insensitive file systems"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------------------

const _POPULATION_ERROR = "SNNSonata Tier 1 exports IF and Identity populations"

function _inspect_populations(pops)
    plan = Pair{String,Any}[]
    for key in _sorted_keys(pops)
        _check_export_key(key, "population")
        pop = pops[Symbol(key)]
        if pop isa IF
            # Serialising now checks float type, synapse model and uniform current early.
            _serialize_if(pop)
        elseif pop isa Identity
            _check_identity_precision(pop, key)
        else
            throw(ArgumentError("population $key of type $(nameof(typeof(pop))) cannot be " *
                                "exported: $_POPULATION_ERROR"))
        end
        push!(plan, key => pop)
    end
    return plan
end

# The builder rebuilds virtual nodes as default (Float32) Identity relays: another
# precision would not re-import exactly.
function _check_identity_precision(pop, key)
    eltype(pop.g) == Float32 || throw(ArgumentError(
        "population $key: Identity with element type $(eltype(pop.g)) cannot be exported " *
        "(virtual nodes re-import as Float32 Identity populations)"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Synapses
# ---------------------------------------------------------------------------------------

function _inspect_synapses(syns, key_of_id::Dict{String,String})
    plan = Pair{String,Any}[]
    for key in _sorted_keys(syns)
        _check_export_key(key, "synapse")
        syn = syns[Symbol(key)]
        syn isa SpikingSynapse || throw(ArgumentError(
            "synapse $key of type $(nameof(typeof(syn))) cannot be exported: SNNSonata Tier 1 " *
            "exports static SpikingSynapse connections"))
        _check_static(syn, key)
        _check_synapse_storage(syn, key)
        pre = _population_key(key_of_id, syn.targets[:pre], "synapse $key")
        post = _population_key(key_of_id, syn.targets[:post], "synapse $key")
        push!(plan, key => (syn, pre, post))
    end
    return plan
end

function _check_static(syn, key)
    (syn.LTPParam isa SNNModels.NoLTP && syn.STPParam isa SNNModels.NoSTP) ||
        throw(ArgumentError("synapse $key: plasticity is not representable in SONATA Tier 1 " *
                            "(LTP rule $(nameof(typeof(syn.LTPParam))), STP rule " *
                            "$(nameof(typeof(syn.STPParam))))"))
    return nothing
end

# The exporter writes one edge per stored synapse, with the receptor and, if any, the delay
# of that synapse: check the arrays it reads are consistent.
function _check_synapse_storage(syn, key)
    nsyn = length(syn.W)
    (length(syn.I) == nsyn && last(syn.colptr) == nsyn + 1) ||
        throw(ArgumentError("synapse $key: inconsistent CSC arrays"))

    bad = count(!isfinite, syn.W)
    bad == 0 || throw(ArgumentError("synapse $key: $bad weights are NaN or infinite and cannot be exported"))

    # An edge population without edges builds no synapse: the model would not re-import with
    # the same components.
    nsyn > 0 || throw(ArgumentError(
        "synapse $key has no connections and cannot be exported: remove it from the model"))

    receptor = string(syn.targets[:sym])
    occursin(_EXPORT_RECEPTOR, receptor) ||
        throw(ArgumentError("synapse $key: receptor $(repr(receptor)) cannot be written"))

    param = syn.param
    if param isa SNNModels.SpikingSynapseDelayParameter
        length(param.delaytime) in (1, nsyn) || throw(ArgumentError(
            "synapse $key: $(length(param.delaytime)) delays for $nsyn synapses"))
        all(d -> isfinite(d) && d >= 0, param.delaytime) ||
            throw(ArgumentError("synapse $key: negative or non-finite delay"))
    elseif !(param isa SNNModels.SpikingSynapseParameter)
        throw(ArgumentError("synapse $key: parameter type $(nameof(typeof(param))) cannot be exported"))
    end
    return nothing
end

# Model key of the population whose `id` is `id` (synapse and stimulus targets).
function _population_key(key_of_id::Dict{String,String}, id, what)
    key = id isa AbstractString ? get(key_of_id, String(id), nothing) : nothing
    key === nothing &&
        throw(ArgumentError("$what connects a population that is not in the model"))
    return key
end

# ---------------------------------------------------------------------------------------
# Stimuli
# ---------------------------------------------------------------------------------------

const _STIMULUS_ERROR = "SNNSonata Tier 1 exports spike-time inputs onto Identity " *
                        "populations (SpikeTimeStimulusIdentity); other inputs are Tier 2"

function _inspect_inputs(stims, key_of_id::Dict{String,String}, populations::Dict)
    plan = Pair{String,Any}[]
    driven = Dict{String,String}()     # Identity key => stimulus key
    for key in _sorted_keys(stims)
        _check_export_key(key, "stimulus")
        stim = stims[Symbol(key)]
        stim isa SpikeTimeStimulus || throw(ArgumentError(
            "stimulus $key of type $(nameof(typeof(stim))) cannot be exported: $_STIMULUS_ERROR"))

        target = _population_key(key_of_id, stim.targets[:post], "stimulus $key")
        post = populations[target]
        post isa Identity || throw(ArgumentError(
            "stimulus $key drives population $target of type $(nameof(typeof(post))), " *
            "not an Identity: $_STIMULUS_ERROR"))
        _check_identity_connectivity(stim, post, key)

        # One input file per virtual population: two stimuli cannot share it.
        haskey(driven, target) && throw(ArgumentError(
            "population $target is driven by more than one stimulus ($(driven[target]), $key)"))
        driven[target] = key
        push!(plan, key => (stim, target))
    end
    return plan
end

# Input neuron j drives only neuron j of the Identity, with weight 1, on its input `g`:
# then a spike of input j is exactly a spike of SONATA virtual node j - 1.
function _check_identity_connectivity(stim, post, key)
    n = Int(post.N)
    one_to_one = stim.N == n && stim.colptr == 1:n+1 && stim.I == 1:n && all(isone, stim.W)
    (one_to_one && get(stim.targets, :sym, nothing) === :g) || throw(ArgumentError(
        "stimulus $key: only identity connectivity onto the input g of an Identity can be " *
        "exported (as SpikeTimeStimulusIdentity builds it)"))
    return nothing
end
