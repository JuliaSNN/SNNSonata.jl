# GLIF point neurons with double-alpha synapses (`nest:glif_psc_double_alpha`).
#
# Inputs:  the parsed dynamics parameters of the node types of one class (the JSON object BMTK
#          passes to `nest.Create`: potentials, ASC arrays and, per receptor port,
#          `tau_syn_fast`, `tau_syn_slow` and `amp_slow`).
# Outputs: a `GlifClass`: one `GLIFParameter` table (a row per node type) with the row of
#          every neuron (`Indexed` parameters), and one `DoubleAlphaCurrentSynapse` with one
#          port per NEST `receptor_type`.
#
# A class is a set of node types that share the port kinetics (tau_syn_fast, tau_syn_slow,
# amp_slow) and the model level; their neuron parameters (V_th, g, E_L, C_m, t_ref, ASC) may
# differ and become table rows. A NEST connection on port k with weight w is one synapse of
# a multi-receptor `SpikingSynapse` with receptor index k and weight w (see
# `build/glif_synapses.jl`); the port gives the NEST current
# w * (alpha(t; fast) + amp_slow * alpha(t; slow)).

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

"SONATA `model_template` handled by the GLIF double-alpha builder."
const GLIF_DOUBLE_ALPHA_TEMPLATE = "nest:glif_psc_double_alpha"

# NEST defaults of the receptor arrays (one port).
const _GLIF_DEFAULT_TAU_FAST = [2.0]
const _GLIF_DEFAULT_TAU_SLOW = [6.0]
const _GLIF_DEFAULT_AMP_SLOW = [0.3]

# Precision of the GLIF populations built by the importer.
const _GLIF_FLOAT = Float32

# ---------------------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------------------

# One node type: its neuron parameters and its port kinetics.
struct GlifTypeSpec
    param::GLIFParameter
    tau_fast::Vector{Float64}         # one per port
    tau_slow::Vector{Float64}
    amp_slow::Vector{Float64}
    v_init::Union{Nothing,Float64}    # `V_m` of the dynamics file (mV), if any
end

n_ports(t::GlifTypeSpec) = length(t.amp_slow)

# One class: the merged node types, as the arguments of `GLIF` and its synapse.
struct GlifClass
    param::GLIFParameter              # `Indexed` over the table of types (scalar when all equal)
    synapse::DoubleAlphaCurrentSynapse
    n_ports::Int
    n_sets::Int                       # rows of the parameter table (one per node type)
    kinetics::NamedTuple              # (tau_fast, tau_slow, amp_slow), vectors of n_ports
    v_init::Vector{Union{Nothing,Float64}}   # per row of the table
end

# ---------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------

# A JSON number or array of numbers as Vector{Float64}.
function _number_vector(value, name::AbstractString, where)
    items = value isa AbstractVector ? value : [value]
    all(x -> x isa Real && !(x isa Bool), items) ||
        throw(ArgumentError("$where: $name must be a number or an array of numbers, got $(repr(value))"))
    result = Float64.(items)
    all(isfinite, result) || throw(ArgumentError("$where: $name is not finite"))
    return result
end

"""
    nest_refractory_steps(t_ref_ms, dt_ms) -> Int

Refractory steps of NEST `glif_psc_double_alpha` (3.6: `Time(Time::ms(t_ref)).get_steps()`): `t_ref` becomes an integer
number of 1 us tics, `floor(t_ref * 1000 + 0.5)` (`Time::ms`, `nest_time.h:307`), and the steps are the tics divided by
the tics of a step, rounded up (`get_steps`, `nest_time.h:521`). The tic arithmetic is integer, so a `t_ref/dt` of
8.0000001 or 7.9999999 gives 8.
"""
function nest_refractory_steps(t_ref_ms::Real, dt_ms::Real)
    tics = floor(Int, t_ref_ms * 1000 + 0.5)
    per_step = max(1, floor(Int, dt_ms * 1000 + 0.5))
    return cld(tics, per_step)
end

"""
    nest_refractory_ms(t_ref_ms, dt_ms) -> Float64

`t_ref` moved to `nest_refractory_steps(t_ref, dt) * dt`: SNNModels counts `round(Int, t_ref / dt)` refractory steps,
which for this value is exactly the NEST count (the quotient is within float error of an integer, far from a half).
"""
nest_refractory_ms(t_ref_ms::Real, dt_ms::Real) = nest_refractory_steps(t_ref_ms, dt_ms) * Float64(dt_ms)

"""
    _glif_type_spec(params, where; refractory = :round, dt = 0.0) -> GlifTypeSpec

Parse the dynamics parameters `params` (`String` keys) of one node type. The model level is
chosen by the three NEST flags (`after_spike_currents`, ...), all false when absent, as in
NEST. The receptor arrays must have equal length and positive entries (NEST `BadProperty`
otherwise).
"""
function _glif_type_spec(params::AbstractDict, where::AbstractString; refractory::Symbol = :round, dt::Real = 0.0)
    if refractory === :ceil
        t_ref = get(params, "t_ref", 3.75)                                  # NEST default
        t_ref isa Real && (params = merge(Dict{String,Any}(params), Dict{String,Any}("t_ref" => nest_refractory_ms(t_ref, dt))))
    end
    tau_fast = _number_vector(get(params, "tau_syn_fast", _GLIF_DEFAULT_TAU_FAST), "tau_syn_fast", where)
    tau_slow = _number_vector(get(params, "tau_syn_slow", _GLIF_DEFAULT_TAU_SLOW), "tau_syn_slow", where)
    amp_slow = _number_vector(get(params, "amp_slow", _GLIF_DEFAULT_AMP_SLOW), "amp_slow", where)
    length(tau_fast) == length(tau_slow) == length(amp_slow) ||
        throw(ArgumentError("$where: tau_syn_fast, tau_syn_slow and amp_slow must have the same " *
                            "length (got $(length(tau_fast)), $(length(tau_slow)), $(length(amp_slow)))"))
    all(>(0), tau_fast) && all(>(0), tau_slow) ||
        throw(ArgumentError("$where: all synaptic time constants must be strictly positive"))
    all(>(0), amp_slow) ||
        throw(ArgumentError("$where: all slow synaptic amplitudes must be strictly positive"))

    param = try
        glif_parameter_from_nest(params; FT = _GLIF_FLOAT)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("$where: $(err.msg)"))
    end
    v_m = get(params, "V_m", nothing)
    return GlifTypeSpec(param, tau_fast, tau_slow, amp_slow, v_m isa Real ? Float64(v_m) : nothing)
end

# Level flags and number of after-spike currents: what the sets of one table must share.
_glif_shape(t::GlifTypeSpec) = (t.param.spike_dependent_threshold, t.param.after_spike_currents,
                                t.param.adapting_threshold, length(t.param.asc_k))

"""
    _glif_class(specs, labels, index, polarity, where) -> GlifClass

Merge the node types `specs` (labelled by `labels`, for messages) into one class; neuron `i`
has the parameter set `specs[index[i]]`. Refuses
(ArgumentError) when two types differ in port kinetics, number of ports, model level flags or
number of after-spike currents: such types cannot share one `DoubleAlphaCurrentSynapse` or one
parameter table. `polarity` is the per-port `:exc`/`:inh` vector (or `nothing`).
"""
function _glif_class(specs::Vector{GlifTypeSpec}, labels::Vector{String}, index::Vector{Int}, polarity,
                     where::AbstractString)
    first_spec = first(specs)
    for (spec, label) in zip(specs, labels)
        for field in (:tau_fast, :tau_slow, :amp_slow)
            getfield(spec, field) == getfield(first_spec, field) || throw(ArgumentError(
                "$where: node types $(first(labels)) and $label have different $field " *
                "($(getfield(first_spec, field)) vs $(getfield(spec, field))): they cannot be merged " *
                "into one class (one receptor kinetics per class)"))
        end
        _glif_shape(spec) == _glif_shape(first_spec) || throw(ArgumentError(
            "$where: node types $(first(labels)) and $label have different model level flags or " *
            "numbers of after-spike currents: they cannot be merged into one class"))
    end
    ports = n_ports(first_spec)
    synapse = DoubleAlphaCurrentSynapse(; VFT = Vector{_GLIF_FLOAT}, τ_fast = first_spec.tau_fast,
                                        τ_slow = first_spec.tau_slow, amp_slow = first_spec.amp_slow,
                                        polarity = polarity)
    param = GLIFParameter([spec.param for spec in specs], index)
    kinetics = (tau_fast = first_spec.tau_fast, tau_slow = first_spec.tau_slow, amp_slow = first_spec.amp_slow)
    return GlifClass(param, synapse, ports, length(specs), kinetics, [spec.v_init for spec in specs])
end
