# GLIF point neurons with double-alpha synapses (`nest:glif_psc_double_alpha`).
#
# Inputs:  the parsed dynamics parameters of one node type (the JSON object BMTK passes to
#          `nest.Create`: potentials, ASC arrays and, per receptor port, `tau_syn_fast`,
#          `tau_syn_slow` and `amp_slow`).
# Outputs: a `GlifDoubleAlphaType`: the `GLIFParameter`, the `AlphaCurrentSynapse` with two
#          alpha receptors per NEST port, the relative slow amplitudes and the initial
#          potential.
#
# A NEST port k is the pair of receptors `fast<k>` (time constant `tau_syn_fast[k]`) and
# `slow<k>` (`tau_syn_slow[k]`). A spike of weight w on port k is delivered with weight w to
# `fast<k>` and `amp_slow[k] * w` to `slow<k>` (see `build/glif_synapses.jl`), which gives the
# NEST current w * (alpha(t; fast) + amp_slow * alpha(t; slow)).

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
# Type
# ---------------------------------------------------------------------------------------

# Everything the builder needs for one node type.
struct GlifDoubleAlphaType
    param::GLIFParameter
    synapse::AlphaCurrentSynapse
    amp_slow::Vector{Float64}         # relative amplitude of the slow alpha, one per port
    v_init::Union{Nothing,Float64}    # `V_m` of the dynamics file (mV), if any
end

n_ports(t::GlifDoubleAlphaType) = length(t.amp_slow)

# Receptor names of port `k`.
_fast_receptor(k::Integer) = Symbol(:fast, k)
_slow_receptor(k::Integer) = Symbol(:slow, k)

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
    _glif_double_alpha_type(params, where) -> GlifDoubleAlphaType

Build the neuron parameters and the synapse of one node type from its dynamics parameters
`params` (`String` keys). The model level is chosen by the three NEST flags
(`after_spike_currents`, ...), all false when absent, as in NEST. The receptor arrays must
have equal length and positive entries (NEST `BadProperty` otherwise).
"""
function _glif_double_alpha_type(params::AbstractDict, where::AbstractString)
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

    # Receptors in the order fast1, slow1, fast2, slow2, ...
    ports = length(amp_slow)
    taus = [tau for k in 1:ports for tau in (tau_fast[k], tau_slow[k])]
    names = Tuple(name for k in 1:ports for name in (_fast_receptor(k), _slow_receptor(k)))
    synapse = AlphaCurrentSynapse(; VFT = Vector{_GLIF_FLOAT}, τ = _GLIF_FLOAT.(taus), names = names)

    v_m = get(params, "V_m", nothing)
    v_init = v_m isa Real ? Float64(v_m) : nothing
    return GlifDoubleAlphaType(param, synapse, amp_slow, v_init)
end
