# Point-neuron templates: how a SONATA `model_template` (e.g. `nest:iaf_psc_alpha`) and its
# dynamics parameters become an SNNModels `IF` population.
#
# Inputs:  a `PointNeuronTemplate`, the dynamics parameters of one node type (name => value).
# Outputs: the `IFParameter`, synapse model, `PostSpike`, external current and weight scale
#          used by the builder.
#
# Units need no conversion: NEST and SNNModels both use ms, mV, pA, pF, nS (see the module
# docstring). The templates are approximations, not equivalent models.

# ---------------------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------------------

"""
    PointNeuronTemplate(; synapse, params, defaults = Dict(), fixed = Dict(),
                          weight_scale = (param, dt) -> 1.0)

How one SONATA `model_template` is built as an SNNModels `IF` population.

- `synapse`: SNNModels synapse model type built for the population (e.g. `CurrentSynapse`).
- `params`: SONATA parameter name => `(component, field)`, with `component` one of
  `:neuron` (an `IFParameter` field), `:synapse` (a field of `synapse`), `:spike` (a
  `PostSpike` field) or `:current` (the external current `I`, field ignored).
- `defaults`: values of the source simulator used when a parameter is absent.
- `fixed`: `IFParameter` fields forced by the model (e.g. threshold 1 for `nrn:IntFire1`).
- `weight_scale(param::IFParameter, dt)`: factor applied to `|syn_weight|` of the edges
  that target the population (1 when the SONATA weight already is an SNNModels input).

`default_templates()` returns the built-in table; add or replace entries to support other
models. A template approximates the source model (forward Euler integration, exponential
instead of alpha currents, delays rounded up to the step): no numerical equivalence with
NEST or NEURON is claimed.

# Example
```jldoctest
julia> using SNNModels

julia> t = PointNeuronTemplate(; synapse = CurrentSynapse,
                                 params = Dict("tau_m" => (:neuron, :τm), "C_m" => (:neuron, :C)))
PointNeuronTemplate(CurrentSynapse, 2 parameters)
```
"""
struct PointNeuronTemplate
    synapse::Type
    params::Dict{String,Tuple{Symbol,Symbol}}
    defaults::Dict{String,Float64}
    fixed::Dict{Symbol,Float64}
    weight_scale::Function
end

function PointNeuronTemplate(; synapse::Type, params::AbstractDict,
                             defaults::AbstractDict = Dict{String,Float64}(),
                             fixed::AbstractDict = Dict{Symbol,Float64}(),
                             weight_scale::Function = (param, dt) -> 1.0)
    return PointNeuronTemplate(synapse, Dict{String,Tuple{Symbol,Symbol}}(params),
                               Dict{String,Float64}(defaults), Dict{Symbol,Float64}(fixed),
                               weight_scale)
end

function Base.show(io::IO, t::PointNeuronTemplate)
    print(io, "PointNeuronTemplate($(nameof(t.synapse)), $(length(t.params)) parameters)")
end

# ---------------------------------------------------------------------------------------
# Built-in table
# ---------------------------------------------------------------------------------------
#
# Default values checked on 2026-12-03 against:
#   NEST iaf_psc_exp    https://nest-simulator.readthedocs.io/en/stable/models/iaf_psc_exp.html
#   NEST iaf_psc_alpha  https://nest-simulator.readthedocs.io/en/stable/models/iaf_psc_alpha.html
#   NEST iaf_psc_delta  https://nest-simulator.readthedocs.io/en/stable/models/iaf_psc_delta.html
#   NEURON IntFire1     https://github.com/neuronsimulator/nrn/blob/master/src/nrnoc/intfire1.mod

# Parameters shared by the three NEST iaf_psc models.
const _NEST_IAF_PARAMS = Dict("C_m" => (:neuron, :C), "tau_m" => (:neuron, :τm),
                              "E_L" => (:neuron, :El), "V_th" => (:neuron, :Vt),
                              "V_reset" => (:neuron, :Vr), "t_ref" => (:spike, :τabs),
                              "I_e" => (:current, :I))

const _NEST_IAF_DEFAULTS = Dict("C_m" => 250.0, "tau_m" => 10.0, "E_L" => -70.0, "V_th" => -55.0,
                                "V_reset" => -70.0, "t_ref" => 2.0, "I_e" => 0.0)

# Exponentially decaying current synapses (NEST tau_syn_ex / tau_syn_in).
const _NEST_PSC_SYNAPSE_PARAMS = Dict("tau_syn_ex" => (:synapse, :τe), "tau_syn_in" => (:synapse, :τi))
const _NEST_PSC_SYNAPSE_DEFAULTS = Dict("tau_syn_ex" => 2.0, "tau_syn_in" => 2.0)

# A delta input of w mV must move the membrane by w mV. SNNModels' DeltaSynapse applies a
# weight w' as a current for one step: jump = R w' dt / τm = w' dt / C. Hence w' = w C / dt.
_delta_weight_scale(param, dt) = Float64(param.C) / dt

function _nest_psc_template()
    return PointNeuronTemplate(; synapse = CurrentSynapse,
                               params = merge(_NEST_IAF_PARAMS, _NEST_PSC_SYNAPSE_PARAMS),
                               defaults = merge(_NEST_IAF_DEFAULTS, _NEST_PSC_SYNAPSE_DEFAULTS))
end

"""
    default_templates() -> Dict{String,PointNeuronTemplate}

A fresh copy of the built-in templates, keyed by SONATA `model_template`:

- `nest:iaf_psc_exp`: `IF` with `CurrentSynapse`; NEST weights (pA) are used unchanged.
- `nest:iaf_psc_alpha`: as `iaf_psc_exp`; the alpha current is replaced by an exponential of
  the same time constant and peak (NEST normalises the alpha PSC to a peak equal to the
  weight), so the charge per spike is smaller by a factor e.
- `nest:iaf_psc_delta`: `IF` with `DeltaSynapse`; a weight of w mV gives a jump of w mV.
- `nrn:IntFire1`: `IF` with `DeltaSynapse`, rest and reset 0, threshold 1, `R = 1`; a weight
  w moves the state by w.

# Example
```jldoctest
julia> sort!(collect(keys(default_templates())))
4-element Vector{String}:
 "nest:iaf_psc_alpha"
 "nest:iaf_psc_delta"
 "nest:iaf_psc_exp"
 "nrn:IntFire1"
```
"""
function default_templates()
    return Dict{String,PointNeuronTemplate}(
        "nest:iaf_psc_exp" => _nest_psc_template(),
        "nest:iaf_psc_alpha" => _nest_psc_template(),
        "nest:iaf_psc_delta" => PointNeuronTemplate(; synapse = DeltaSynapse,
                                                    params = _NEST_IAF_PARAMS,
                                                    defaults = _NEST_IAF_DEFAULTS,
                                                    weight_scale = _delta_weight_scale),
        "nrn:IntFire1" => PointNeuronTemplate(; synapse = DeltaSynapse,
                                              params = Dict("tau" => (:neuron, :τm),
                                                            "refrac" => (:spike, :τabs)),
                                              defaults = Dict("tau" => 10.0, "refrac" => 5.0),
                                              fixed = Dict(:El => 0.0, :Vr => 0.0, :Vt => 1.0, :R => 1.0),
                                              weight_scale = _delta_weight_scale))
end

# ---------------------------------------------------------------------------------------
# Applying a template
# ---------------------------------------------------------------------------------------

"""
    _apply_template(template, template_name, params, dt, popname)
        -> (param, synapse, spike, I, weight_scale)

Build the components of an `IF` population from the dynamics parameters `params` of one
node type. Parameters the template does not map are listed in one warning.
"""
function _apply_template(template::PointNeuronTemplate, template_name::AbstractString,
                         params::AbstractDict{String,Float64}, dt::Real, popname::AbstractString)
    unmapped = sort!([name for name in keys(params) if !haskey(template.params, name)])
    isempty(unmapped) ||
        @warn "population $popname, template $template_name: parameters ignored by SNNSonata: " *
              join(unmapped, ", ")

    # File values win over the defaults of the source simulator.
    values = merge(template.defaults, params)
    components = _split_by_component(template, values, template_name)

    # Fixed neuron fields are forced by the model and override everything else.
    neuron = merge(components[:neuron], template.fixed)
    param = IFParameter(; neuron...)
    synapse = template.synapse(; components[:synapse]...)
    spike = PostSpike(; components[:spike]...)
    current = get(components[:current], :I, 0.0)

    @info "population $popname: maps $template_name onto SNNModels IF (an approximation of " *
          "the source model, no numerical equivalence)"
    return (param = param, synapse = synapse, spike = spike, I = current,
            weight_scale = Float64(template.weight_scale(param, dt)))
end

# Sort the parameter values into the four components (keyword dicts per component).
function _split_by_component(template::PointNeuronTemplate, values, template_name)
    components = Dict(c => Dict{Symbol,Float64}() for c in (:neuron, :synapse, :spike, :current))
    for (name, value) in values
        haskey(template.params, name) || continue
        component, field = template.params[name]
        haskey(components, component) ||
            throw(ArgumentError("template $template_name: parameter $name maps to unknown " *
                                "component :$component (use :neuron, :synapse, :spike or :current)"))
        components[component][component == :current ? :I : field] = value
    end
    return components
end
