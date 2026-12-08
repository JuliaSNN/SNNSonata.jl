# Plain-Julia emulator of the NEST `iaf_psc_delta` scheduling, used only as a diagnostic.
#
# Purpose: separate "SNNModels IF differs from NEST" from "the two simulators diverge anyway
#          on a recurrent network". The emulator does NOT run NEST: it re-implements, from
#          the NEST documentation and from the update order of the model, the exact
#          propagator, the refractory clamp, discarded refractory input and integer-step
#          delays. If it reproduces the shipped NEST spikes, the conventions are right and
#          the remaining differences of SNNModels are the model approximations; if not, the
#          emulator is wrong or the reference differs in a way not modelled here.
#
# Inputs:  a `SonataCircuit` (edges, node ids), `dt`, `tstop`, the spikes of the virtual
#          population (node ids and times in ms), and scheduling options (input rounding,
#          extra whole steps of latency on the input path and on the recurrent path).
# Outputs: spike trains of the cortex nodes (`Vector{Vector{Float64}}`, times in ms, stamped
#          at the end of the step of the spike as NEST does).
#
# Defaults hard-coded (NEST iaf_psc_delta, `{}` dynamics_params): C_m 250 pF (not needed
# for delta weights in mV), tau_m 10 ms, E_L = V_reset = -70 mV, V_th -55 mV, t_ref 2 ms,
# I_e 0, V_m(0) = E_L, spikes arriving in the refractory period are discarded.

using SNNSonata

# ---------------------------------------------------------------------------------------
# Connectivity from the circuit
# ---------------------------------------------------------------------------------------

# Edges of one edge population as (source index, target index, weight mV, delay ms), with
# 1-based indices equal to node id + 1 (both node populations have contiguous ids).
function edge_list(circuit, edge_population::AbstractString)
    pop = circuit.edges[edge_population]
    weights = SNNSonata._edge_float_attribute(pop, "syn_weight")
    delays = SNNSonata._edge_float_attribute(pop, "delay")
    return (pop.source_node_id .+ 1, pop.target_node_id .+ 1, weights, delays)
end

# Outgoing synapses of every source node: vector (per source) of (target, weight, delay steps).
function outgoing_synapses(sources, targets, weights, delays, nsources::Int, dt::Real)
    out = [Tuple{Int,Float64,Int}[] for _ in 1:nsources]
    for e in eachindex(sources)
        push!(out[sources[e]], (targets[e], weights[e], round(Int, delays[e] / dt)))
    end
    return out
end

# ---------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------

"""
    emulate_iaf_psc_delta(circuit, input_ids, input_times; dt, tstop,
                          input_rounding = :ceil, input_lag = 0, recurrent_lag = 0,
                          leak_scheme = :exact, precision = Float64) -> Vector{Vector{Float64}}

`input_rounding` (`:ceil` or `:round`) is how an input spike time becomes a grid step;
`input_lag` and `recurrent_lag` add whole steps to the delays of the virtual-to-cortex and
of the cortex-to-cortex synapses (to test delivery conventions). With both 0 and `:ceil`
the emulator follows the NEST convention: a spike stamped at step s with delay d changes V
in the update of step s + d.
`precision` is the float type of V and of the accumulated input (Float32 as SNNModels).
`leak_scheme = :euler` replaces the exact decay factor by 1 - dt / tau_m (as SNNModels `IF`).
"""
function emulate_iaf_psc_delta(circuit, input_ids, input_times; dt::Real, tstop::Real,
                               input_rounding::Symbol = :ceil, input_lag::Int = 0,
                               recurrent_lag::Int = 0, leak_scheme::Symbol = :exact,
                               precision::Type{<:AbstractFloat} = Float64)
    tau_m, v_th, refractory_steps = 10.0, 15.0, round(Int, 2.0 / dt)   # V relative to E_L
    # Exact propagator (NEST) or the forward-Euler factor of SNNModels `IF`.
    decay = precision(leak_scheme == :exact ? exp(-dt / tau_m) : 1 - dt / tau_m)
    v_th = precision(v_th)
    nsteps = round(Int, tstop / dt)
    ncortex, nthalamus = 120, 100

    cortex = outgoing_synapses(edge_list(circuit, "cortex_to_cortex")..., ncortex, dt)
    thalamus = outgoing_synapses(edge_list(circuit, "thalamus_to_cortex")..., nthalamus, dt)

    # Input ring: a plain matrix long enough for the largest delay, indexed by step.
    maxlag = maximum(d for out in (cortex, thalamus) for list in out for (_, _, d) in list) + max(input_lag, recurrent_lag)
    pending = zeros(precision, nsteps + maxlag + 2, ncortex)

    # Virtual spikes: grid step of the NEST spike stamp, then one entry per outgoing synapse.
    for (id, t) in zip(input_ids, input_times)
        step = input_rounding == :ceil ? ceil(Int, t / dt - 1e-9) : round(Int, t / dt)
        step = max(step, 1)
        for (target, weight, delay) in thalamus[id + 1]
            pending[step + delay + input_lag, target] += precision(weight)
        end
    end

    v = zeros(precision, ncortex)
    refractory = zeros(Int, ncortex)
    trains = [Float64[] for _ in 1:ncortex]
    for step in 1:nsteps, j in 1:ncortex
        if refractory[j] == 0
            v[j] = decay * v[j] + pending[step, j]
            if v[j] >= v_th
                push!(trains[j], step * dt)
                v[j], refractory[j] = zero(precision), refractory_steps
                for (target, weight, delay) in cortex[j]
                    pending[step + delay + recurrent_lag, target] += precision(weight)
                end
            end
        else
            refractory[j] -= 1          # input of this step is discarded
        end
    end
    return trains
end
