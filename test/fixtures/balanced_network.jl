# Generator of the balanced network of the round-trip acceptance test (manifesto §6.6.2),
# built with SNNModels directly.
#
#   E: 80 IF neurons, I: 20 IF neurons (default DoubleExpSynapse, Float32);
#   V: 50 Identity relays driven by `st`, 400 random spikes in [0, 500) ms;
#   EE, EI (:ge), IE, II (:gi), VE, VI (:ge): sparse random SpikingSynapses.
#
# Delays exercise the three storage cases of SNNModels: per-synapse (Uniform 1-3 ms, most
# synapses), one common value (II, Dirac 1.5 ms, stored once) and none (VI, no delay_dist).

using SNNModels
using Distributions: Uniform, Dirac
using Random

"""
    balanced_network(; seed = 1234) -> NamedTuple

The SNNModels model of the round-trip test, built after `Random.seed!(seed)`.
"""
function balanced_network(; seed = 1234)
    Random.seed!(seed)

    # Populations. No external current (E.I = 0, exported as the uniform value "I"): the
    # relayed input alone makes the network fire (about 14000 E spikes in 500 ms).
    E = IF(N = 80, name = "E")
    I = IF(N = 20, name = "I")
    E.I .= 0.0f0
    V = Identity(N = 50, name = "V")

    # External input: 400 spikes of random relays at random times.
    times = rand(Float32, 400) .* 500.0f0
    ids = rand(1:50, 400)
    st = SpikeTimeStimulusIdentity(V, :g; param = SpikeTimeParameter(times, ids), name = "st")

    # Recurrent and input synapses.
    delays = Uniform(1.0, 3.0)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = delays, name = "EE")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = delays, name = "EI")
    IE = SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 10.0), delay_dist = delays, name = "IE")
    II = SpikingSynapse(I, I, :gi; conn = (p = 0.2, μ = 10.0), delay_dist = Dirac(1.5), name = "II")
    VE = SpikingSynapse(V, E, :ge; conn = (p = 0.3, μ = 8.0), delay_dist = delays, name = "VE")
    VI = SpikingSynapse(V, I, :ge; conn = (p = 0.3, μ = 8.0), name = "VI")

    return compose(; E, I, V, EE, EI, IE, II, VE, VI, st, name = "balanced", silent = true)
end
