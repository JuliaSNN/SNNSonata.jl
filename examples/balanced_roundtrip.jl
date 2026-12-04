# Round trip of a balanced E/I network through SONATA files.
#
# Run from the package directory:
#     julia --project=examples -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#     julia --project=examples examples/balanced_roundtrip.jl
#
# Inputs:  none (the network is built here, seeded).
# Outputs: a SONATA directory in a temporary folder, printed spike counts, and
#          `output/spikes.h5` in that folder.
#
# Steps: build an SNNModels network (80 E and 20 I IF neurons, 50 relays replaying 400
# input spikes, six synapses with random delays), export it, validate the files,
# re-import them, simulate both models for 500 ms and compare their spike trains.

using SNNSonata
using SNNModels
using Distributions: Uniform, Dirac
using Random

# ---------------------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------------------

Random.seed!(1234)
E = IF(N = 80, name = "E")
I = IF(N = 20, name = "I")
E.I .= 0.0f0                     # no constant current: the relayed input drives the network
V = Identity(N = 50, name = "V")

# Input: 400 spikes at random times of random relays.
times = rand(Float32, 400) .* 500.0f0
ids = rand(1:50, 400)
st = SpikeTimeStimulusIdentity(V, :g; param = SpikeTimeParameter(times, ids), name = "st")

# Synapses: per-synapse random delays, one constant delay (II) and one without delays (VI).
delays = Uniform(1.0, 3.0)
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = delays, name = "EE")
EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = delays, name = "EI")
IE = SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 10.0), delay_dist = delays, name = "IE")
II = SpikingSynapse(I, I, :gi; conn = (p = 0.2, μ = 10.0), delay_dist = Dirac(1.5), name = "II")
VE = SpikingSynapse(V, E, :ge; conn = (p = 0.3, μ = 8.0), delay_dist = delays, name = "VE")
VI = SpikingSynapse(V, I, :ge; conn = (p = 0.3, μ = 8.0), name = "VI")
model = compose(; E, I, V, EE, EI, IE, II, VE, VI, st, name = "balanced", silent = true)

# ---------------------------------------------------------------------------------------
# Export, validate, re-import
# ---------------------------------------------------------------------------------------

dir = mktempdir()
cfg = export_network(model, dir; duration = 500.0, dt = 0.1)
problems = validate_sonata(cfg)
isempty(problems) || error("exported files are invalid:\n" * join(problems, "\n"))

net = build_network(cfg)
model2 = net.model
println("exported to ", dir, "; re-imported as ", net)

# ---------------------------------------------------------------------------------------
# Simulate both models
# ---------------------------------------------------------------------------------------

# Initial membrane potentials are random and not part of SONATA: copy them so that both
# models start from the same state, then use the same random seed for both runs.
for key in (:E, :I)
    model2.pop[key].v .= model.pop[key].v
end
monitor!(model.pop, [:fire])
monitor!(model2.pop, [:fire])
Random.seed!(1)
sim!(model, 500.0; dt = 0.1f0)
Random.seed!(1)
sim!(model2, 500.0; dt = 0.1f0)

for key in keys(model.pop)
    original = SNNModels.spiketimes(model.pop[key])
    reimported = SNNModels.spiketimes(model2.pop[key])
    original == reimported || error("population $key: spike trains differ")
    println(rpad(key, 3), sum(length, original), " spikes, identical after the round trip")
end

# ---------------------------------------------------------------------------------------
# Spike file
# ---------------------------------------------------------------------------------------

mkpath(joinpath(dir, "output"))
path = write_spikes(joinpath(dir, "output", "spikes.h5"), net)
println("spike file ", path, ": ", read_spikes(path)["E"])
