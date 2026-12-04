# Round-trip acceptance test: a JuliaSNN balanced network exported to SONATA,
# validated, re-imported and simulated gives the same structure and the same spikes.

using SNNModels
using Random

# Equality of every field of two parameter structs (types included).
same_struct(a, b) = typeof(a) == typeof(b) &&
                    all(getfield(a, f) == getfield(b, f) for f in fieldnames(typeof(a)))

# (source, target) SONATA ids of the synapses of `syn`, in CSC order.
function csc_edges(syn)
    sources = Int[]
    targets = Int[]
    for j in 1:length(syn.colptr)-1, s in syn.colptr[j]:syn.colptr[j+1]-1
        push!(sources, j - 1)
        push!(targets, syn.I[s] - 1)
    end
    return sources, targets
end

model = balanced_network()
dir = mktempdir()

@testset "export and validate" begin
    global cfg = export_network(model, dir; duration = 500.0, dt = 0.1)
    @test isempty(validate_sonata(cfg))
    @test isempty(validate_sonata(joinpath(dir, "inputs", "V_spikes.h5")))
end

net = build_network(cfg)
m2 = net.model

@testset "SONATA level: counts, ids" begin
    circuit = read_circuit(cfg)
    @test Dict(k => length(p.node_id) for (k, p) in circuit.nodes) ==
          Dict("E" => 80, "I" => 20, "V" => 50)
    for key in keys(model.syn)
        edges = circuit.edges[String(key)]
        sources, targets = csc_edges(model.syn[key])
        @test length(edges.source_node_id) == length(model.syn[key].W)
        @test edges.source_node_id == sources
        @test edges.target_node_id == targets
    end
    @test net.dt == 0.1
    @test net.tstop == 500.0
end

@testset "populations" begin
    @test keys(m2.pop) == keys(model.pop)
    for key in keys(model.pop)
        a, b = model.pop[key], m2.pop[key]
        @test typeof(a) == typeof(b)
        @test a.N == b.N
        @test a.name == b.name
        if a isa IF
            @test same_struct(a.param, b.param)
            @test same_struct(a.synapse, b.synapse)
            @test same_struct(a.spike, b.spike)
            @test a.I == b.I
        end
    end
    @test net.node_map[:E] == ("E", collect(0:79))
end

@testset "synapses" begin
    @test keys(m2.syn) == keys(model.syn)
    for key in keys(model.syn)
        a, b = model.syn[key], m2.syn[key]
        @test a.colptr == b.colptr
        @test a.I == b.I
        @test a.W == b.W
        @test a.targets[:sym] == b.targets[:sym]
        @test typeof(a.param) == typeof(b.param)
        if a.param isa SNNModels.SpikingSynapseDelayParameter
            @test a.param.delaytime == b.param.delaytime
        end
    end
    # The common delay of II is stored once; VI has no delay parameter.
    @test length(m2.syn.II.param.delaytime) == 1
    @test m2.syn.VI.param isa SNNModels.SpikingSynapseParameter
    @test length(m2.syn.EE.param.delaytime) == length(m2.syn.EE.W) > 1
end

@testset "stimulus" begin
    @test keys(m2.stim) == keys(model.stim)
    a, b = model.stim.st, m2.stim.st
    @test a.param.spiketimes == b.param.spiketimes
    @test a.param.neurons == b.param.neurons
end

@testset "simulation: equal spike trains" begin
    # Initial potentials are random at construction and not exported (SONATA Tier 1 has no per-node state field): copy them.
    for key in keys(model.pop)
        model.pop[key] isa IF && (m2.pop[key].v .= model.pop[key].v)
    end
    monitor!(model.pop, [:fire])
    monitor!(m2.pop, [:fire])
    Random.seed!(1)
    sim!(model, 500.0; dt = 0.1f0)
    Random.seed!(1)
    sim!(m2, 500.0; dt = 0.1f0)

    for key in keys(model.pop)
        @test SNNModels.spiketimes(model.pop[key]) == SNNModels.spiketimes(m2.pop[key])
    end
    # Not vacuous: the excitatory population fires.
    global e_spikes = sum(length, SNNModels.spiketimes(model.pop.E))
    @test e_spikes > 0
    @test sum(length, SNNModels.spiketimes(model.pop.I)) > 0
    @test sum(length, SNNModels.spiketimes(model.pop.V)) > 0
end

@testset "recorded spikes written and read back" begin
    mkpath(joinpath(dir, "output"))
    path = write_spikes(joinpath(dir, "output", "spikes.h5"), model)
    spikes = read_spikes(path)
    for key in keys(model.pop)
        trains = SNNModels.spiketimes(model.pop[key])
        expected = sort!([(i - 1, Float64(t)) for i in eachindex(trains) for t in trains[i]])
        s = spikes[String(key)]
        @test sort!(collect(zip(s.node_ids, s.timestamps))) == expected
    end
    @test isempty(validate_sonata(path))
end
