# Data of the files that must reach the model, or be refused: nothing is lost without a message.
# The expected values are written by hand from the default small circuit.

using SNNModels
using HDF5
using JSON

# Neurons (0-based SONATA ids) and times of the only stimulus of a network.
delivered(net) = (net.model.stim[1].param.neurons .- 1, net.model.stim[1].param.spiketimes)

function edit_json(edit!, path)
    content = JSON.parsefile(path)
    edit!(content)
    write_json(path, content)
end

@testset "a node set selects nodes inside the virtual population" begin
    # the input file has the spikes of the nodes [0, 1, 2, 0] at [5, 10, 15, 20] ms
    function with_node_set(rule)
        dir = mktempdir()
        config = write_small_circuit(dir)
        edit_json(sets -> sets["input_nodes"] = rule, joinpath(dir, "node_sets.json"))
        return delivered(quiet_build(config))
    end
    @test with_node_set(Dict("population" => "input")) == ([0, 1, 2, 0], [5, 10, 15, 20])
    @test with_node_set(Dict("population" => "input", "node_id" => [0])) == ([0, 0], [5, 20])
    @test with_node_set(Dict("population" => "input", "node_id" => [2, 1])) == ([1, 2], [10, 15])

    # two inputs on different nodes of one population
    dir = mktempdir()
    entry(set) = Dict("input_type" => "spikes", "module" => "sonata", "node_set" => set,
                      "input_file" => "\$BASE_DIR/inputs/input_spikes.h5")
    config = write_small_circuit(dir; inputs = Dict("first" => entry("node0"), "second" => entry("node1")))
    edit_json(joinpath(dir, "node_sets.json")) do sets
        sets["node0"] = Dict("population" => "input", "node_id" => [0])
        sets["node1"] = Dict("population" => "input", "node_id" => [1])
    end
    @test delivered(quiet_build(config)) == ([0, 1, 0], [5, 10, 20])

    # a spike of a node that does not exist is an error, also with a selection
    dir = mktempdir()
    config = write_small_circuit(dir; input_spikes = ([0, 9], [5.0, 10.0]))
    edit_json(sets -> sets["input_nodes"] = Dict("population" => "input", "node_id" => [0]), joinpath(dir, "node_sets.json"))
    @test throws_with(() -> quiet_build(config), "node id 9")
end

@testset "nsyns multiplies the weight of IF targets" begin
    # weights of input_to_cortex, sorted; the file has 10, 10 and 12
    input_weights(config; kwargs...) = begin
        net = quiet_build(config; kwargs...)
        sort(reduce(vcat, [Float64.(s.W) for (key, s) in pairs(net.model.syn) if occursin("input", string(key))]))
    end
    function with_nsyns(values)
        dir = mktempdir()
        config = write_small_circuit(dir)
        h5open(f -> (f["edges/input_to_cortex/0"]["nsyns"] = values), joinpath(dir, "network", "edges.h5"), "r+")
        return config
    end
    @test input_weights(with_nsyns([1, 1, 1])) == [10, 10, 12]
    @test input_weights(with_nsyns([1, 2, 3])) == [10, 20, 36]

    # as a column of the edge types
    config = write_small_circuit(mktempdir(); edge_types = ["edge_type_id population model_template nsyns",
        "1 cortex_to_cortex static_synapse NULL", "2 input_to_cortex static_synapse 4"])
    @test input_weights(config) == [40, 40, 48]

    # weight functions: the built-in ones multiply, the others are named in a warning, mapped ones are used
    function with_function(name)
        dir = mktempdir()
        config = write_small_circuit(dir; edge_types = ["edge_type_id population model_template nsyns weight_function",
            "1 cortex_to_cortex static_synapse 1 NULL", "2 input_to_cortex static_synapse 4 $name"])
        return config
    end
    @test input_weights(with_function("wmax")) == [40, 40, 48]
    @test_logs (:warn, r"my_function") match_mode = :any build_network(with_function("my_function"))
    @test input_weights(with_function("my_function"); weight_functions = Dict("my_function" => :syn_weight_nsyns)) == [40, 40, 48]
    @test throws_with(() -> quiet_build(with_function("my_function"); weight_functions = Dict("my_function" => :syn_weight)), "nsyns")
end

@testset "edge population without edges" begin
    net = quiet_build(write_small_circuit(mktempdir(); cortex_edges = NTuple{4,Float64}[]))
    @test !any(occursin("cortex_to_cortex", string(key)) for key in keys(net.model.syn))
    @test sum(length(s.W) for s in net.model.syn) == 3
    @test_logs (:info, r"cortex_to_cortex has no edges") match_mode = :any build_network(
        write_small_circuit(mktempdir(); cortex_edges = NTuple{4,Float64}[]))
end

@testset "numbers of the simulation config" begin
    run(dt) = write_small_circuit(mktempdir(); extra_simulation = Dict{String,Any}("run" => Dict("tstop" => 100.0, "dt" => dt)))
    @test quiet_build(run(0.05)).dt == 0.05
    @test throws_with(() -> quiet_build(run("0.05")), "run.dt")
    @test quiet_build(run("0.05"); dt = 0.1).dt == 0.1          # the keyword wins
    config = write_small_circuit(mktempdir(); extra_simulation = Dict{String,Any}("run" => Dict("tstop" => "100")))
    @test throws_with(() -> quiet_build(config), "run.tstop")
    config = write_small_circuit(mktempdir(); extra_simulation = Dict{String,Any}("conditions" => Dict("v_init" => "-60")))
    @test throws_with(() -> quiet_build(config), "conditions.v_init")
end

@testset "non-finite weights are not exported" begin
    for value in (NaN, Inf)
        E = IF(N = 3, name = "E")
        EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
        EE.W[2] = value
        dir = joinpath(mktempdir(), "export")
        @test throws_with(() -> export_network(compose(; E, EE, silent = true), dir), "synapse EE")
        @test !ispath(dir)
    end
end
