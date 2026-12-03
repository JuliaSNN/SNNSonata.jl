# Tests of read_circuit: the three config forms, path resolution, populations and errors.

using HDF5
using JSON
using SNNSonata: _node_attribute, _edge_float_attribute, _edge_string_attribute, _row_of_node_id

@testset "three config forms load the same circuit" begin
    dir = mktempdir()
    sim_path = write_small_circuit(dir)
    write_json(joinpath(dir, "config.json"),
               Dict("network" => "./circuit_config.json", "simulation" => "./simulation_config.json"))

    from_circuit = read_circuit(joinpath(dir, "circuit_config.json"))
    from_simulation = read_circuit(sim_path)
    from_toplevel = read_circuit(joinpath(dir, "config.json"))

    for c in (from_circuit, from_simulation, from_toplevel)
        @test Set(keys(c.nodes)) == Set(["cortex", "input"])
        @test Set(keys(c.edges)) == Set(["cortex_to_cortex", "input_to_cortex"])
        @test c.nodes["cortex"].node_type_id == SMALL_CORTEX_TYPES
        @test c.target_simulator == "NEST"
        # Component dirs are absolute, with the manifest substituted.
        @test c.components["point_neuron_models_dir"] == joinpath(dir, "components", "cell_models")
        @test isabspath(c.components["synaptic_models_dir"])
    end

    # Only the forms with a simulation config carry it, with its paths resolved.
    @test from_circuit.simulation === nothing
    @test isempty(from_circuit.node_sets)
    for c in (from_simulation, from_toplevel)
        @test c.simulation["run"]["dt"] == 0.1
        @test c.simulation["network"] == joinpath(dir, "circuit_config.json")
        @test c.simulation["inputs"]["input_spikes"]["input_file"] ==
              joinpath(dir, "inputs", "input_spikes.h5")
        @test c.simulation["output"]["output_dir"] == joinpath(dir, "output")
        @test haskey(c.node_sets, "excitatory")
    end
    @test occursin("2 node populations", sprint(show, from_simulation))
end

@testset "populations" begin
    dir = mktempdir()
    c = read_circuit(write_small_circuit(dir))
    cortex = c.nodes["cortex"]
    @test cortex.name == "cortex" && cortex.node_id == 0:4
    @test cortex.types[101]["ei"] == "i"
    @test occursin("5 nodes", sprint(show, cortex))

    # Group values win over type values; missing type values are `nothing`.
    @test _node_attribute(cortex, 2, "x") == 2.0
    @test _node_attribute(cortex, 2, "model_template") == "nest:iaf_psc_exp"
    @test _node_attribute(c.nodes["input"], 1, "model_template") === nothing
    @test _node_attribute(cortex, 1, "absent") === nothing

    edges = c.edges["cortex_to_cortex"]
    @test edges.source == "cortex" && edges.target == "cortex"
    @test edges.source_node_id == [e[1] for e in SMALL_CORTEX_EDGES]
    @test _edge_float_attribute(edges, "syn_weight") == [e[3] for e in SMALL_CORTEX_EDGES]
    @test _edge_float_attribute(edges, "absent") === nothing
    @test all(==("static_synapse"), _edge_string_attribute(edges, "model_template"))
    @test occursin("6 edges", sprint(show, edges))

    # Contiguous ids use the fast path; others a Dict.
    @test _row_of_node_id(cortex) === nothing
    dir2 = mktempdir()
    c2 = read_circuit(write_small_circuit(dir2; cortex_node_ids = [10, 20, 30, 40, 50],
                                          cortex_edges = [(10, 20, 1.0, 1.0)],
                                          input_edges = [(0, 30, 1.0, 1.0)]))
    @test _row_of_node_id(c2.nodes["cortex"]) == Dict(10 => 1, 20 => 2, 30 => 3, 40 => 4, 50 => 5)
end

@testset "type-level edge attributes" begin
    dir = mktempdir()
    types = ["edge_type_id population model_template syn_weight delay",
             "1 cortex_to_cortex static_synapse 2.5 NULL",
             "2 input_to_cortex static_synapse 7 1.0"]
    c = read_circuit(write_small_circuit(dir; edge_types = types, with_delays = false))
    # syn_weight is also in group 0 (group wins); delay only in the types table.
    @test _edge_float_attribute(c.edges["input_to_cortex"], "delay") == fill(1.0, 3)
    # NULL for some edges and no value elsewhere: defined for no edge of this population.
    @test _edge_float_attribute(c.edges["cortex_to_cortex"], "delay") === nothing

    bad = ["edge_type_id population delay", "1 cortex_to_cortex abc", "2 input_to_cortex 1"]
    c = read_circuit(write_small_circuit(mktempdir(); edge_types = bad, with_delays = false))
    @test throws_with(() -> _edge_float_attribute(c.edges["cortex_to_cortex"], "delay"), "abc")
end

@testset "disabled edge entries are skipped" begin
    dir = mktempdir()
    write_small_circuit(dir)
    config = JSON.parsefile(joinpath(dir, "circuit_config.json"))
    config["networks"]["edges"][1]["enabled"] = false
    write_json(joinpath(dir, "circuit_config.json"), config)
    c = @test_logs (:info, r"disabled") read_circuit(joinpath(dir, "circuit_config.json"))
    @test isempty(c.edges)
end

@testset "config errors" begin
    @test throws_with(() -> read_circuit(joinpath(mktempdir(), "nope.json")), "nope.json")

    dir = mktempdir()
    path = write_json(joinpath(dir, "other.json"), Dict("hello" => 1))
    @test throws_with(() -> read_circuit(path), "not a SONATA")
    path = write_json(joinpath(dir, "array.json"), [1, 2])
    @test throws_with(() -> read_circuit(path), "JSON object")

    # Undefined manifest variable in a path.
    dir = mktempdir()
    write_small_circuit(dir; extra_circuit = Dict("manifest" => Dict("\$NETWORK_DIR" => "\$NOWHERE/x")))
    @test throws_with(() -> read_circuit(joinpath(dir, "circuit_config.json")), "NOWHERE")
end

@testset "duplicate and unknown populations" begin
    # The same nodes file listed twice gives duplicate population names.
    dir = mktempdir()
    write_small_circuit(dir)
    config = JSON.parsefile(joinpath(dir, "circuit_config.json"))
    push!(config["networks"]["nodes"], config["networks"]["nodes"][1])
    write_json(joinpath(dir, "circuit_config.json"), config)
    @test throws_with(() -> read_circuit(joinpath(dir, "circuit_config.json")), "duplicate")

    # An edge population naming an unknown node population.
    dir = mktempdir()
    write_small_circuit(dir)
    h5open(joinpath(dir, "network", "edges.h5"), "r+") do file
        ds = file["edges/input_to_cortex/source_node_id"]
        delete_attribute(ds, "node_population")
        attributes(ds)["node_population"] = "thalamus"
    end
    @test throws_with(() -> read_circuit(joinpath(dir, "circuit_config.json")), "thalamus")
end

@testset "dataset errors" begin
    # Run `mutate(file)` on a fresh nodes or edges file and expect `pattern` in the error.
    function broken(mutate, which, pattern)
        dir = mktempdir()
        write_small_circuit(dir)
        h5open(mutate, joinpath(dir, "network", which), "r+")
        return throws_with(() -> read_circuit(joinpath(dir, "circuit_config.json")), pattern)
    end

    @test broken(f -> delete_object(f, "nodes/cortex/node_type_id"), "nodes.h5", "node_type_id")
    @test broken(f -> delete_object(f, "edges/input_to_cortex/edge_group_id"), "edges.h5", "edge_group_id")
    @test broken(f -> delete_object(f, "nodes/cortex/0"), "nodes.h5", "group 0")
    @test broken("nodes.h5", "length") do f
        delete_object(f, "nodes/cortex/node_group_index")
        f["nodes/cortex/node_group_index"] = UInt64[0, 1, 2]
    end
    @test broken("nodes.h5", "out of range") do f
        delete_object(f, "nodes/cortex/node_group_index")
        f["nodes/cortex/node_group_index"] = UInt64[0, 1, 2, 3, 9]
    end
    @test broken("nodes.h5", "node_type_id 999") do f
        delete_object(f, "nodes/input/node_type_id")
        f["nodes/input/node_type_id"] = UInt64[200, 200, 999]
    end
    @test broken("edges.h5", "node_population") do f
        delete_attribute(f["edges/input_to_cortex/target_node_id"], "node_population")
    end
    @test broken("edges.h5", "edge_type_id 7") do f
        delete_object(f, "edges/input_to_cortex/edge_type_id")
        f["edges/input_to_cortex/edge_type_id"] = UInt32[2, 2, 7]
    end
    @test broken("nodes.h5", "@library") do f
        create_group(f, "nodes/cortex/0/@library")
    end
    @test broken("nodes.h5", "negative") do f
        delete_object(f, "nodes/input/node_type_id")
        f["nodes/input/node_type_id"] = Int64[200, -1, 200]
    end
    @test broken("nodes.h5", "duplicate node_id") do f
        delete_object(f, "nodes/input/node_id")
        f["nodes/input/node_id"] = UInt64[0, 0, 1]
    end
    @test broken(f -> delete_object(f, "nodes"), "nodes.h5", "/nodes")
end

@testset "optional node_id and skipped datasets" begin
    dir = mktempdir()
    write_small_circuit(dir)
    h5open(joinpath(dir, "network", "nodes.h5"), "r+") do file
        delete_object(file, "nodes/input/node_id")
        file["nodes/cortex/0/orientation"] = rand(3, 5)
        file["nodes/cortex/0/dynamics_params/V_m"] = fill(-70.0, 5)
    end
    c = @test_logs (:info, r"orientation") match_mode = :any read_circuit(joinpath(dir, "circuit_config.json"))
    @test c.nodes["input"].node_id == 0:2
    @test c.nodes["cortex"].groups[0]["dynamics_params/V_m"] == fill(-70.0, 5)
    @test !haskey(c.nodes["cortex"].groups[0], "orientation")
end
