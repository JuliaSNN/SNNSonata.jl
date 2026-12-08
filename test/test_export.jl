# Tests of export_network (files, layout, dtypes) and of the spike writers of models.

using SNNModels
using HDF5
using JSON
using SNNSonata: _SNN_TOP_KEYS

# Paths written by export_network for the balanced network, relative to the directory.
const BALANCED_FILES = [
    "circuit_config.json", "simulation_config.json", "node_sets.json",
    joinpath("network", "nodes.h5"), joinpath("network", "node_types.csv"),
    joinpath("network", "edges.h5"), joinpath("network", "edge_types.csv"),
    joinpath("components", "point_neuron_models", "E.json"),
    joinpath("components", "point_neuron_models", "I.json"),
    joinpath("inputs", "V_spikes.h5"),
]

# Every file under `dir` (relative paths), to compare directory listings.
function listing(dir)
    files = String[]
    for (root, _, names) in walkdir(dir), name in names
        push!(files, relpath(joinpath(root, name), dir))
    end
    return sort!(files)
end

# Element type of an HDF5 dataset as a Julia type.
dataset_type(ds) = eltype(ds)

@testset "exported files" begin
    model = balanced_network()
    dir = joinpath(mktempdir(), "out")      # created by export_network
    cfg = export_network(model, dir; duration = 500.0, dt = 0.1)

    @test cfg == joinpath(dir, "simulation_config.json")
    @test listing(dir) == sort(BALANCED_FILES)
    @test isdir(joinpath(dir, "components", "synaptic_models"))
    @test isempty(readdir(joinpath(dir, "components", "synaptic_models")))

    # Simulation config: run block, inputs and node sets of the layout in docs/src/format.md.
    sim = JSON.parsefile(cfg)
    @test sim["manifest"] == Dict("\$BASE_DIR" => ".")
    @test sim["network"] == "\$BASE_DIR/circuit_config.json"
    @test sim["run"] == Dict("tstart" => 0.0, "tstop" => 500.0, "dt" => 0.1)
    @test sim["target_simulator"] == "SNNModels"
    @test sim["node_sets_file"] == "\$BASE_DIR/node_sets.json"
    @test sim["inputs"] == Dict("st" => Dict("input_type" => "spikes", "module" => "sonata",
                                             "input_file" => "\$BASE_DIR/inputs/V_spikes.h5",
                                             "node_set" => "V"))
    @test sim["output"] == Dict("output_dir" => "\$BASE_DIR/output", "spikes_file" => "spikes.h5")

    node_sets = JSON.parsefile(joinpath(dir, "node_sets.json"))
    @test node_sets == Dict(p => Dict("population" => p) for p in ("E", "I", "V"))

    # Circuit config: manifest, components, one nodes and one edges entry.
    circuit = JSON.parsefile(joinpath(dir, "circuit_config.json"))
    @test circuit["manifest"] == Dict("\$NETWORK_DIR" => "./network", "\$COMPONENT_DIR" => "./components")
    @test circuit["components"] == Dict(
        "point_neuron_models_dir" => "\$COMPONENT_DIR/point_neuron_models",
        "synaptic_models_dir" => "\$COMPONENT_DIR/synaptic_models")
    @test circuit["networks"]["nodes"] == [Dict("nodes_file" => "\$NETWORK_DIR/nodes.h5",
                                                "node_types_file" => "\$NETWORK_DIR/node_types.csv")]
    @test circuit["networks"]["edges"] == [Dict("edges_file" => "\$NETWORK_DIR/edges.h5",
                                                "edge_types_file" => "\$NETWORK_DIR/edge_types.csv")]
    @test circuit["target_simulator"] == "SNNModels"

    # The JSON files do not depend on Dict iteration order: a second export is identical.
    again = mktempdir()
    export_network(model, again; duration = 500.0, dt = 0.1)
    for f in ("circuit_config.json", "simulation_config.json", "node_sets.json",
              joinpath("components", "point_neuron_models", "E.json"))
        @test read(joinpath(dir, f), String) == read(joinpath(again, f), String)
    end
end

@testset "nodes and edges HDF5 layout" begin
    model = balanced_network()
    dir = mktempdir()
    export_network(model, dir)

    h5open(joinpath(dir, "network", "nodes.h5")) do f
        @test read_attribute(f, "magic") == 0x0A7A
        @test read_attribute(f, "version") == UInt32[0, 1]
        @test sort(keys(f["nodes"])) == ["E", "I", "V"]
        for (k, (name, n)) in enumerate([("E", 80), ("I", 20), ("V", 50)])
            g = f["nodes/$name"]
            @test dataset_type(g["node_id"]) == UInt64 && read(g["node_id"]) == 0:n-1
            @test dataset_type(g["node_type_id"]) == UInt64 && all(==(100 + k - 1), read(g["node_type_id"]))
            @test dataset_type(g["node_group_id"]) == UInt32 && all(iszero, read(g["node_group_id"]))
            @test dataset_type(g["node_group_index"]) == UInt64 && read(g["node_group_index"]) == 0:n-1
            @test g["0"] isa HDF5.Group && isempty(keys(g["0"]))
        end
    end

    h5open(joinpath(dir, "network", "edges.h5")) do f
        @test read_attribute(f, "magic") == 0x0A7A
        @test sort(keys(f["edges"])) == ["EE", "EI", "IE", "II", "VE", "VI"]
        for (k, name) in enumerate(["EE", "EI", "IE", "II", "VE", "VI"])
            g = f["edges/$name"]
            syn = model.syn[Symbol(name)]
            nedges = length(syn.W)
            @test dataset_type(g["source_node_id"]) == UInt64
            @test dataset_type(g["target_node_id"]) == UInt64
            @test dataset_type(g["edge_type_id"]) == UInt32 && all(==(100 + k - 1), read(g["edge_type_id"]))
            @test dataset_type(g["edge_group_id"]) == UInt16 && all(iszero, read(g["edge_group_id"]))
            @test dataset_type(g["edge_group_index"]) == UInt32 && read(g["edge_group_index"]) == 0:nedges-1
            @test dataset_type(g["0/syn_weight"]) == Float64 && read(g["0/syn_weight"]) == Float64.(syn.W)

            # node_population attributes name the populations of the synapse.
            pre, post = name[1:1], name[2:2]
            @test read_attribute(g["source_node_id"], "node_population") == pre
            @test read_attribute(g["target_node_id"], "node_population") == post

            # Delays only for synapses that have them (VI has none, II one common value).
            if name == "VI"
                @test !haskey(g["0"], "delay")
            else
                @test dataset_type(g["0/delay"]) == Float64
                @test length(read(g["0/delay"])) == nedges
            end
        end
        @test all(==(1.5), read(f["edges/II/0/delay"]))
    end
end

@testset "edges in CSC order" begin
    model = balanced_network()
    dir = mktempdir()
    export_network(model, dir)
    syn = model.syn.EE
    h5open(joinpath(dir, "network", "edges.h5")) do f
        sources = read(f["edges/EE/source_node_id"])
        targets = read(f["edges/EE/target_node_id"])
        delays = read(f["edges/EE/0/delay"])
        # Column j holds the synapses of presynaptic neuron j, rows are postsynaptic.
        columns = [j for j in 1:length(syn.colptr)-1 for _ in syn.colptr[j]:syn.colptr[j+1]-1]
        @test sources == columns .- 1
        @test targets == syn.I .- 1
        @test delays == Float64.(syn.param.delaytime)
        @test issorted(sources)
    end
end

@testset "type tables and dynamics files" begin
    model = balanced_network()
    dir = mktempdir()
    export_network(model, dir)

    header, rows = SNNSonata._read_types_table(joinpath(dir, "network", "node_types.csv"))
    @test header == ["node_type_id", "population", "model_type", "model_template", "dynamics_params"]
    @test rows == [["100", "E", "point_neuron", "snn:IF", "E.json"],
                   ["101", "I", "point_neuron", "snn:IF", "I.json"],
                   ["102", "V", "virtual", "NULL", "NULL"]]

    header, rows = SNNSonata._read_types_table(joinpath(dir, "network", "edge_types.csv"))
    @test header == ["edge_type_id", "population", "model_template", "snn_target"]
    @test rows[1] == ["100", "EE", "snn:SpikingSynapse", "glu"]
    @test rows[3] == ["102", "IE", "snn:SpikingSynapse", "gaba"]
    @test length(rows) == 6

    dynamics = JSON.parsefile(joinpath(dir, "components", "point_neuron_models", "E.json"))
    @test sort(collect(keys(dynamics))) == sort(collect(_SNN_TOP_KEYS))
    @test dynamics["name"] == "E" && dynamics["float_type"] == "Float32"
end

@testset "input spike files" begin
    model = balanced_network()
    dir = mktempdir()
    export_network(model, dir)
    path = joinpath(dir, "inputs", "V_spikes.h5")
    spikes = read_spikes(path)
    @test collect(keys(spikes)) == ["V"]
    @test spikes["V"].node_ids == model.stim.st.param.neurons .- 1
    @test spikes["V"].timestamps == Float64.(model.stim.st.param.spiketimes)
    @test spikes["V"].sorting == :by_time
end

@testset "overwrite protection" begin
    model = balanced_network()
    dir = mktempdir()
    export_network(model, dir)
    before = listing(dir)
    stamps = [mtime(joinpath(dir, f)) for f in before]

    # A second export into the same directory is refused and changes nothing.
    @test throws_with(() -> export_network(model, dir), "overwrite")
    @test listing(dir) == before
    @test [mtime(joinpath(dir, f)) for f in before] == stamps

    # Any single output file blocks the export (nothing else is written).
    fresh = mktempdir()
    mkpath(joinpath(fresh, "network"))
    touch(joinpath(fresh, "network", "edges.h5"))
    @test throws_with(() -> export_network(model, fresh), "edges.h5")
    @test listing(fresh) == [joinpath("network", "edges.h5")]

    # overwrite = true replaces the files; unrelated files are kept.
    touch(joinpath(dir, "notes.txt"))
    @test export_network(model, dir; overwrite = true) == joinpath(dir, "simulation_config.json")
    @test "notes.txt" in listing(dir)

    # A path that is a file is not a directory.
    file = joinpath(mktempdir(), "file")
    touch(file)
    @test throws_with(() -> export_network(model, file), "not a directory")
end

@testset "model without synapses or inputs" begin
    E = IF(N = 4, name = "E")
    model = compose(; E, silent = true)
    dir = mktempdir()
    cfg = export_network(model, dir; target_simulator = "NEST")
    @test !isfile(joinpath(dir, "network", "edges.h5"))
    @test !isfile(joinpath(dir, "network", "edge_types.csv"))
    circuit = JSON.parsefile(joinpath(dir, "circuit_config.json"))
    @test !haskey(circuit["networks"], "edges")
    @test circuit["target_simulator"] == "NEST"
    sim = JSON.parsefile(cfg)
    @test !haskey(sim, "inputs")
    @test isempty(validate_sonata(cfg))

    net = build_network(cfg)
    @test keys(net.model.pop) == (:E,)
    @test isempty(net.model.syn)
end

@testset "spike writers of models and networks" begin
    model = balanced_network()
    monitor!(model.pop, [:fire])
    sim!(model, 100.0; dt = 0.1f0)

    # Plain model: population name = key, node id = index - 1; populations without a
    # :fire record are skipped.
    path = write_spikes(joinpath(mktempdir(), "spikes.h5"), model)
    spikes = read_spikes(path)
    @test sort(collect(keys(spikes))) == ["E", "I", "V"]
    for key in ("E", "I", "V")
        trains = SNNModels.spiketimes(model.pop[Symbol(key)])
        expected = sort!([(i - 1, Float64(t)) for i in eachindex(trains) for t in trains[i]])
        @test sort!(collect(zip(spikes[key].node_ids, spikes[key].timestamps))) == expected
        @test spikes[key].sorting == :by_time
    end
    @test isempty(validate_sonata(path))

    unrecorded = compose(; E = IF(N = 3, name = "E"), silent = true)
    empty_file = write_spikes(joinpath(mktempdir(), "s.h5"), unrecorded)
    @test isempty(read_spikes(empty_file))
    @test isempty(validate_sonata(empty_file))

    # Network: ids come from the node map; split populations are merged per SONATA
    # population (the small circuit splits `cortex` into cortex_100 and cortex_101).
    net = quiet_build(write_small_circuit(mktempdir()))
    monitor!(net.model.pop, [:fire])
    quiet(() -> sim!(net.model, 50.0; dt = 0.1f0))
    path = write_spikes(joinpath(mktempdir(), "net.h5"), net; sorting = :by_id)
    spikes = read_spikes(path)
    @test sort(collect(keys(spikes))) == ["cortex", "input"]
    expected = Tuple{Int,Float64}[]
    for key in (:cortex_100, :cortex_101)
        ids = net.node_map[key][2]
        trains = SNNModels.spiketimes(net.model.pop[key])
        append!(expected, [(ids[i], Float64(t)) for i in eachindex(trains) for t in trains[i]])
    end
    @test collect(zip(spikes["cortex"].node_ids, spikes["cortex"].timestamps)) == sort!(expected)
    @test spikes["cortex"].sorting == :by_id
end
