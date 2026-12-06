# Tests of SONATA spike files: write, read back, sorting enum, legacy BMTK layout.

using HDF5
using SNNSonata: _read_sorting

# Class and size of the `sorting` attribute datatype of `/spikes/<pop>`.
function sorting_datatype(path, pop)
    h5open(path) do file
        dtype = HDF5.datatype(attributes(file["spikes/$pop"])["sorting"])
        try
            return HDF5.API.h5t_get_class(dtype), Int(HDF5.API.h5t_get_size(dtype))
        finally
            close(dtype)
        end
    end
end

# Two populations with unsorted spikes and a time tie (ids 3 and 1 both at 2.0 ms).
function example_spikes()
    return Dict(
        "E" => PopulationSpikes([3, 1, 0, 1, 2], [2.0, 2.0, 0.5, 1.0, 3.0]),
        "V" => PopulationSpikes([0, 0], [4.0, 1.5]),
    )
end

@testset "PopulationSpikes" begin
    s = PopulationSpikes([1, 2], [0.1, 0.2])
    @test s.sorting == :none && s.units == "ms"
    @test_throws ArgumentError PopulationSpikes([1], [0.1, 0.2])
    @test_throws ArgumentError PopulationSpikes([1], [0.1], :by_gid, "ms")
    @test_throws ArgumentError PopulationSpikes([-1], [0.1])
    @test occursin("2 spikes", sprint(show, s))
end

@testset "write and read, all sortings" begin
    for sorting in (:none, :by_id, :by_time)
        path = joinpath(mktempdir(), "spikes.h5")
        @test write_spikes(path, example_spikes(); sorting) == path
        back = read_spikes(path)
        @test Set(keys(back)) == Set(["E", "V"])
        E = back["E"]
        @test E.sorting == sorting && E.units == "ms"

        # Expected order: stable sort by time, or by (id, time), or as given.
        if sorting == :by_time
            @test E.node_ids == [0, 1, 3, 1, 2]
            @test E.timestamps == [0.5, 1.0, 2.0, 2.0, 3.0]
        elseif sorting == :by_id
            @test E.node_ids == [0, 1, 1, 2, 3]
            @test E.timestamps == [0.5, 1.0, 2.0, 3.0, 2.0]
        else
            @test E.node_ids == [3, 1, 0, 1, 2]
            @test E.timestamps == [2.0, 2.0, 0.5, 1.0, 3.0]
        end

        # The sorting attribute is a one-byte HDF5 enum whose member name is the sorting.
        class, size = sorting_datatype(path, "E")
        @test class == HDF5.API.H5T_ENUM && size == 1
        h5open(path) do file
            @test _read_sorting(file["spikes/E"]) == sorting
        end
    end
end

@testset "file layout" begin
    path = write_spikes(joinpath(mktempdir(), "s.h5"), example_spikes())
    h5open(path) do file
        @test read(attributes(file)["magic"]) == 0x0A7A
        @test read(attributes(file)["version"]) == UInt32[0, 1]
        @test eltype(file["spikes/E/node_ids"]) == UInt64
        @test eltype(file["spikes/E/timestamps"]) == Float64
        @test read(attributes(file["spikes/E/timestamps"])["units"]) == "ms"
    end

    # Filtering on one population; an absent population is an error.
    @test collect(keys(read_spikes(path; population = "V"))) == ["V"]
    @test_throws ArgumentError read_spikes(path; population = "X")
end

@testset "empty population" begin
    path = write_spikes(joinpath(mktempdir(), "s.h5"),
                        Dict("E" => PopulationSpikes(Int[], Float64[])))
    E = read_spikes(path)["E"]
    @test isempty(E.node_ids) && isempty(E.timestamps)
end

@testset "overwrite protection" begin
    path = write_spikes(joinpath(mktempdir(), "s.h5"), example_spikes())
    bytes = read(path)
    @test_throws ArgumentError write_spikes(path, example_spikes())
    @test read(path) == bytes
    @test write_spikes(path, example_spikes(); overwrite = true) == path
end

@testset "invalid arguments" begin
    dir = mktempdir()
    @test_throws ArgumentError write_spikes(joinpath(dir, "a.h5"), example_spikes(); sorting = :by_gid)
    @test_throws ArgumentError write_spikes(joinpath(dir, "b.h5"),
                                            Dict("a/b" => PopulationSpikes([0], [1.0])))
    @test_throws ArgumentError read_spikes(joinpath(dir, "absent.h5"))

    # `gids` would make the file read back as the legacy BMTK layout.
    @test throws_with(() -> write_spikes(joinpath(dir, "c.h5"), Dict("gids" => PopulationSpikes([0], [1.0]))),
                      "gids")
    # Non-finite times are refused before the file is created.
    for bad in (NaN, Inf, -Inf)
        path = joinpath(dir, "d.h5")
        @test throws_with(() -> write_spikes(path, Dict("E" => PopulationSpikes([0, 1], [1.0, bad]))),
                          "non-finite")
        @test !ispath(path)
    end
end

@testset "legacy BMTK layout" begin
    path = joinpath(mktempdir(), "legacy.h5")
    h5open(path, "w") do file
        group = create_group(file, "spikes")
        group["gids"] = UInt64[0, 0, 2]
        group["timestamps"] = [1.0, 5.0, 2.0]
        attributes(group)["sorting"] = "by_gid"
    end
    s = read_spikes(path; population = "external")["external"]
    @test s.node_ids == [0, 0, 2] && s.timestamps == [1.0, 5.0, 2.0]
    @test s.sorting == :by_id && s.units == "ms"

    # Without a population name the legacy file cannot be attributed.
    err = try
        read_spikes(path)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("population", err.msg)
end

@testset "layouts of real files: BMTK without attributes, NEST unsorted, unknown layout" begin
    dir = mktempdir()
    # Old BMTK layout as written for the background input: gids, no units, no sorting attribute.
    bkg = joinpath(dir, "bkg.h5")
    h5open(bkg, "w") do file
        group = create_group(file, "spikes")
        group["gids"] = Int64[4, 0, 4, 1]
        group["timestamps"] = [30.0, 10.0, 5.0, 20.0]
    end
    s = quiet(() -> read_spikes(bkg; population = "bkg"))["bkg"]
    @test s.node_ids == [4, 0, 4, 1] && s.timestamps == [30.0, 10.0, 5.0, 20.0] && s.sorting == :none
    # SONATA layout of the LGN and NEST files: int64 ids, float64 ms, sorting "none" (unsorted).
    nest = joinpath(dir, "nest.h5")
    h5open(nest, "w") do file
        group = create_group(file, "spikes/v1")
        group["node_ids"] = Int64[7, 2, 7, 0]
        group["timestamps"] = [3.5, 1.0, 0.5, 9.0]
        attributes(group)["sorting"] = "none"
        attributes(group["timestamps"])["units"] = "ms"
    end
    for kw in ((;), (population = "v1",))
        t = read_spikes(nest; kw...)["v1"]
        @test t.node_ids == [7, 2, 7, 0] && t.timestamps == [3.5, 1.0, 0.5, 9.0] && t.sorting == :none
    end
    # Neither layout: a clear error.
    odd = joinpath(dir, "odd.h5")
    h5open(odd, "w") do file
        group = create_group(file, "spikes")
        group["node_ids"] = Int64[1]
        group["timestamps"] = [1.0]
    end
    @test throws_with(() -> read_spikes(odd; population = "x"), "unrecognised spike layout")
end

# Write one population with given units / sorting attribute, bypassing write_spikes.
function handmade_spikes(; units = nothing, sorting = nothing, times = [0.001, 0.002])
    path = joinpath(mktempdir(), "hand.h5")
    h5open(path, "w") do file
        group = create_group(file, "spikes/P")
        group["node_ids"] = UInt64[0, 1]
        group["timestamps"] = times
        units === nothing || (attributes(group["timestamps"])["units"] = units)
        sorting === nothing || (attributes(group)["sorting"] = sorting)
    end
    return path
end

@testset "units" begin
    # Seconds are converted to ms with an info message.
    s = @test_logs (:info, r"seconds") read_spikes(handmade_spikes(units = "s"))["P"]
    @test s.timestamps ≈ [1.0, 2.0]

    # Missing units: assumed ms, with a warning.
    s = @test_logs (:warn, r"units") read_spikes(handmade_spikes())["P"]
    @test s.timestamps == [0.001, 0.002] && s.sorting == :none

    # Any other unit is refused.
    @test_throws ArgumentError read_spikes(handmade_spikes(units = "us"))

    # Non-finite times are refused.
    @test_throws ArgumentError read_spikes(handmade_spikes(units = "ms", times = [NaN, 1.0]))
end

@testset "string sorting attribute" begin
    @test read_spikes(handmade_spikes(units = "ms", sorting = "by_time"))["P"].sorting == :by_time
    @test read_spikes(handmade_spikes(units = "ms", sorting = "by_gid"))["P"].sorting == :by_id
    @test_throws ArgumentError read_spikes(handmade_spikes(units = "ms", sorting = "random"))
end
