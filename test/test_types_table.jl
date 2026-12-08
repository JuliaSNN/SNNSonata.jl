# Tests of the SONATA type-table dialect (space separated, "-quoted, "" escape).

using SNNSonata: _split_fields, _read_types_table, _write_types_table, _is_missing_value

# Write `text` to a fresh file and return its path.
function write_text(text)
    path = joinpath(mktempdir(), "types.csv")
    write(path, text)
    return path
end

@testset "tokenizer" begin
    # Runs of spaces and tabs separate fields; leading/trailing blanks are ignored.
    @test _split_fields("  a   b\tc  ", "f", 1) == ["a", "b", "c"]

    # Quoted fields keep their spaces, and "" inside a quoted field is a literal quote.
    @test _split_fields("1 \"hello world\" x", "f", 1) == ["1", "hello world", "x"]
    @test _split_fields("\"say \"\"hi\"\"\" 2", "f", 1) == ["say \"hi\"", "2"]
    @test _split_fields("\"\"", "f", 1) == [""]

    # The BMTK edge-type row with a query expression is five fields.
    @test _split_fields("100 ei=='e' * ExcToExc.json static_synapse", "f", 1) ==
          ["100", "ei=='e'", "*", "ExcToExc.json", "static_synapse"]

    # An unterminated quote names the file and line.
    err = try
        _split_fields("1 \"open", "types.csv", 7)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("types.csv", err.msg) && occursin("line 7", err.msg)
end

@testset "read" begin
    path = write_text("""
        # a comment line
        node_type_id   model_type "model name"

        100 point_neuron "cell A"
        101\tvirtual   NULL
        """)
    header, rows = _read_types_table(path)
    @test header == ["node_type_id", "model_type", "model name"]
    @test rows == [["100", "point_neuron", "cell A"], ["101", "virtual", "NULL"]]

    # A row with a wrong number of fields is reported with its line number.
    bad = write_text("a b\n1 2\n3\n")
    err = try
        _read_types_table(bad)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("line 3", err.msg)

    # An empty file has no header.
    @test_throws ArgumentError _read_types_table(write_text("# only a comment\n"))

    # A missing file is an ArgumentError naming the path.
    @test_throws ArgumentError _read_types_table(joinpath(mktempdir(), "absent.csv"))
end

@testset "write/read round trip" begin
    path = joinpath(mktempdir(), "out.csv")
    header = ["id", "name"]
    rows = [["1", "with space"], ["2", "with \"quote\""], ["3", "tab\there"], ["4", "plain"]]
    _write_types_table(path, header, rows)
    @test _read_types_table(path) == (header, rows)

    # Fields with newlines cannot be represented in the dialect.
    @test_throws ArgumentError _write_types_table(path, header, [["1", "a\nb"]])
end

@testset "missing values" begin
    for s in ("", "NULL", "None", "NONE")
        @test _is_missing_value(s)
    end
    @test !_is_missing_value("0")
    @test !_is_missing_value("null_model")
end
