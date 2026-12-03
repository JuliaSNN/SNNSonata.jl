# Node and edge type tables in the SONATA CSV dialect.
#
# Inputs:  a type-table path (reading) or a header and rows of strings (writing).
# Outputs: the header and rows as `String`s; `Dict` views keyed by type id.
#
# Dialect (SONATA spec, "CSV files"): ASCII, one row per line, fields separated by one or
# more spaces (tabs accepted), a field containing spaces is quoted with `"` and a `"` inside
# a quoted field is doubled. Every value is kept as a `String` and parsed where it is used,
# so a bad value is reported with its file, row and column.

# ---------------------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------------------

_is_blank(c::Char) = c == ' ' || c == '\t'

"""
    _split_fields(line, file, lineno) -> Vector{String}

Split one line of a type table into fields. `file` and `lineno` only label errors.
"""
function _split_fields(line::AbstractString, file::AbstractString, lineno::Integer)
    chars = collect(Char, line)
    fields = String[]
    i = 1
    while true
        # Skip the separator run before the next field.
        while i <= length(chars) && _is_blank(chars[i])
            i += 1
        end
        i > length(chars) && return fields

        if chars[i] == '"'
            field, i = _quoted_field(chars, i, file, lineno)
        else
            start = i
            while i <= length(chars) && !_is_blank(chars[i])
                i += 1
            end
            field = String(chars[start:i-1])
        end
        push!(fields, field)
    end
end

# Read a quoted field starting at the opening quote `chars[i]`; return the field and the
# index after the closing quote. `""` inside the field stands for one `"`.
function _quoted_field(chars::Vector{Char}, i::Int, file, lineno)
    buffer = IOBuffer()
    i += 1
    while i <= length(chars)
        if chars[i] != '"'
            print(buffer, chars[i])
            i += 1
        elseif i < length(chars) && chars[i+1] == '"'
            print(buffer, '"')
            i += 2
        else
            return String(take!(buffer)), i + 1
        end
    end
    throw(ArgumentError("$file, line $lineno: unterminated quoted field"))
end

"""
    _is_missing_value(s) -> Bool

SONATA spellings of a missing value in a type table.
"""
_is_missing_value(s::AbstractString) = s in ("", "NULL", "None", "NONE")

# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------

# Parse a table; also return the line number of every row, used by error messages
# (comments and blank lines make row and line numbers differ).
function _parse_types_table(path::AbstractString)
    isfile(path) || throw(ArgumentError("type table not found: $path"))

    header = String[]
    rows = Vector{String}[]
    linenos = Int[]
    for (lineno, line) in enumerate(eachline(path))
        stripped = strip(line)
        (isempty(stripped) || startswith(stripped, '#')) && continue

        fields = _split_fields(line, path, lineno)
        if isempty(header)
            header = fields
        elseif length(fields) != length(header)
            throw(ArgumentError("$path, line $lineno: $(length(fields)) fields, " *
                                "the header has $(length(header))"))
        else
            push!(rows, fields)
            push!(linenos, lineno)
        end
    end
    isempty(header) && throw(ArgumentError("$path: type table has no header line"))
    return header, rows, linenos
end

"""
    _read_types_table(path) -> (header, rows)

Read a SONATA type table: the header and one `Vector{String}` per row.
"""
function _read_types_table(path::AbstractString)
    header, rows, _ = _parse_types_table(path)
    return header, rows
end

"""
    _types_by_id(path, id_column, population) -> Dict{Int,Dict{String,String}}

Rows of the type table `path` that apply to `population`, keyed by the integer `id_column`.
Without a `population` column every row applies (BMTK files omit it). Duplicate ids within
the population are an error.
"""
function _types_by_id(path::AbstractString, id_column::AbstractString,
                      population::AbstractString)
    header, rows, linenos = _parse_types_table(path)
    id_index = findfirst(==(id_column), header)
    id_index === nothing && throw(ArgumentError("$path: required column $id_column is missing"))
    population_index = findfirst(==("population"), header)

    types = Dict{Int,Dict{String,String}}()
    for (row, lineno) in zip(rows, linenos)
        # Rows written for another population of the same file are not ours.
        population_index !== nothing && row[population_index] != population && continue

        id = tryparse(Int, row[id_index])
        id === nothing &&
            throw(ArgumentError("$path, line $lineno: $id_column \"$(row[id_index])\" is not an integer"))
        haskey(types, id) &&
            throw(ArgumentError("$path, line $lineno: duplicate $id_column $id"))
        types[id] = Dict(zip(header, row))
    end
    return types
end

# ---------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------

# Quote a field only when the dialect needs it (blank or quote inside, or empty).
function _format_field(field::AbstractString)
    # A row is one line: a line break inside a field cannot be represented.
    (occursin('\n', field) || occursin('\r', field)) &&
        throw(ArgumentError("type-table field contains a line break: $(repr(field))"))
    needs_quotes = isempty(field) || any(c -> _is_blank(c) || c == '"', field)
    return needs_quotes ? "\"" * replace(field, "\"" => "\"\"") * "\"" : String(field)
end

"""
    _write_types_table(path, header, rows)

Write a type table in the SONATA dialect (one space between fields, `\\n` line ends).
"""
function _write_types_table(path::AbstractString, header::AbstractVector{<:AbstractString},
                            rows::AbstractVector{<:AbstractVector{<:AbstractString}})
    # Format everything first so that a bad field leaves no half-written file.
    lines = [join(_format_field.(header), ' ')]
    for row in rows
        length(row) == length(header) ||
            throw(ArgumentError("row $row has $(length(row)) fields, the header has $(length(header))"))
        push!(lines, join(_format_field.(row), ' '))
    end
    open(path, "w") do io
        for line in lines
            print(io, line, '\n')
        end
    end
    return path
end
