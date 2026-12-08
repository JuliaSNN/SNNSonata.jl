using Documenter
using SNNSonata

DocMeta.setdocmeta!(SNNSonata, :DocTestSetup, :(using SNNSonata); recursive = true)

makedocs(
    sitename = "SNNSonata.jl",
    repo = Remotes.GitHub("JuliaSNN", "SNNSonata.jl"),
    modules = [SNNSonata],
    checkdocs = :exports,
    doctest = true,
    format = Documenter.HTML(edit_link = "main"),
    pages = [
        "Home" => "index.md",
        "Tutorial" => "tutorial.md",
        "Format conventions" => "format.md",
        "GLIF import from BMTK" => "glif_import.md",
        "API" => "api.md",
    ],
)

deploydocs(repo = "github.com/JuliaSNN/SNNSonata.jl.git", devbranch = "main")
