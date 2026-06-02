using Documenter
using Documenter: Remotes
using DRLate
using StatsAPI

makedocs(
    sitename = "DRLate.jl",
    modules = [DRLate],
    authors = "Xiang Ao",
    repo = Remotes.GitHub("xiangao", "DRLate.jl"),
    pages = [
        "Home" => "index.md",
        "Reference" => "reference.md",
    ],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        edit_link = "master",
    ),
    checkdocs = :none,
)

deploydocs(
    repo = "github.com/xiangao/DRLate.jl",
    devbranch = "master",
)
