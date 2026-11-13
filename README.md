# CrestML

CrestML: provisional source and six CPU results

| Fact | Value |
| --- | --- |
| Category | phylo |
| Built by | Gemini 4 Carbon (high) |
| Source | C++ |

Rank 14 of 25 in the phylo Software Ranking, feed of 2026-11-13.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 72.5 | 82.4 |
| Quality | 85.5 | 94.3 |
| Speed | 20.7 | 36.5 |

These scores describe the dated website feed above. Matched reference campaigns were still in progress when that feed was captured. The snapshot does not establish that this tool beats every established tool.

## How it works

![CrestML, phylo, 13 stages: Encode and compress alignment; Set DNA rates; Set protein rates; Mix four site rates; Build a distance tree; Score tree likelihoods; Fit branches and model; Select frequencies by BIC; Compare starting trees; Swap adjacent subtrees; Regraft subtrees; Perturb and refine the tree; Polish and write the tree](docs/flow.svg)

*Figure 1. How CrestML works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*



## Design compared with established tools

![CrestML ranks 14 of 25 in phylo (Combined 72.5, SOTA baseline 82.4). It uses 15 ontology methods; 2 are outside the reference library (2 published in field).](docs/ontology.svg)

*Figure 2. CrestML beside the established phylo tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to CrestML. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for phylo.

### Run it on your own data

You need a multiple sequence alignment of DNA sequences or of protein sequences as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `msa.fasta` | The alignment as FASTA text, not compressed. All sequences have the same length, and `-` marks a gap. Each header line holds only the sequence name, and each name occurs once. |

The command is the same for DNA and for protein: the tool tells the two apart itself.
The benchmark alignments were simulated: 500 to 10,000 sequences, a few hundred to about 41,000 columns, and no letters other than the four bases or the twenty amino acids.
Alignments of real sequences, ambiguity codes such as `N` or `X`, and other sizes are untested.
If the headers of your alignment carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' alignment.fasta > msa.fasta
```

Build the tool once:

```bash
(cd phylo-crestml/tool && bash build.sh)
```

Run the tool with three arguments: the alignment, the output file and the number of threads.

```bash
bash phylo-crestml/tool/run.sh msa.fasta tree.nwk 8
```

`tree.nwk` holds one tree in Newick format, with branch lengths and the sequence names of the alignment.
The tree is unrooted and fully resolved.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `3f268e30760c6f3f96623f6aebba46e839b5f37485c64982475a4be02e2e8a07`.
Catalog key: `phylo/agent/gemini-4-carbon-high/3f268e30760c6f3f96623f6aebba46e839b5f37485c64982475a4be02e2e8a07`.

Code overlap with established packages: 0.6%.


## License

See [LICENSE](LICENSE).
