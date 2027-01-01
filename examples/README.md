# Examples

Two small projects with made-up data. Begin with the toy.

| Folder | The question | What it shows |
|---|---|---|
| [`toy`](toy/README.md) | Can a cheap score replace a slow measurement? | One table and three claims, which get the three answers: agrees, refuted, and cannot tell. With figures and a dashboard. |
| [`energy_vs_affinity`](energy_vs_affinity/context.toml) | Does an energy rank ligands by how well they bind, or only by their size? | Two tables that are joined, a refuted claim that casts doubt on what rests on it, and the formats for publishing data. |

To run one, start in the top folder of a clone, with Python 3.11 to 3.13 (on a newer one, Snakemake needs a C
compiler):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[figures,graph]" snakemake
cd examples/toy
python -m claimcheck.relate .   # the verdicts, without Snakemake
snakemake -c1 --forceall        # everything
```

The [tutorials](../tutorials/README.md) are longer, and most of them use real data.
