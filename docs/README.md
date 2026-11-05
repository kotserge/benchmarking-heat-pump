# docs

Documentation about this repository; start with overview.md. The per-project READMEs cover the
command-line flags.

```
docs/
├── README.md         # this file: what's where
├── overview.md       # the benchmark, task views, architectures, metrics, scope
├── setup.md          # requirements, environments, checks, W&B, environment variables
├── runbook.md        # every command and flag; bare GPU nodes and Slurm clusters
├── conventions.md    # where artifacts go, run identity, seeds
├── experiments/      # one page per cell: local run and published (DARUS-6436) results
├── data/             # about the data, not the data itself
│   ├── sources.md    # provenance, licences, how obtained
│   ├── schema.md     # fields, units, known quirks
│   └── splits.md     # how train/validation/test are made
└── media/            # figures the documents and READMEs embed
```

Add a page only when it changes what someone does; keep one topic per file.
