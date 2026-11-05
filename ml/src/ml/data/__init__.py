"""The role-routed data layer over converted benchmark step files.

`stepfile` is the lazy HDF5 reader (canonical names come from
`sciml_data_schema.schema`; only the access pattern lives here). On top of it,
`split` (seeded by-trajectory split), `batch` (the canonical batch contract), and the
two paradigm views: `steady` (field-to-field) and `windows` (autoregressive).
"""
