Frozen copy of the seed files (ruleset 1, 52 golden cases) used by the test suite.

The live files in `/seeds` change as the configuration is improved through the
evaluation gate. Tests of the code's behaviour must not change with them, so
they load this copy. `tests/quality` is the only place that reads the live seeds.
