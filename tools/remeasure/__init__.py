"""The committed re-measurement chain.

The scripts in this package are the only supported way to regenerate the run transcripts that
`analysis/runs.py` consumes, and the two Python tools are the only place a weight vector is ranked or
frozen. Keeping them under version control is the point: a selection whose command lives in a shell
history cannot be reviewed or repeated.
"""
