"""Content sources."""


class FetchError(Exception):
    """A source could not be read. Counted toward that source's failure streak."""
