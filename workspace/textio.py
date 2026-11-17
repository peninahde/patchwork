"""Reading text files."""


def read_text(path: str) -> str:
    """Return the contents of the file at path as UTF-8 text."""
    with open(path, "r", encoding="utf-8") as file:
        return file.read()
