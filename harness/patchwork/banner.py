"""The start-up banner: an original octopus beside the patchwork title, and the session settings."""

from rich.console import Console
from rich.table import Table
from rich.text import Text

OCTOPUS = [
    '    .-"""-.    ',
    '   /  o o  \\   ',
    '   \\  \\_/  /   ',
    "  .'`'---'`'.  ",
    " ( ( (   ) ) ) ",
    "  `-'-' `-'-'  ",
]

# Title lettering generated once with pyfiglet (the "small" font), stored as plain text.
TITLE = [
    "            _      _                  _",
    " _ __  __ _| |_ __| |___ __ _____ _ _| |__",
    "| '_ \\/ _` |  _/ _| ' \\ V  V / _ \\ '_| / /",
    "| .__/\\__,_|\\__\\__|_||_\\_/\\_/\\___/_| |_\\_\\",
    "|_|",
    "",
]
TAGLINE = "a terminal coding agent · made of patches"
OCTOPUS_STYLE = "bold #ff7f6e"  # coral
TITLE_STYLE = "bold #b48cff"  # lavender


def print_banner(console: Console, settings: list[tuple[str, str]]) -> None:
    console.print()
    for octopus_line, title_line in zip(OCTOPUS, TITLE):
        line = Text(octopus_line, style=OCTOPUS_STYLE)
        line.append("  ")
        line.append(title_line, style=TITLE_STYLE)
        console.print(line, no_wrap=True, overflow="crop")
    console.print(Text(" " * (len(OCTOPUS[0]) + 2) + TAGLINE, style="italic dim"))
    console.print()

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", justify="right")
    grid.add_column()
    for key, value in settings:
        grid.add_row(key, value)
    console.print(grid)
    console.print()
