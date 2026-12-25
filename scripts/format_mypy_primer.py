"""
Format the output of `mypy_primer --output concise` as Markdown, with a separate diff
for each project. Reads from stdin and writes to stdout.
"""

import sys

TEMPLATE = """
<details>
<summary><a href="{url}">{name}</a>: +{added} -{removed}</summary>

```diff
{diff}
```

</details>
"""


def format_project(project: str) -> str:
    # the first line is `name (url)`, the others are the diff
    header, _, diff = project.partition("\n")
    name, url = header.removesuffix(")").split(" (")

    signs = [line[0] for line in diff.splitlines()]
    added, removed = signs.count("+"), signs.count("-")

    return TEMPLATE.format(name=name, url=url, added=added, removed=removed, diff=diff)


if __name__ == "__main__":
    projects = sys.stdin.read().strip().split("\n\n")
    _ = sys.stdout.write("".join(map(format_project, projects)))
