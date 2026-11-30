"""Small canonical sidecars shared by dataset test fixtures."""


def paired(description, tags=None):
    if tags is None:
        tags = description
    return f"**Description**\n{description.strip()}\n\n**Tags**\n{tags.strip()}"
