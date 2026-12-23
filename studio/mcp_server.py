"""Local stdio tools expose public playbooks and simulated decisions only."""

from mcp.server.fastmcp import FastMCP

from studio.coach import coach
from studio.policy import decide

server = FastMCP("BOLIFIX")


@server.tool()
def lookup_playbook(topic: str) -> dict:
    """Use quantity, person, action, privacy, training, safety, wer, rollout, stream or rag."""
    return coach(topic)


@server.tool()
def simulate_risk(example: str, alternate: str = "") -> dict:
    """Check a synthetic transcript pair. Cannot authorize actions, access evidence or contact a provider."""
    if max(len(example), len(alternate)) > 1000:
        raise ValueError("Example too long")
    return decide(example, alternate)


if __name__ == "__main__":
    server.run(transport="stdio")
