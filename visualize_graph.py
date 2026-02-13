"""Generate a Mermaid diagram of the LangGraph agent graph and render it to PNG."""

import subprocess
import sys
from pathlib import Path

MERMAID_SOURCE = """\
graph TD
    START([__START__]) --> supervisor_router

    supervisor_router -->|grammar question| pedagogical_worker
    supervisor_router -->|simple query| final_synthesis

    pedagogical_worker --> context_worker
    context_worker --> final_synthesis

    final_synthesis --> END_NODE([__END__])

    style START fill:#e0f7e0,stroke:#333,color:#000
    style END_NODE fill:#fce4ec,stroke:#333,color:#000
    style supervisor_router fill:#bbdefb,stroke:#1565c0,color:#000
    style pedagogical_worker fill:#fff9c4,stroke:#f9a825,color:#000
    style context_worker fill:#fff9c4,stroke:#f9a825,color:#000
    style final_synthesis fill:#bbdefb,stroke:#1565c0,color:#000
"""

OUTPUT_DIR = Path(__file__).parent
MMD_FILE = OUTPUT_DIR / "graph.mmd"
PNG_FILE = OUTPUT_DIR / "graph.png"


def main():
    # Write the Mermaid source file
    MMD_FILE.write_text(MERMAID_SOURCE, encoding="utf-8")
    print(f"Mermaid source written to {MMD_FILE}")

    # Try rendering with mmdc (Mermaid CLI)
    # Check common install locations on Windows
    mmdc_candidates = [
        "mmdc",
        str(Path.home() / "AppData" / "Roaming" / "npm" / "mmdc.cmd"),
    ]

    for mmdc in mmdc_candidates:
        try:
            subprocess.run(
                [mmdc, "-i", str(MMD_FILE), "-o", str(PNG_FILE), "-b", "white"],
                check=True,
                shell=(mmdc.endswith(".cmd")),
            )
            print(f"PNG rendered to {PNG_FILE}")
            return
        except FileNotFoundError:
            continue

    print("mmdc not found. Install it with: npm install -g @mermaid-js/mermaid-cli")
    print(f"You can also paste the contents of {MMD_FILE} into https://mermaid.live")
    sys.exit(1)


if __name__ == "__main__":
    main()
