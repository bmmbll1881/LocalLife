"""Run Chromium against LocalLife with isolated real MySQL and Redis."""

from pathlib import Path
import subprocess

from scripts.agent_recovery_cases import isolated_environment


def main():
    with isolated_environment() as server:
        server.start()
        subprocess.run([
            "node", str(Path(__file__).with_suffix(".cjs")), server.base_url,
        ], check=True)


if __name__ == "__main__":
    main()
