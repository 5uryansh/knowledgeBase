"""PyInstaller entry point for the bundled desktop backend sidecar (``kb-backend``)."""
import sys

from knowledgebase.sidecar import main

if __name__ == "__main__":
    sys.exit(main())
