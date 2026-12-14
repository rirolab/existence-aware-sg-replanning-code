"""Allow source-tree tests before the standalone package is installed."""

from pathlib import Path
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))
# web_visualization/ lives at the repository root.
sys.path.insert(0, str(SOURCE_ROOT.parent))
