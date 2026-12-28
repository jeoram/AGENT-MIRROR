"""Command-line demo (fallback if Streamlit or the web demo cannot be used).

From the project root:
    python app/predict_cli.py app/examples/02_delivery_premature_stop.json
    python app/predict_cli.py my_trace.json --show-input
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_mirror.predict import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
