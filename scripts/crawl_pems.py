"""Run the PeMS realtime file crawler."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic_density.pems_crawler import main


if __name__ == "__main__":
    raise SystemExit(main())
