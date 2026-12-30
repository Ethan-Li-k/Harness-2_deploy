"""Entry of the InsertKey real-robot framework (T024): see robodojo/insertkey/run.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insertkey.run import main  # noqa: E402

sys.exit(main())
