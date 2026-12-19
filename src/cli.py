import sys
from pathlib import Path


def run() -> None:
    from streamlit.web import cli as stcli

    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    sys.argv = ["streamlit", "run", str(app_path), *sys.argv[1:]]
    sys.exit(stcli.main())
