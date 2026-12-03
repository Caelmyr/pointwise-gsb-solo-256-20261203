#!/usr/bin/env python3
"""Launch the QuenchMap workbench against the task finding library."""
import sys
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from quenchmap.web import create_app

DATA = "/workspace/work/quenchmap-data"
app = create_app(DATA)
print("QuenchMap serving on http://127.0.0.1:20659  data=", DATA, flush=True)
app.run(host="127.0.0.1", port=20659, threaded=True, use_reloader=False)
