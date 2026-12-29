import json
import subprocess
import sys
import threading
import urllib.request
from curator import Curator, HTTPServer, Handler

with HTTPServer(("127.0.0.1",8787),Handler) as server:
    server.lab = Curator(check_thread=False)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    out = subprocess.check_output([sys.executable,"replay.py","--delay","0.02"])
    assert json.loads(out)["duplicates"] == 60
    with urllib.request.urlopen("http://127.0.0.1:8787/sft") as r:
        lines = r.readlines()
        assert len(lines)==12 and all(set(json.loads(x))=={"instruction","output"} for x in lines)
    with urllib.request.urlopen("http://127.0.0.1:8787/") as r:
        assert b"Stream Curator" in r.read()
    server.shutdown()
    print(out.decode().strip())
