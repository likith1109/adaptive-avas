"""One local launch command for the standalone presentation and Streamlit tools."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen

from src.crossing.lab_data import build_lab
from src.data.load_pie_annotations import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-only', action='store_true', help='Generate the local lab without opening sockets')
    parser.add_argument('--port', type=int, help='Override the Dashcam Lab port (0 selects a free port)')
    args = parser.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535')
    cfg = load_config()
    settings = cfg['crossing']['dashcam_lab']
    output = build_lab(cfg)
    if args.build_only:
        print(output/'index.html')
        return
    host = settings['host']
    port = settings['port'] if args.port is None else args.port
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(output.resolve()))
    companion = None
    # Reuse a running Streamlit instance. Only terminate a companion we own.
    try:
        urlopen(f"http://{host}:{settings['streamlit_port']}/_stcore/health", timeout=2).close()
    except (URLError, TimeoutError):
        log = Path('reports/checkpoints/dashcam-lab-streamlit.log').open('a')
        companion = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'app.py',
                                      '--server.address', host, '--server.port', str(settings['streamlit_port']),
                                      '--server.headless', 'true', '--browser.gatherUsageStats', 'false'],
                                     stdout=log, stderr=subprocess.STDOUT)
        log.close()
    try:
        with ThreadingHTTPServer((host, port), handler) as server:
            actual_port = server.server_address[1]
            print(f'Adaptive AVAS Dashcam Lab: http://{host}:{actual_port}/', flush=True)
            print(f"Streamlit tools: http://{host}:{settings['streamlit_port']}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if companion is not None:
            companion.terminate()
            companion.wait(timeout=10)


if __name__ == '__main__':
    main()
