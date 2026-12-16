"""Assemble the workspace page: template.html + workspace.json (inline) -> OUT/index.html,
with grid.json and robot.json copied beside it (the page fetches them by relative URL).

    python3 build_page.py DATA_DIR OUT_DIR
"""
import shutil, sys
from pathlib import Path

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
page = (Path(__file__).with_name('template.html')).read_text()
html = page.replace('__DATA__', (data / 'workspace.json').read_text())
# The template is the body of a page (the claude.ai artifact skeleton adds the rest); give the
# standalone copy its own document wrapper.
(out / 'index.html').write_text('<!doctype html><html lang="ko"><head><meta charset="utf-8">'
                                '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
                                '<style>body{margin:0;font:14px system-ui,sans-serif}[hidden]{display:none!important}</style>'
                                '</head><body>' + html + '</body></html>')
for name in ('grid.json', 'robot.json'):
    shutil.copy(data / name, out / name)
print('wrote', out / 'index.html')
