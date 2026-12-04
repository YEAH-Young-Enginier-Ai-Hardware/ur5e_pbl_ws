"""Layout drawings (current / layout 3 as simulated) and total time per variant."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Circle
for f in font_manager.findSystemFonts():
    if 'NanumGothic' in f and 'Coding' not in f:
        font_manager.fontManager.addfont(f)
names = sorted({n.name for n in font_manager.fontManager.ttflist if 'NanumGothic' in n.name and 'Coding' not in n.name})
plt.rcParams['font.family'] = names[:1] or ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
TEXT, TEXT2, GRID = '#191919', '#666666', '#d9d9d9'
S13, S42 = '#257de0', '#f47230'          # reference palette slots 1-2 (adjacent pair validated in palette.md)
R = json.load(open(os.path.join(HERE, 'results.json')))

LAYOUTS = {
    'current': dict(P=(-.15, .15, .385, .585), N=(-.375, .125, -.55, -.30), F=(.125, .375, -.55, -.30)),
    'opt3': dict(P=(-.36, -.06, .32, .52), N=(.0, .25, .232, .607), F=(.145, .395, -.555, -.305)),
}
ZONE = dict(W=('작업대', '#cfcfc9'), P=('파렛트', '#e7b9b1'), N=('N 버퍼', '#b9dcc3'), F=('F 버퍼', '#f3d2ad'))

def layout(ax, key, title, top_cam):
    L = dict(W=(.30, .65, -.25, .25), **LAYOUTS[key])
    ax.add_patch(Circle((0, 0), .33, fill=False, ls=(0, (4, 3)), ec='#7a7a7a', lw=1))
    ax.annotate('중간 자세 경로\n(반경 0.33 m, 높이 0.56 m)', xy=(-.233, .233), xytext=(-.58, .70), fontsize=7, color=TEXT2,
                va='center', arrowprops=dict(arrowstyle='-', color='#9a9a9a', lw=.7))
    for z, (x0, x1, y0, y1) in L.items():
        label, col = ZONE[z]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=col, ec='#8a8a8a', lw=.8))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (.13 if z == 'W' else 0), label, ha='center', va='center', fontsize=8.5, color=TEXT)
    if key == 'current':   # the far end of the N buffer is not used (n_buffer_x_min_used -0.25)
        ax.add_patch(Rectangle((-.375, -.55), .125, .25, fc='none', ec='#8a8a8a', hatch='////', lw=0))
        ax.text(-.3125, -.585, '쓰지 않음', fontsize=6.5, color=TEXT2, ha='center', va='top')
    ax.add_patch(Circle((0, 0), .09, fc='#34495e', ec='none'))
    ax.text(0, 0, 'UR5e', color='white', ha='center', va='center', fontsize=7)
    ax.plot(1.084, 0, 's', color='#555555', ms=6)
    ax.text(1.084, .05, '라벨 카메라', fontsize=6.5, color=TEXT2, ha='center')
    ax.plot(.84, 0, '*', color='#333333', ms=8)
    ax.text(.84, -.07, '검사 위치', fontsize=6.5, color=TEXT2, ha='center')
    if top_cam:
        ax.plot(.475, 0, 'D', mfc='none', mec='#16a085', ms=9, mew=1.5)
        ax.annotate('작업대 위 카메라\n(D·C만, 높이 0.95 m)', xy=(.49, .02), xytext=(.72, .42), fontsize=7, color='#16a085',
                    va='center', arrowprops=dict(arrowstyle='-', color='#16a085', lw=.7))
    ax.set_xlim(-.6, 1.2); ax.set_ylim(-.75, .75); ax.set_aspect('equal')
    ax.grid(color=GRID, lw=.5, alpha=.6); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=7)
    ax.set_xlabel('X (m, 앞)', fontsize=8, color=TEXT2); ax.set_ylabel('Y (m, 왼쪽)', fontsize=8, color=TEXT2)
    ax.set_title(title, fontsize=10, color=TEXT, loc='left')

fig = plt.figure(figsize=(12.5, 10.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, .85], hspace=.28, wspace=.18)
layout(fig.add_subplot(gs[0, 0]), 'current', '현재 배치 (A·B·D)', True)
layout(fig.add_subplot(gs[0, 1]), 'opt3', '③ 배치, 시뮬레이션용 축 정렬 (C)', True)

def bars(ax, suffix, title, show_labels=True):
    h = .36
    for i, (v, label) in enumerate(rows):
        for k, (seed, col) in enumerate(((13, S13), (42, S42))):
            r = R.get(f'{v}{seed}{suffix}', {})
            if not r.get('total'):
                continue
            y = i + (k - .5) * (h + .04)
            ax.barh(y, r['total'], height=h, color=col, edgecolor='white', linewidth=2)
            note = f"{r['total']} s · {r['pallet']}개" + (f" (떨어짐 {r['fallen']})" if r.get('fallen') else '') + \
                (f" · 계획 실패 {r['moveit_errors']}" if r['moveit_errors'] else '')
            ax.text(r['total'] + 12, y, note, va='center', fontsize=7, color=TEXT)
    ax.axvline(900, color='#7a7a7a', lw=1, ls=(0, (4, 3)))
    ax.text(905, len(rows) - .45, '제한 900 s', fontsize=7, color=TEXT2, va='bottom')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l for _, l in rows] if show_labels else [''] * len(rows), fontsize=8, color=TEXT)
    ax.set_ylim(len(rows) - .45, -.55)
    ax.set_xlim(0, 1850)
    ax.set_xlabel('18개 처리 시간 (초) · 파렛트 적재 수', fontsize=8, color=TEXT2)
    ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=7)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc='left')

rows = [('A', '현재 배치\n원래 동작'), ('B', '현재 배치\n+ 중간 자세 동작'), ('D', '현재 배치 + 중간 자세\n+ 작업대 위 카메라'),
        ('C', '③ 배치 + 중간 자세\n+ 작업대 위 카메라')]
sub = gs[1, :].subgridspec(1, 2, wspace=.05)
ax1 = fig.add_subplot(sub[0]); ax2 = fig.add_subplot(sub[1])
bars(ax1, 'f', '최종: 8개 동시 실행 (같은 코드·같은 시각, PC 부하 높음)')
bars(ax2, '', '첫 묶음: seed별 4개 동시 (부하 낮음, 파렛트 근처 규칙 전)', show_labels=False)
from matplotlib.patches import Patch
ax2.legend(handles=[Patch(color=S13, label='seed 13'), Patch(color=S42, label='seed 42')], loc='lower right', fontsize=8, frameon=False)
fig.savefig(os.path.join(HERE, 'via_compare.png'), dpi=140, bbox_inches='tight')
print('saved')
