"""Final comparison figure: UR5e cell improvements (one batch) and UR5e alone vs + NERO (another batch)."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
for f in font_manager.findSystemFonts():
    if 'NanumGothic' in f and 'Coding' not in f:
        font_manager.fontManager.addfont(f)
names = sorted({n.name for n in font_manager.fontManager.ttflist if 'NanumGothic' in n.name and 'Coding' not in n.name})
plt.rcParams['font.family'] = names[:1] or ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
TEXT, TEXT2, GRID = '#191919', '#666666', '#d9d9d9'
S13, S42 = '#257de0', '#f47230'   # reference palette slots 1-2

# (time s, pallet count) per seed; None = run stopped
UR = [('A', '현재 배치\n원래 동작', (1265, 17), (1335, 14)),
      ('B', '+ 중간 자세 동작', (1239, 16), (1267, 15)),
      ('D', '+ 작업대 위 카메라', (1189, 16), (1140, 15)),
      ('C', '+ ③ 배치', (1217, 17), (1076, 12))]
NE = [('C', 'UR5e 단독\n(③ 배치 셀)', (1002, 17), (920, 16)),
      ('CN', 'UR5e + NERO', (1033, 15), None)]

def panel(ax, rows, title, note):
    h = .36
    for i, (_, label, r13, r42) in enumerate(rows):
        for k, (r, col) in enumerate(((r13, S13), (r42, S42))):
            y = i + (k - .5) * (h + .04)
            if r is None:
                ax.text(15, y, '중단 (UR5e 되돌려 놓기 실패)', va='center', fontsize=8, color=TEXT2)
                continue
            ax.barh(y, r[0], height=h, color=col, edgecolor='white', linewidth=2)
            ax.text(r[0] + 12, y, f'{r[0]} s · {r[1]}개', va='center', fontsize=8, color=TEXT)
    ax.axvline(900, color='#7a7a7a', lw=1, ls=(0, (4, 3)))
    ax.text(905, len(rows) - .42, '제한 900 s', fontsize=7.5, color=TEXT2, va='bottom')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows], fontsize=9, color=TEXT)
    ax.set_ylim(len(rows) - .45, -.55); ax.set_xlim(0, 1650)
    ax.set_xlabel('18개 처리 시간 (초) · 파렛트 적재 수', fontsize=8.5, color=TEXT2)
    ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_title(title, fontsize=11, color=TEXT, loc='left')
    ax.text(0, -.13, note, transform=ax.transAxes, fontsize=7.5, color=TEXT2, va='top')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.42))
panel(a1, UR, '① UR5e 셀 개선 (변경을 하나씩 추가)',
      '같은 코드·같은 시각에 8개 동시 실행: PC 부하로 모든 시간이 약 30% 길게 나옴.\n경로 계획 실패: A 10~23회 → B·D·C 0회.')
panel(a2, NE, '② NERO 추가 (같은 ③ 셀에서 비교)',
      '2개씩 동시 실행(①과 부하가 달라 ①과 시간 비교 불가).\nseed 13: NERO 5개 처리, UR5e 구역 대기 157 s, 두 팔 접촉 0회.')
a2.legend(handles=[Patch(color=S13, label='seed 13'), Patch(color=S42, label='seed 42')],
          loc='lower right', fontsize=8.5, frameon=False)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_comparison.png'), dpi=150, bbox_inches='tight')
print('saved')
