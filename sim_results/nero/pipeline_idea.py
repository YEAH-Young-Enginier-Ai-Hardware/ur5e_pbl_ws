"""Figure: why shared-table NERO gave no gain, and the proposed NERO->UR5e pipeline.

    python3 sim_results/nero/pipeline_idea.py   ->  sim_results/nero/pipeline_idea.png

Measured numbers: sim_results/nero/runs/C_13.log, CN_13.log (seed 13, cell opt3/opt3n, via:=true).
Pipeline numbers are a model estimate, not a simulation run.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

for f in font_manager.findSystemFonts():
    if 'Nanum' in f:
        font_manager.fontManager.addfont(f)
names = sorted({n.name for n in font_manager.fontManager.ttflist if 'NanumGothic' in n.name and 'Coding' not in n.name})
plt.rcParams['font.family'] = names[:1] or ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

TEXT, TEXT2, GRID, SURF = '#191919', '#666666', '#e4e4e4', '#ffffff'
BLUE, ORANGE, AQUA, YELLOW, RED = '#257de0', '#f47230', '#00b894', '#f2a600', '#ec4647'
UR_T, NE_T, SH_T = '#e6f0fc', '#e0f5f0', '#f3f3f3'

fig = plt.figure(figsize=(16, 9.6), facecolor=SURF)
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], wspace=.12, hspace=.32,
                      left=.03, right=.97, top=.85, bottom=.07)
fig.text(.03, .955, 'NERO 2대 운용: 작업대 공유 → 역할 분리 파이프라인', fontsize=19, weight='bold', color=TEXT)
fig.text(.03, .925, 'seed 13 실측(opt3 배치, 중간 자세 계층)과 파이프라인 추정 — 추정치는 시뮬레이션으로 확인 전',
         fontsize=10.5, color=TEXT2)


def box(ax, x, y, w, h, label, fc, ec=TEXT2, fs=10, sub=None, weight='bold'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.12', fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2 + (.13 if sub else 0), label, ha='center', va='center', fontsize=fs,
            color=TEXT, weight=weight)
    if sub:
        ax.text(x + w / 2, y + h / 2 - .2, sub, ha='center', va='center', fontsize=8, color=TEXT2)


def arm(ax, x, y, label, color):
    ax.add_patch(Circle((x, y), .36, fc=color, ec=SURF, lw=2))
    ax.text(x, y, label, ha='center', va='center', fontsize=9, color='white', weight='bold')


def arrow(ax, a, b, color=TEXT2, lw=1.6, ls='-', rad=0.0, label=None, lxy=None, lc=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=13, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=4, shrinkB=4))
    if label:
        ax.text(*lxy, label, fontsize=8.5, color=lc or TEXT2, ha='center', va='center')


def panel_title(ax, num, title, note=None):
    ax.text(0, 1.04, f'{num}  {title}', transform=ax.transAxes, fontsize=13, weight='bold', color=TEXT)
    if note:
        ax.text(0, .985, note, transform=ax.transAxes, fontsize=9, color=TEXT2, va='top')


# ① current: shared table ---------------------------------------------------------------------
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 12); ax.set_ylim(0, 6.0); ax.axis('off')
panel_title(ax, '①', '지금 (sim-nero): 두 팔이 작업대를 나눠 씀',
            'NERO가 넣은 물체도 결국 UR5e가 N 버퍼 → 파렛트로 다시 실어야 함')
box(ax, 4.6, 1.9, 2.6, 1.3, '작업대', SH_T, sub='18개 · 구역 잠금')
box(ax, .3, 3.5, 2.4, 1.2, '파렛트', UR_T)
box(ax, .3, .4, 2.4, 1.0, 'F 버퍼', UR_T)
box(ax, 8.9, 3.6, 2.6, 1.0, 'N 버퍼', SH_T, sub='두 팔 공용')
box(ax, 8.9, .5, 2.6, 1.0, '검사 위치', SH_T, sub="'front' 구역")
arm(ax, 3.2, 2.55, 'UR5e', BLUE)
arm(ax, 8.4, 2.55, 'NERO', AQUA)
arrow(ax, (3.55, 2.55), (4.6, 2.55), BLUE)
arrow(ax, (8.05, 2.55), (7.2, 2.55), AQUA)
ax.text(5.9, 3.45, '한쪽이 잡고 있으면 다른 쪽은 대기\nUR5e 대기 157 s', ha='center', fontsize=9, color=TEXT,
        weight='bold', bbox=dict(fc='#fff4dc', ec=YELLOW, boxstyle='round,pad=.35'))
arrow(ax, (8.4, 2.9), (9.6, 3.6), AQUA, label='NERO 5건\n76~106 s/건', lxy=(10.2, 2.55), lc=TEXT)
arrow(ax, (8.6, 2.2), (9.5, 1.5), AQUA, ls='--')
arrow(ax, (8.9, 4.3), (2.7, 4.3), ORANGE, lw=2.2, rad=-.12)
ax.text(5.8, 4.95, '버퍼 → 파렛트 다시 싣기 (UR5e)  11개 · 345 s', ha='center', fontsize=9.5, color=TEXT,
        weight='bold')
arrow(ax, (2.9, 2.25), (2.1, 1.4), BLUE, ls='--')
arrow(ax, (1.5, 1.4), (1.5, 3.5), ORANGE, lw=2.2)

# ② proposed pipeline -------------------------------------------------------------------------
ax = fig.add_subplot(gs[1, 0])
ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis('off')
panel_title(ax, '②', '제안: NERO = 앞단(집기·검사·분류), UR5e = 뒷단(적재)',
            '두 팔이 겹치는 곳은 레인의 칸 하나씩뿐 → 작업대 대기·버퍼 이중 취급이 없어짐')
ax.add_patch(FancyBboxPatch((.1, .3), 6.6, 4.1, boxstyle='round,pad=0,rounding_size=.2', fc=NE_T, ec='none'))
ax.add_patch(FancyBboxPatch((6.9, .3), 5.0, 4.1, boxstyle='round,pad=0,rounding_size=.2', fc=UR_T, ec='none'))
ax.text(.3, 4.15, 'NERO 영역', fontsize=9, color=TEXT2, weight='bold')
ax.text(11.7, 4.15, 'UR5e 영역', fontsize=9, color=TEXT2, weight='bold', ha='right')
box(ax, .35, 2.75, 2.1, 1.1, '투입 작업대', SURF, sub='위 카메라 1대')
box(ax, .35, .65, 2.1, 1.25, '검사대', SURF, sub='투명판 · 아래/옆 카메라\n한 번 놓아 6면 확인')
arm(ax, 3.4, 2.3, 'NERO', AQUA)
for i, (lab, c) in enumerate([('H', RED), ('N', TEXT2), ('F', YELLOW)]):
    y = 3.0 - i * 1.0
    ax.add_patch(FancyBboxPatch((5.6, y), 1.9, .75, boxstyle='round,pad=0,rounding_size=.1', fc=SURF, ec=c, lw=1.8))
    ax.text(6.55, y + .375, f'{lab} 레인', ha='center', va='center', fontsize=9.5, color=TEXT, weight='bold')
ax.text(6.55, .55, '정해진 위치·방향\n(버퍼를 바꾼 것)', ha='center', va='center', fontsize=8, color=TEXT2)
arm(ax, 8.6, 2.3, 'UR5e', BLUE)
box(ax, 9.6, 1.55, 2.1, 1.5, '파렛트', SURF, sub='H → N → F 순서로\n바로 적재')
arrow(ax, (2.45, 3.3), (3.15, 2.6), AQUA, label='①집기', lxy=(3.2, 3.2))
arrow(ax, (3.15, 2.0), (2.45, 1.4), AQUA, label='②검사', lxy=(3.2, 1.45))
arrow(ax, (3.76, 2.3), (5.6, 2.37), AQUA, label='③분류해 놓기', lxy=(4.65, 2.65))
arrow(ax, (7.5, 2.37), (8.24, 2.3), BLUE)
arrow(ax, (8.96, 2.3), (9.6, 2.3), BLUE, label='가르친 경로', lxy=(9.0, 3.0))
ax.text(9.0, 3.85, '인식 대기·경로 계획·검사 없음', fontsize=8.5, color=TEXT, ha='center',
        bbox=dict(fc=SURF, ec=GRID, boxstyle='round,pad=.3'))

# ③ time bars ---------------------------------------------------------------------------------
ax = fig.add_subplot(gs[0, 1])
panel_title(ax, '③', '총 시간 (seed 13)', '실측 2개 + 파이프라인 추정 2개 (빗금 = 추정)')
rows = [
    ('UR5e 단독\n(실측)', [(657, BLUE, '분류 656'), (345, ORANGE, '버퍼 재적재 345')], False),
    ('NERO, 작업대 공유\n(실측)', [(561, BLUE, '분류 561'), (157, YELLOW, '대기 157'), (315, ORANGE, '재적재 315')], False),
    ('파이프라인\nNERO 45 s/건 (추정)', [(615, BLUE, '≈ 615')], True),
    ('파이프라인\nNERO 90 s/건 (추정)', [(1200, BLUE, '≈ 1200 (NERO가 병목)')], True),
]
for i, (name, segs, est) in enumerate(rows):
    y = len(rows) - 1 - i
    x = 0
    for w, c, lab in segs:
        ax.barh(y, w - 3, left=x, height=.56, color=c if not est else SURF, edgecolor=c, lw=1.6,
                hatch='////' if est else None)
        tc = '#0b0b0b' if c == YELLOW else 'white'
        if est:
            ax.text(x + w + 14, y, lab, va='center', fontsize=9, color=TEXT)
        elif w > 120:
            ax.text(x + w / 2, y, lab, va='center', ha='center', fontsize=8.5, color=tc)
        x += w
    if not est:
        ax.text(x + 14, y, f'{x} s', va='center', fontsize=9.5, color=TEXT, weight='bold')
ax.axvline(900, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(905, 3.42, '제한 900 s', fontsize=8.5, color=TEXT2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5, color=TEXT)
ax.set_xlim(0, 1450); ax.set_ylim(-.5, 3.7)
ax.set_xlabel('초', color=TEXT2, fontsize=9)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(GRID)
ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
ax.grid(axis='x', color=GRID, lw=.8); ax.set_axisbelow(True)

# ④ sensitivity --------------------------------------------------------------------------------
ax = fig.add_subplot(gs[1, 1])
panel_title(ax, '④', '파이프라인은 NERO 한 건 시간에 달림 (모델)',
            '총 시간 ≈ max(UR5e 18개 × 32 s, NERO 13개 × t) + 시작 지연 ~35 s')
ts = list(range(20, 121))
tot = [max(18 * 32, 13 * t) + 35 for t in ts]
ax.axvspan(76, 106, color=AQUA, alpha=.12, lw=0)
ax.text(91, 1330, '지금 NERO\n76~106 s', ha='center', fontsize=8.5, color=TEXT2)
ax.plot(ts, tot, color=BLUE, lw=2)
ax.axhline(1002, color=ORANGE, lw=1.6, ls=(0, (5, 3)))
ax.text(21, 1020, 'UR5e 단독 1002 s', fontsize=8.5, color=TEXT)
ax.axhline(900, color=TEXT2, lw=1, ls=(0, (4, 3)))
ax.text(21, 870, '제한 900 s', fontsize=8.5, color=TEXT2, va='top')
ax.plot([45], [max(576, 585) + 35], 'o', ms=8, color=BLUE, mec=SURF, mew=2)
ax.annotate('목표 45 s 이하 → ≈ 615 s (-39%)', (45, 620), (50, 470), fontsize=9, color=TEXT,
            arrowprops=dict(arrowstyle='-', color=TEXT2, lw=1))
be = (1002 - 35) / 13
ax.plot([be], [1002], 'o', ms=7, color=ORANGE, mec=SURF, mew=2)
ax.annotate(f'손익분기 ≈ {be:.0f} s', (be, 1002), (be - 6, 1180), fontsize=9, color=TEXT, ha='right',
            arrowprops=dict(arrowstyle='-', color=TEXT2, lw=1))
ax.set_xlim(20, 120); ax.set_ylim(400, 1500)
ax.set_xlabel('NERO 한 건 시간 (집기 + 검사 + 레인에 놓기, 초)', color=TEXT2, fontsize=9)
ax.set_ylabel('총 시간 (초)', color=TEXT2, fontsize=9)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)

out = Path(__file__).with_suffix('.png')
fig.savefig(out, dpi=150, facecolor=SURF)
print('wrote', out)
