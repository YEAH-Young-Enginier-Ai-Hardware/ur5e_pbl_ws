import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, FancyArrowPatch
for f in ('NanumBarunGothic.ttf','NanumBarunGothicBold.ttf'):
    fm.fontManager.addfont('/usr/share/fonts/truetype/nanum/'+f)
plt.rcParams.update({'font.family':'NanumBarunGothic','font.size':13,'axes.unicode_minus':False})
OUT='/home/taehyun/ur5e_pbl_ws/docs/presentation/3rd/'
INK,INK2,GRID='#1f1f22','#6b6b70','#d9d9de'
BLUE,ORANGE,AQUA,YELLOW='#257de0','#f47230','#00b894','#f2a600'
ACCENT,CARD='#ff5533','#45464b'

# ---------- 1. cell layout, top view (horizontal = world Y, +Y to the left; vertical = world X) ----------
fig,ax=plt.subplots(figsize=(12,6.75),dpi=200)
def rect(x0,x1,y0,y1,**kw): ax.add_patch(Rectangle((y0,x0),y1-y0,x1-x0,**kw))
def label(y,x,t,**kw): ax.text(y,x,t,**{'ha':'center','va':'center','fontsize':12,**kw})
rect(-.184,1.014,-.30,.30,fc='#ececef',ec='#b9b9c0',lw=1,zorder=1)
rect(-.184,1.014,.30,.90,fc='#f6f6f8',ec='#b9b9c0',lw=1,zorder=1)
label(-.15,.95,'Table_Plus\n(로봇 테이블)',color=INK2,va='top',fontsize=12)
label(.60,.95,'왼쪽 테이블\n(같은 프로파일 테이블)',color=INK2,va='top',fontsize=12)
for (x0,x1,y0,y1),t in (((-.375,.125,-.55,-.30),'이전 N'),((.125,.375,-.55,-.30),'이전 F')):
    rect(x0,x1,y0,y1,fc='none',ec='#a0a0a6',lw=1.2,ls=(0,(4,3)),zorder=2)
    label((y0+y1)/2,(x0+x1)/2,t,color='#a0a0a6',fontsize=11)
label(-.66,-.10,'이전 버퍼 자리\n(실물엔 테이블 없음)',color='#8a8a90',fontsize=11,ha='left')
rect(.30,.65,-.25,.25,fc=YELLOW,alpha=.9,zorder=3); label(0,.475,'작업대 (물체 공급)\n350 × 500',color='white',fontweight='bold',fontsize=13,zorder=6)
rect(-.18,.02,.30,.60,fc=BLUE,alpha=.9,zorder=3);  label(.45,-.08,'파렛트',color='white',fontweight='bold',fontsize=13,zorder=6)
rect(.05,.33,.30,.55,fc=AQUA,alpha=.9,zorder=3);   label(.425,.19,'N 버퍼',color='white',fontweight='bold',fontsize=13,zorder=6)
rect(.33,.49,.30,.44,fc=ORANGE,alpha=.9,zorder=3); label(.37,.41,'F',color='white',fontweight='bold',fontsize=13,zorder=6)
# sizes outside, on the left table
for (y,x),t in (((.63,-.08),'파렛트 200×300 (90° 회전)'),((.63,.19),'N 버퍼 280×250'),((.63,.41),'F 버퍼 160×140')):
    label(y,x,t,ha='right',color=INK,fontsize=11.5,zorder=6)
rect(-.09,.09,-.09,.09,fc='#b0b0b6',zorder=3)
ax.add_patch(Circle((0,0),.075,fc=INK,zorder=5)); label(0,-.11,'UR5e 베이스',color=INK,fontsize=11,va='top',zorder=6)
ax.add_patch(Circle((0,0),.63,fc='none',ec=ACCENT,lw=2,ls=(0,(6,4)),zorder=4))
label(-.50,.62,'수직 파지 도달 범위\nr = 0.63 m',color=ACCENT,fontweight='bold',fontsize=12,zorder=7)
rect(1.015,1.17,-.045,.045,fc=CARD,zorder=3); label(0,1.19,'고정 D435i 기둥',va='bottom',color=INK,fontsize=11)
ax.annotate('',xy=(0,.22),xytext=(0,0),arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.8),zorder=7)
ax.annotate('',xy=(.22,0),xytext=(0,0),arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.8),zorder=7)
label(-.035,.21,'+X',color=INK,fontsize=11,zorder=7); label(.21,-.045,'+Y',color=INK,fontsize=11,zorder=7)
ax.set_xlim(1.0,-.95); ax.set_ylim(-.72,1.26); ax.set_aspect('equal'); ax.axis('off')
fig.text(.03,.95,'셀 배치 (위에서 본 모습, world 좌표, m)',fontsize=17,fontweight='bold',color=INK,va='top')
fig.text(.03,.895,'왼쪽 테이블에 파렛트·N·F 버퍼를 모두 도달 범위 안에 배치',fontsize=12.5,color=INK2,va='top')
fig.savefig(OUT+'cell_layout_top.png',facecolor='white'); plt.close(fig)

# ---------- 2. gripper angle mapping ----------
sys.path.insert(0,'/home/taehyun/ur5e_pbl_ws/src/pbl_task')
from pbl_task import gripper
gap=np.linspace(0.0017,.0952,200)
model=[gripper.angle_for_gap(g) for g in gap]; dh=[min(max(.93*(1-g/.095),0),.93) for g in gap]
fig,ax=plt.subplots(figsize=(12,6.75),dpi=200); fig.subplots_adjust(top=.80,left=.08,right=.97,bottom=.11)
ax.plot(gap*1000,model,color=BLUE,lw=2,label='시뮬레이션·MoveIt 관절각 (AG95 링크 기구학)')
ax.plot(gap*1000,dh,color=ORANGE,lw=2,label='DH 드라이버 관절각 (위치 레지스터에 선형)')
g0=.0522; m0=gripper.angle_for_gap(g0); d0=.93*(1-g0/.095)
ax.axvline(g0*1000,color=GRID,lw=1,zorder=0)
for y,c in ((m0,BLUE),(d0,ORANGE)): ax.plot([g0*1000],[y],'o',ms=9,color=c,mec='white',mew=2,zorder=5)
ax.text(g0*1000+1.5,m0+.04,f'모델 {m0:.3f} rad',ha='left',va='bottom',color=INK,fontsize=12)
ax.text(g0*1000-1.5,d0-.04,f'DH {d0:.3f} rad',ha='right',va='top',color=INK,fontsize=12)
ax.text(g0*1000+1,.02,'간격 52 mm',color=INK2,fontsize=11.5)
ax.set_xlabel('손가락 패드 간격 (mm)',color=INK); ax.set_ylabel('관절각 (rad)',color=INK)
ax.set_xlim(0,100); ax.set_ylim(0,.98)
for s in ('top','right'): ax.spines[s].set_visible(False)
for s in ('left','bottom'): ax.spines[s].set_color('#b9b9c0')
ax.tick_params(colors=INK2); ax.grid(axis='y',color=GRID,lw=.8); ax.set_axisbelow(True)
ax.legend(loc='lower left',frameon=False,fontsize=12)
fig.text(.03,.95,'AG95 브리지: 간격을 기준으로 두 관절각을 변환',fontsize=17,fontweight='bold',color=INK,va='top')
fig.text(.03,.895,'변환 없이 같은 각도를 보내면 간격이 최대 4.7 mm 어긋남 (모델 0.425 rad: 56.3 mm vs 51.6 mm)',fontsize=12.5,color=INK2,va='top')
fig.savefig(OUT+'gripper_angle_mapping.png',facecolor='white'); plt.close(fig)

# ---------- 3. hardware connection ----------
def card(ax,x,y,w,h,title,lines):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.018',fc=CARD,ec='none'))
    ax.text(x+w/2,y+h-.035,title,ha='center',va='top',color='#ffb59f',fontsize=15,fontweight='bold')
    for i,l in enumerate(lines): ax.text(x+w/2,y+h-.095-i*.042,l,ha='center',va='top',color='white',fontsize=11.5)
fig=plt.figure(figsize=(12,6.75),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
ax.text(.03,.95,'실물 셀 연결',fontsize=17,fontweight='bold',color=INK,va='top')
ax.text(.03,.895,'카메라·그리퍼는 UR 컨트롤러를 거치지 않고 PC에 직접 연결',fontsize=12.5,color=INK2,va='top')
card(ax,.04,.36,.26,.25,'제어 PC',['Ubuntu 22.04 · ROS 2 Humble','유선 192.168.0.7','real.launch.py'])
rows=[(.66,'UR5e 컨트롤러',['192.168.0.2 · Remote Control','Headless: 외부 제어는 PC 1대만'],'이더넷 (RTDE)'),
      (.45,'AG95 그리퍼',['DH Modbus RTU','/dev/robot/dh_ag95_gripper'],'USB-RS485'),
      (.24,'손목 D435i',['S/N 263822070496','640×360 컬러 + 정렬 깊이'],'USB 3.2'),
      (.03,'고정 D435i (기둥)',['S/N 243622071580','1280×720 컬러 + 정렬 깊이'],'USB 3.2')]
for y,t,l,lab in rows:
    card(ax,.63,y,.33,.17,t,l)
    p,q=(.305,.485),(.625,y+.085)
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=16,color=ACCENT,lw=2))
    ax.text(.47,p[1]+(q[1]-p[1])*(.47-p[0])/(q[0]-p[0]),lab,ha='center',va='center',color=INK,fontsize=12,fontweight='bold',
            bbox=dict(fc='white',ec='none',pad=2))
fig.savefig(OUT+'hw_connection.png',facecolor='white'); plt.close(fig)

# ---------- 4. real.launch.py composition ----------
fig=plt.figure(figsize=(12,6.75),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
ax.text(.03,.95,'real.launch.py 구성',fontsize=17,fontweight='bold',color=INK,va='top')
ax.text(.03,.895,'토픽·프레임·관절값이 시뮬레이션과 같아서, 오른쪽 노드는 실물과 시뮬레이션이 함께 쓴다',fontsize=12.5,color=INK2,va='top')
def node(x,y,w,h,t,sub,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.015',fc=fc,ec='none'))
    ax.text(x+w/2,y+h*.64,t,ha='center',va='center',color='white',fontsize=13.5,fontweight='bold')
    ax.text(x+w/2,y+h*.30,sub,ha='center',va='center',color='white',fontsize=10.5)
G='#5a5b61'
node(.03,.62,.26,.15,'ur_robot_driver','통합 모델 + 공장 캘리브레이션',G)
node(.03,.41,.26,.15,'DH AG95 드라이버 + 브리지','gripper:=dh / mock',G)
node(.03,.20,.26,.15,'realsense2_camera ×2','+ camera_tf (손목·고정)',G)
node(.40,.41,.22,.36,'move_group','충돌 박스 (real_scene)\n팔·그리퍼 컨트롤러',ACCENT)
node(.71,.62,.26,.15,'pick_demo','분류 → 버퍼 → 파렛트',BLUE)
node(.71,.20,.26,.15,'pbl_perception','perception:=true',BLUE)
def edge(p,q,t,two=False,off=.018):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='<|-|>' if two else '-|>',mutation_scale=13,color='#8a8a90',lw=1.6))
    ax.text((p[0]+q[0])/2,(p[1]+q[1])/2+off,t,ha='center',va='bottom',fontsize=10.5,color=INK2)
edge((.295,.695),(.395,.695),'상태·궤적',two=True)
edge((.295,.485),(.395,.485),'상태·궤적',two=True)
edge((.705,.695),(.625,.695),'계획·실행')
edge((.295,.275),(.705,.275),'/camera/camera/*  ·  /front_camera/camera/*')
edge((.84,.355),(.84,.615),'',off=0); ax.text(.85,.485,'/pbl/objects',fontsize=10.5,color=INK2,va='center')
ax.text(.03,.09,'시뮬레이션(sim.launch.py)에서는 MuJoCo 브리지가 왼쪽 세 칸을 대신한다.',fontsize=12,color=INK2)
fig.savefig(OUT+'sw_real_launch.png',facecolor='white'); plt.close(fig)
print('ok')
