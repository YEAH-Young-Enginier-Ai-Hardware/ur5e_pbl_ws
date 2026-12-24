// Read-only, event-driven renderer. World coordinates are metres, Z up.
const id = name => document.getElementById(name);
const canvas = document.querySelector('canvas');
const renderer = new T.WebGLRenderer({canvas, alpha:true, antialias:true});
renderer.setPixelRatio(1);
const scene = new T.Scene(), camera = new T.OrthographicCamera(-1,1,1,-1,.01,12);
camera.up.set(0,0,1);
const group = parent => { const g = new T.Group(); parent.add(g); return g; };
const arm=group(scene), fixed=group(scene), deck=group(scene), supply=group(scene);
const plan=group(scene), interference=group(scene), cloud=group(scene), reach=group(scene);
const objects=group(scene), pending=group(scene), forecast=group(scene);
const v = (...xyz) => new T.Vector3(...xyz);
const light = new T.DirectionalLight(0xffffff,2.1);
light.position.set(1,-1,3);
scene.add(light,new T.HemisphereLight(0xfafcff,0x9fb9da,1.65));
const state = {board:[], parts:[], palette:{}, blockers:[], robot:true, names:true,
               path:true, preview:true, forecast:[], approach:[], risk:true, cloud:false, ik:false};
let az, el, scale, center, dirty=false;
function view(a=.44,e=.83) {
    az=a; el=e; scale=1.92; center=v(.405,.3,.16); draw();
}
function draw(){
    if (!dirty) { dirty=true; requestAnimationFrame(render); }
}
function tag(parent,xyz,title,color='#cfe8ff'){
    const item=group(parent);
    item.position.set(...xyz);
    const text=document.createElement('div');
    text.textContent=title; text.style.color=color;
    id('tags').append(text); item.userData.tag=text;
}
function clear(g){
    g.traverse(o=>{
        o.userData.tag?.remove();
        o.geometry?.dispose(); o.material?.dispose();
    });
    g.clear();
}
function render(){
    dirty=false;
    const w=canvas.clientWidth, h=canvas.clientHeight;
    if (!w||!h) return;
    const factor=Math.min(1,1300/w,900/h);
    if(canvas.width!==Math.floor(w*factor)||canvas.height!==Math.floor(h*factor))
        renderer.setSize(w*factor,h*factor,false);
    const half=scale/2*Math.max(1,w/h/1.3);
    camera.left=-half; camera.right=half;
    camera.top=half*h/w; camera.bottom=-camera.top;
    camera.position.copy(center).addScaledVector(v(Math.sin(az)*Math.cos(el),-Math.cos(az)*Math.cos(el),Math.sin(el)),4);
    camera.lookAt(center); camera.updateProjectionMatrix();
    renderer.render(scene,camera);
    id('tags').style.display=state.names?'':'none';
    const placed=[];
    scene.traverse(o=>{
        const a=o.userData.tag;
        if(!a)return;
        let visible=true;
        for(let p=o;p;p=p.parent) visible=visible&&p.visible;
        a.hidden=!visible;
        if(!visible)return;
        const point=o.getWorldPosition(v()).project(camera);
        const x=(1+point.x)*w/2;
        let y=(1-point.y)*h/2;
        const radius=7+titleWidth(a.textContent);
        while(placed.some(b=>Math.abs(b.x-x)<radius+b.radius&&Math.abs(b.y-y)<22))y-=22;
        placed.push({x,y,radius});
        a.style.left=x+'px'; a.style.top=y+'px';
    });
}
function titleWidth(s){
    return Array.from(s).reduce((n,c)=>n+(c.charCodeAt(0)>255?6:3.5),0);
}
new ResizeObserver(draw).observe(canvas);
let drag;
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=e.button===2?'pan':'rotate';};
canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
canvas.onpointermove=e=>{
    if(!drag)return;
    if(drag==='rotate'){
        az-=e.movementX*.008;
        el=T.MathUtils.clamp(el+e.movementY*.008,.02,Math.PI/2-.001);
    }else{
        const d=2*camera.right/canvas.clientWidth;
        center.addScaledVector(v(1,0,0).applyQuaternion(camera.quaternion),-d*e.movementX);
        center.addScaledVector(v(0,1,0).applyQuaternion(camera.quaternion),d*e.movementY);
    }
    draw();
};
canvas.onwheel=e=>{e.preventDefault();scale=T.MathUtils.clamp(scale*Math.exp(Math.sign(e.deltaY)*.12),.22,4);draw();};
id('iso').onclick=()=>view(); id('top').onclick=()=>view(0,Math.PI/2-.001);
id('side').onclick=()=>view(0,.09);
function solid(parent,geo,pos,color,opacity=1){
    const m=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness:.68,side:T.DoubleSide,
        transparent:opacity<1,opacity,depthWrite:opacity===1}));
    m.position.set(...pos); parent.add(m); return m;
}
const box=(g,size,pos,c,a)=>solid(g,new T.BoxGeometry(...size),pos,c,a);
function line(g,points,color){
    if(points.length<2)return;
    const geo=new T.BufferGeometry().setFromPoints(points);
    const l=new T.Line(geo,new T.LineBasicMaterial({color}));g.add(l);
}
function bytes(encoded){return Uint8Array.from(atob(encoded),s=>s.charCodeAt(0)).buffer;}
function frame(g,j){
    g.position.set(...j.xyz); g.rotation.set(...j.rpy,'ZYX');
}
function geometry(vertices){
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.Float32BufferAttribute(vertices,3));geo.computeVertexNormals();return geo;
}
const meshes={};
for(const [name,m] of Object.entries(model.meshes)){
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.BufferAttribute(new Float32Array(bytes(m.p)),3));
    geo.setIndex(new T.BufferAttribute(new (m.i32?Uint32Array:Uint16Array)(bytes(m.i)),1));
    geo.computeVertexNormals(); meshes[name]=geo;
}
const stl=new DataView(bytes(tip)), vertices=[];
for(let i=0;i<stl.getUint32(80,true);i++)
    for(let k=0;k<9;k++)vertices.push(stl.getFloat32(96+i*50+k*4,true)*.001);
const pad=geometry(vertices), moving=[];
function tree(joints,calibrated){
    const frames={world:group(arm)};
    let todo=joints.slice();
    while(todo.length){
        const rest=[];
        for(const j of todo){
            if(!frames[j.parent]){rest.push(j);continue;}
            const origin=group(frames[j.parent]);frame(origin,j);
            const link=frames[j.child]=group(origin);
            if(j.type==='revolute'||j.type==='continuous')
                moving.push({link,axis:v(...j.axis).normalize(),index:armNames.indexOf(j.name)});
            // The compact arm meshes use different local frames from the real URDF.
            // Tool, pads and TCP use the calibrated chain, never the nominal TCP.
            const tool=/^(ag95_|d435_)/.test(j.child);
            if(tool!==calibrated||j.child.startsWith('table_plus'))continue;
            if(real.pads[j.child]){
                frame(solid(link,pad,[0,0,0],0xb4c8dd),real.pads[j.child]); continue;
            }
            for(const vis of model.links[j.child]||[]){
                const geo=vis.mesh?meshes[vis.mesh]:vis.box?new T.BoxGeometry(...vis.box):
                    new T.CylinderGeometry(vis.cylinder[0],vis.cylinder[0],vis.cylinder[1],24).rotateX(Math.PI/2);
                const m=solid(link,geo,[0,0,0],new T.Color(...vis.rgba.slice(0,3)));
                frame(m,vis); if(vis.scale)m.scale.set(...vis.scale);
            }
        }
        if(rest.length===todo.length)throw Error('URDF joint tree');
        todo=rest;
    }
    return frames;
}
const armNames=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint'];
tree(model.joints,false);
const tcp=tree(real.joints,true).ag95_grasp_link, held=group(tcp);
function pose(q,grip){
    for(const j of moving)j.link.quaternion.setFromAxisAngle(j.axis,j.index<0?grip:q[j.index]);
    return tcp.getWorldPosition(v());
}
function trajectory(qs, parent, color, markEnd=true){
    if(!qs?.length)return;
    const pts=qs.map(q=>pose(q,0));
    if(pts.length>1 && pts.some(p=>p.distanceTo(pts[0])>.001)){
        const curve=new T.CurvePath();
        pts.slice(1).forEach((p,i)=>{if(p.distanceTo(pts[i])>.00001)curve.add(new T.LineCurve3(pts[i],p));});
        const radius=parent===plan ? .0035 : .0024;
        if(curve.curves.length) solid(parent,new T.TubeGeometry(curve,96,radius,6,false),[0,0,0],color);
    }
    if(markEnd)solid(parent,new T.SphereGeometry(.009),pts.at(-1).toArray(),color);
}
function previewPaths(){
    clear(forecast);
    const cyan=0x65d6ff;
    trajectory(state.approach,forecast,cyan);
    for(const [carry,descent] of state.forecast){
        trajectory(carry,forecast,cyan,false);
        trajectory(descent,forecast,cyan);
    }
    const count=state.forecast.length;
    id('branches').textContent=count>1?'라벨별 예상 경로 '+count+'개 · 하나만 선택':
        count?'예상 운반 · 놓기 하강':state.approach.length?'예상 파지 하강':'';
}
// The grid is a reference from the offline IK solver, not a clearance check.
function gridPoints(z){
    clear(reach);
    const idx=grid.zs.reduce((best,h,i)=>Math.abs(h-z)<Math.abs(grid.zs[best]-z)?i:best,0);
    const pts=[];
    grid.ys.forEach((y,j)=>grid.xs.forEach((x,i)=>{
        const k=(idx*grid.ys.length+j)*grid.xs.length+i;
        if(parseInt(grid.codes[k],16)&4)pts.push(x,y,grid.zs[idx]+.003);
    }));
    points(reach,pts,0x66ffe5,3);
    id('reach').textContent='수직 IK 참고 · Z '+Math.round(grid.zs[idx]*1000)+' mm · 장애물 미반영';
}
function points(g,xyz,color,size){
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
    g.add(new T.Points(geo,new T.PointsMaterial({color,size,sizeAttenuation:false,transparent:true,opacity:.77})));
}
function zone(g,bounds,z,depth,color,title){
    const [a,b,c,d]=bounds;
    box(g,[b-a,d-c,depth],[(a+b)/2,(c+d)/2,z-depth/2],color);
    line(g,[[a,c],[b,c],[b,d],[a,d],[a,c]].map(([x,y])=>v(x,y,z+.001)),0x85b7c6);
    tag(g,[(a+b)/2,d,z+.006],title);
}
function environment(layout){
    clear(deck);
    const {staging,pallet,buffers,top}=layout;
    zone(deck,staging,-.014,.002,0x286858,'공급');
    zone(deck,pallet,top,.04,0xa67e4f,'팔레트');
    for(const [area,b] of Object.entries(buffers))
        zone(deck,b,-.014,.002,area==='N'?0x244f7a:0x76445b,area+' 버퍼');
}
for(const y of [0,.6]){
    box(fixed,[1.198,.6,.03],[.415,y,-.03],0x52687b);
    for(const x of [-.154,.984]) for(const dy of [-.27,.27])
        box(fixed,[.043,.043,.74],[x,y+dy,-.415],0x586f83);
    for(let i=-1;i<=9;i++)line(fixed,[v(i/10,y-.298,-.0149),v(i/10,y+.298,-.0149)],0x52697c);
    for(let i=-2;i<=2;i++)line(fixed,[v(-.184,y+i/10,-.0149),v(1.014,y+i/10,-.0149)],0x52697c);
}
box(fixed,[.18,.18,.015],[0,0,-.0075],0x304458);
box(fixed,[.14,.09,.038],[1.086,0,-.04],0x728699);
box(fixed,[.04,.04,.555],[1.137,0,.24],0x849aab);
box(fixed,[.06,.032,.025],[1.108,0,.50],0x536d84);
const cam=box(fixed,[.026,.092,.03],[1.084,0,.501],0x10151d);
cam.rotation.y=-Math.PI/4;
for(const y of [-.029,.029])solid(fixed,new T.SphereGeometry(.008),[1.074,y,.491],0x59baff);
tag(fixed,[1.084,0,.535],'고정 D435i');
function part(parent,item,color,opacity=1){
    const mesh=solid(parent,geometry(item.xyz),[0,0,0],color,opacity);
    mesh.geometry.computeBoundingBox();
    const bb=mesh.geometry.boundingBox, p=bb.getCenter(v());
    if(item.title)tag(parent,[p.x,p.y,bb.max.z+.01],item.title,color);
}
function assembly(){
    clear(objects);clear(supply);clear(pending);clear(held);clear(interference);
    const active=state.target, pallet=state.board;
    const tint=item=>state.palette[item.label]?.[1]||'#b4c0d0';
    const counts={P:0,N:0,F:0};
    const covered=new Set(pallet.flatMap(item=>item.on));
    for(const item of pallet){
        if(state.held&&item.sid===active?.sid)continue;
        counts[item.area||'P']++;
        part(objects,covered.has(item.name)?{...item,title:''}:item,item.sid===active?.sid?'#ffdb60':tint(item));
    }
    for(const item of state.parts){
        const selected=active&&!active.sid&&Math.hypot(item.x-active.x,item.y-active.y)<.023;
        if(selected&&state.held)continue;
        part(supply,item,selected?'#ffdb60':item.ok?'#acddff':'#9eaab5',item.ok?1:.53);
    }
    if(state.placement)part(pending,state.placement,'#ffdb60',.42);
    if(state.held){
        const h=state.held;
        if(h.xyz){
            part(held,{...h,title:h.title+' · '+(state.held_label||'?')},'#ffdb60');
        }else{
            const geo=h.box?new T.BoxGeometry(...h.dims):new T.CylinderGeometry(h.dims[1],h.dims[1],h.dims[0],32).rotateX(Math.PI/2);
            solid(held,geo,h.pos,'#ffdb60',.88).quaternion.set(...h.quat);
        }
    }
    for(const b of state.blockers){
        const geo=b.box?new T.BoxGeometry(...b.dims):new T.CylinderGeometry(b.dims[1],b.dims[1],b.dims[0],32).rotateX(Math.PI/2);
        const m=solid(interference,geo,b.pos,'#ff3c32',.42);
        m.quaternion.set(...b.quat);m.scale.setScalar(1.055);
    }
    if(state.rejected){
        const [x,y,z,length]=state.rejected;
        solid(interference,new T.CylinderGeometry(.006,.006,length).rotateX(Math.PI/2),
              [x,y,z+length/2],0xff8755,.86);
    }
    id('reason').textContent=!state.risk?'':state.rejected?'하강 계획 보류 · 원인 미확정':
        state.blockers.length?'간섭 후보 '+state.blockers.length+'개 · 형상 검사':'';
    id('counts').textContent='팔레트 '+counts.P+'   /   N 버퍼 '+counts.N+'   /   F 버퍼 '+counts.F;
}
function indicators(){
    const live=state.pose&&performance.now()-state.received<650;
    id('feedback').textContent=state.pose?.sim?'○  모의 재현 · 실물 제어 없음':
        live?'●  실시간 관절값':state.pose?'●  수신 지연 · 마지막 자세':'○  예시 자세 · 실시간 연결 대기';
    id('feedback').style.color=live?'#67ead1':'#ffcf85';
    id('gap').textContent=live&&state.pose.gap!=null?'AG95   '+(state.pose.gap*1000).toFixed(1)+' mm':'AG95   —';
}
function update(data){
    const old=state.pose;
    Object.assign(state,data);
    if('pose' in data)state.received=performance.now();
    indicators();
    if(Object.keys(data).length===1&&data.pose&&old&&data.pose.q.every((x,i)=>Math.abs(x-old.q[i])<1e-5)
        &&data.pose.angle===old.angle)return;
    if(data.layout)environment(data.layout);
    if(data.palette){
        id('legend').replaceChildren();
        for(const [key,[name,color]] of Object.entries(data.palette)){
            const span=document.createElement('span');span.style.color=color;
            span.textContent='● '+key+' '+name+'  ';id('legend').append(span);
        }
    }
    if(['parts','blockers','target','board','placement','held','held_label','risk','rejected'].some(k=>k in data))assembly();
    if('points' in data){clear(cloud);points(cloud,data.points,0xb4edff,2);}
    if('route' in data){clear(plan);trajectory(data.route,plan,0x43efa1);}
    if('forecast' in data||'approach' in data)previewPaths();
    id('branches').hidden=!state.preview;
    if('status' in data)id('status').textContent=data.status;
    const p=pose(state.pose?.q||model.poses.vertical,state.pose?.angle||0);
    id('tcp').textContent='TCP   '+p.toArray().map(x=>Math.round(x*1000)).join('  /  ')+' mm';
    if(state.ik&&('ik' in data||'target' in data))gridPoints(state.target?.z??.05);
    id('reach').hidden=!state.ik;
    draw();
}
for(const [key,g] of Object.entries({robot:arm,names:null,preview:forecast,path:plan,risk:interference,cloud,ik:reach})){
    if(g)g.visible=state[key];
    const btn=id(key);btn.setAttribute('aria-pressed',state[key]);
    btn.onclick=()=>{
        const on=!state[key]; if(g)g.visible=on;
        btn.setAttribute('aria-pressed',on);update({[key]:on});
    };
}
window.updateCell=update;
view();update({});setInterval(indicators,300);
id('load').hidden=true; document.title='ready';
