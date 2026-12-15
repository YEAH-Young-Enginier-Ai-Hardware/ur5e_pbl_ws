'use strict'
const el = id => document.getElementById(id)
const node = (tag, text) => {
  const element = document.createElement(tag)
  element.textContent = text
  return element
}
const { summary, rows, moves, drift, overlaps } = window.feed
const { seed, seconds } = summary
const placed = rows.filter(r => r.layer)
const byName = new Map(rows.map(row => [row.name, row]))
const locations = {supply:'공급대', N:'N 보관대', F:'F 보관대', queued:'미공급', held:'파지 중', unaccounted:'위치 미확인'}
const reasons = {no_short_path:'짧은 경로 없음',no_support:'받침 부족',no_compatible_spot:'파지 전 배치 후보 없음',no_deck:'바닥 자리 부족',still_buffered:'보관 중',not_supplied:'대기',not_picked:'미적재',recovered:'원위치'}
const locationOf = row => row.layer ? row.layer + '층 적재' : locations[row.location] + (reasons[row.reason] ? ' · ' + reasons[row.reason] : '')
const count = filter => rows.filter(filter).length
const face = {top:'윗면', side:'옆면', bottom:'밑면', '-':'없음'}
const surface = row => row.on === 'deck' ? '팔레트' : row.on
const route = row => row.layer ? (row.route === 'direct' ? '직행' : row.read + ' 보관대 경유') : locationOf(row)
const tag = letter => {
  const badge = node('i', letter)
  badge.className = letter
  return badge
}
const elapsed = Math.floor(seconds / 60) + '분 ' + seconds % 60 + '초'
el('experiment').textContent += ' · 시드 ' + seed
const metrics = [
  ['팔레트 적재', summary.on_pallet + '개 · 최고 ' + Math.max(...placed.map(r => r.layer)) + '층'],
  ['검사한 라벨 일치', summary.correct + ' / ' + summary.classified + '개'],
  ['정면 검사 사진', summary.images + '장'],
  ['전체 작업 시간', elapsed],
]
for (const [title, amount] of metrics) {
  const metric = node('span', title)
  metric.append(node('strong', amount))
  el('summary').append(metric)
}
const layers = [...new Set(placed.map(r => r.layer))].sort((a,b) => a-b)
const levels = layers.map(n => n + '층 ' + count(r => r.layer === n) + '개').join(' · ')
const scene = [
  ['팔레트', 'pallet.png', levels + '　|　팔레트 윗면부터 약 ' + Math.round(summary.peak_height_mm) + ' mm'],
  ['뒤에서 보기', 'rear.png', '앞쪽 열에 가려져 있던 받침과 물체를 반대편에서 확인할 수 있습니다.'],
  ['위에서 보기', 'top.png', '300 × 200 mm 팔레트를 위에서 수직 투영했습니다. 각 열의 맨 위 물체가 보입니다.'],
  ['전체 작업대', 'cell.png', '검사와 적재가 끝난 뒤의 로봇, 작업대와 버퍼입니다.'],
]
const button = (text, handler) => {
  const b = node('button', text)
  b.type = 'button'
  b.onclick = handler
  return b
}
let selected = null
let current = 0
const buttons = new Map()
function select(item, index = 0) {
  selected = item
  const frames = item ? item.frames : scene
  current = (index + frames.length) % frames.length
  const [label, png, info] = frames[current]
  el('photo').src = el('full').href = png
  el('title').textContent = item
    ? item.name + ' · ' + item.read + ' 분류 · ' + label + ' · ' + locationOf(item)
    : '작업 완료 후 ' + label
  el('photo').alt = el('title').textContent
  el('caption').textContent = item
    ? info + '　' + route(item) + (item.layer ? ' → ' + surface(item) + ' 위 · 지지 면적 ' + item.support_pct.toFixed(1) + '%' : '')
    : info
  for (const [r, b] of buttons) b.setAttribute('aria-pressed', String(r === item))
  const nav = el('angles')
  nav.replaceChildren()
  if (item) nav.append(button('팔레트 보기', () => select(null)))
  frames.forEach(([text], i) => {
    const b = button(text, () => select(item, i))
    b.setAttribute('aria-pressed', String(i === current))
    nav.append(b)
  })
}
for (const r of rows) {
  const b = button(r.name, () => select(r, r.best))
  b.append(tag(r.read))
  if (r.frames.length) {
    buttons.set(r, b)
    el('objects').append(b)
  }
  const tr = document.createElement('tr')
  for (const value of [r.name, r.read, face[r.face], r.views + '장', route(r), r.layer || '–', r.layer ? surface(r) : '–',
                       r.layer ? r.support_pct.toFixed(1) + '%' : '–', r.layer ? r.error_mm.toFixed(2) + ' mm' : '–',
                       r.layer ? r.tilt_deg.toFixed(2) + '°' : '–', r.layer ? r.edge_mm.toFixed(2) + ' mm' : '–']) {
    tr.append(node('td', value))
  }
  el('records').append(tr)
}
document.addEventListener('keydown', event => {
  if (event.ctrlKey || event.altKey || event.metaKey || event.target === el('progress')) return
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    event.preventDefault()
    select(selected, current + (event.key === 'ArrowRight' ? 1 : -1))
  } else if (event.key === 'Escape') select(null)
})
select(null)

const box = summary.pallet.map(v => Math.round(1000*v))
const receipt = '공급 상한 ' + summary.limit + '개 중 ' + summary.arrived + '개가 작업대에 들어왔습니다. '
const check = summary.errors.length
  ? '검증 보류 · ' + summary.errors.join(' / ')
  : '적재된 ' + placed.length + '개 모두 라벨과 위치, 지지율, 적재 규칙을 통과했습니다.'
el('notice').textContent = receipt + check
if (summary.errors.length) el('notice').className = 'fail'
el('routes').textContent = '이송 후보 ' + summary.checked + '개를 검사하고 ' + summary.rejected +
  '개를 실행 전에 제외했습니다. 대체 경로를 포함해 한 번 탐색에 평균 ' + (summary.average_search_ms/1000).toFixed(2) +
  '초, 최대 ' + (summary.longest_search_ms/1000).toFixed(2) + '초가 걸렸습니다.'
el('waits').textContent = '탐색 시간 초과 ' + summary.budget_hits + '회 · 실행 경로를 찾지 못한 경우 ' + summary.unable +
  '회. 선택한 이송 경로의 예상 소요 시간은 최대 ' + summary.max_carry_s.toFixed(2) + '초입니다.' +
  (summary.rejected_slow ? ' 예상 시간이 약 ' + summary.slowest_rejected_s + '초인 후보도 제외했습니다.' : '') +
  (summary.held_s ? ' 고정카메라 촬영 대기는 총 ' + Math.round(summary.held_s) + '초입니다.' : '')
for (const [label, number, total, longest] of [
  ['팔레트·보관대 이송 경로 탐색', summary.transfers, summary.grouped_ms/1000, summary.longest_search_ms/1000],
  ['관절 경로 계획 요청', summary.joint_plans, summary.joint_sum_s, summary.joint_max_s],
  ['공급대 촬영과 인식', summary.scans, summary.camera_at_table_s, summary.table_max_s],
  ['파지 후 고정카메라 촬영과 판독', summary.held_count, summary.held_s, summary.held_max_s]
]) {
  const line = node('tr', '')
  for (const value of [label, number + '회', total.toFixed(2)+'초', longest.toFixed(2)+'초']) {
    line.append(node('td', value))
  }
  el('timing').append(line)
}
const minSupport = Math.min(...placed.map(r => r.support_pct))
const edge = placed.reduce((a,b) => a.edge_mm < b.edge_mm ? a : b)
const contact = summary.tool_check
  ? ' 100 Hz로 수집한 ' + summary.tool_check.samples.toLocaleString('ko-KR') +
    '개 표본에서 전완·손목·그리퍼 본체·손목 카메라와 물체 사이의 접촉 조합은 ' +
    Object.keys(summary.tool_check.contacts).length + '개입니다.' +
    (summary.pair_check ? '' : ' 그리퍼 손가락은 제외했습니다.') : ''
el('quality').textContent = '최소 지지율 ' + minSupport.toFixed(1) + '% · 최대 중심 오차 ' +
  Math.max(...placed.map(r => r.error_mm)).toFixed(2) + ' mm · 추가 10초간 최대 이동 ' + drift.toFixed(2) +
  ' mm. 가장자리 여유가 가장 작은 물체는 ' + edge.name + '이며 ' + edge.edge_mm.toFixed(2) + ' mm입니다.' + contact
if (summary.pair_check) {
  el('quality').textContent += ' 그리퍼 손가락을 포함해 별도로 기록한 접촉 중 파지나 적재물 지지로 설명되지 않은 구간은 ' +
    summary.pair_check.unexpected + '개입니다.'
  el('contactFile').href = 'contacts.csv'
  el('contactFile').hidden = false
}
if (summary.grasp_warnings) el('quality').textContent += ' 파지 중 그리퍼 내 물체 이동 경고는 ' + summary.grasp_warnings +
  '회로, 놓은 뒤 위치를 다시 확인했습니다.'
if (summary.offsets) {
  const {worst, distance_mm} = summary.offsets
  const side = {x_minus:'−X',x_plus:'+X',y_minus:'−Y',y_plus:'+Y'}[worst.direction]
  el('offsets').hidden = false
  el('offsets').textContent = '가장 민감한 자리인 ' + worst.on + ' 위 ' + worst.name +
    '의 실제 지지율은 ' + worst.observed_pct.toFixed(2) + '%입니다. 이 물체만 ' + side +
    ' 방향으로 ' + distance_mm + ' mm 더 옮긴다고 가정하면 ' + worst.lowest_pct.toFixed(2) +
    '%입니다. 실제 움직임과 별도로 받침 면적만 다시 계산했습니다.'
  el('offsetLink').hidden = false
  el('offsetLink').href = 'support_offsets.csv'
}
const remainder = Object.entries(summary.remainder).map(([key, value]) => locations[key] + ' ' + value + '개')
el('left').textContent = remainder.length ? '팔레트 밖에 남은 물체는 ' + remainder.join(' · ') + '입니다.' : '공급 물체를 모두 적재했습니다.'
el('pendingLink').hidden = !remainder.length
if (remainder.length) el('pendingLink').href = 'remaining.csv'
const layout = summary.layout_comparison
const shift = 350-box[0]
const near = summary.pallet_mode === 'x290'
const positionNote = near
  ? '기본 자동 위치에서 고정 카메라 반대 방향으로 50 mm 옮겼습니다. 윗면은 X ' +
    box[0] + '~' + box[1] + ' mm, Y ' + box[2] + '~' + box[3] + ' mm, Z +25 mm입니다. '
  : '원래 중심 X 500 mm에서 X축으로 ' + (-shift) + ' mm 이동했습니다. '
el('palletLocation').textContent = '팔레트 중심은 로봇 베이스 기준 X ' + (box[0]+box[1])/2 +
  ' mm, Y ' + (box[2]+box[3])/2 + ' mm입니다. ' + (shift ?
  positionNote + '높이 ' + layout.max_height_mm + ' mm까지 수직 자세를 계산한 결과 원래 위치 X 500 mm는 ' +
  layout.samples + '개 중 ' + layout.original + '개, 이 위치는 ' + layout.reached + '개가 범위에 들었습니다. ' :
  '기존 위치를 유지했습니다. ') + '실행할 경로는 물체마다 MoveIt으로 다시 검사했습니다.'
if (summary.exit_z_mm) {
  const [start, target] = summary.exit_z_mm
  el('palletLocation').textContent += ' 마지막 복귀 전 빈 그리퍼를 Z ' + start +
    ' mm에서 ' + target + ' mm까지 수직으로 올렸습니다.'
}
const reach = summary.approach_reach
if (reach?.auto) {
  el('reachFile').href = 'approach_reach.csv'
  el('reachFile').hidden = false
  const original = reach.original
  el('reach').textContent = '이번 적재 순서와 진입 높이를 유지한 채 팔레트 위치만 바꿔 계산하면, 수직 자세로 도달하는 지점은 ' +
    '전체 ' + original.tested + '곳 중 원래 위치에서 ' + original.reached + '곳, 자동 선택 위치에서 ' +
    reach.auto.reached + '곳' + (reach.x290 ? ', X 290 mm 위치에서 ' + reach.x290.reached + '곳' : '') + '입니다. ' +
    (original.outside_steps.length ? '원래 위치에서 범위를 벗어나는 적재 순번은 ' + original.outside_steps.join(', ') + '번입니다. ' : '') +
    '이 비교는 팔 길이와 관절 자세만 반영하며 접근 도중의 충돌은 포함하지 않습니다.'
}
const motion = summary.motion
if (motion?.return_error_deg != null) el('palletLocation').textContent +=
  ' 마지막 자세와 시작 자세의 최대 관절 차이는 ' + motion.return_error_deg.toFixed(2) + '°입니다.'
if (motion?.pallet) el('motion').textContent = '팔레트 위 마지막 50 mm 하강에서 수평 이동은 최대 ' +
  motion.pallet.lateral_mm.toFixed(2) + ' mm, 수직에서 벗어난 각도는 최대 ' +
  motion.pallet.tilt_deg.toFixed(2) + '°였습니다. 검사 사진을 찍을 때 그리퍼의 정면 방향 오차는 최대 ' +
  motion.max_forward_deg.toFixed(2) + '°였습니다.'
if (summary.early_buffer_attempts) el('waits').textContent += ' 낮은 칸이 막히기 전에 보관대에서 먼저 옮기려 한 경우는 ' + summary.early_buffer_attempts + '회입니다.'
if (summary.buffer_preflight_stops) el('waits').textContent += ' 보관대에서 다시 들기 전에 취소한 접근은 ' + summary.buffer_preflight_stops + '회입니다.'
el('orderText').textContent = (summary.distance_choices ?
  '두 곳 이상 통과한 ' + summary.distance_choices + '번 중 ' +
  summary.farthest_selected + '번은 가장 먼 후보를 선택했습니다. ' : '실행 가능한 후보가 한 곳씩이었습니다. ') +
  '라벨과 지지 면적, 진입 공간을 먼저 보고 비슷한 경로 중 먼 쪽을 우선합니다.'
el('orderCheck').textContent = '손목 카메라와 브래킷의 간섭 예상 횟수는 실제 순서 ' +
  overlaps.recorded + '회, 무조건 먼 곳부터 ' + overlaps.far_first + '회, 낮은 층부터 채우며 같은 층에서 먼 곳 우선 ' +
  overlaps.layers_far_first + '회입니다.'

function svg(tag, props, text) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [k,v] of Object.entries(props)) element.setAttribute(k, v)
  if (text) element.textContent = text
  el('map').appendChild(element)
}
const colours = {H:'#f6ca88', F:'#f09c88', N:'#9ed4cc'}
function verdict(candidate) {
  if (candidate.selected) return '선택'
  const reason = candidate.reject
  if (!reason) return '통과'
  if (reason.startsWith('release clearance')) return '진입 간섭'
  if (reason.includes('would take')) return '시간 초과 예상'
  if (reason.includes('only')) return '경로 불완전'
  if (reason.includes('wrist') || reason.includes('detour')) return '과도한 회전'
  return '제외'
}
// Use the same group of successfully previewed target positions as the table.
const distanceProfile = moves.map(m => {
  const valid = m.candidates.filter(t => !t.reject)
  const selected = valid.find(t => t.selected)
  const far = valid.reduce((a,b) => Math.hypot(...a.xy) >= Math.hypot(...b.xy) ? a : b)
  const radius = 1000*Math.hypot(...selected.xy)
  const limit = 1000*Math.hypot(...far.xy)
  return {radius, limit, far, different: limit-radius > .1}
})
const lo = 50*Math.floor((Math.min(...distanceProfile.map(d=>d.radius))-10)/50)
const hi = 50*Math.ceil((Math.max(...distanceProfile.map(d=>d.limit))+10)/50)
for (const r of [hi,(hi+lo)/2,lo]) el('ticks').append(node('span',r+' mm'))
const position = radius => (100*(radius-lo)/(hi-lo)).toFixed(2)+'%'
const columns = distanceProfile.map((d,k) => {
  const button = node('button','')
  button.type = 'button'
  const i=k+1
  button.title = i+'번 '+moves[k].name+' · 선택 '+Math.round(d.radius)+' mm' +
    (d.different ? ' · 가장 먼 통과 후보 '+Math.round(d.limit)+' mm' : '')
  button.setAttribute('aria-label',button.title)
  const point = node('span','')
  point.setAttribute('style','--radius:'+position(d.radius)+';--far:'+position(d.limit))
  if (d.different) point.append(node('em',''))
  button.append(point, node('b',i))
  button.onclick = () => {
    el('progress').value = i
    updateMap()
    if (el('stage').getBoundingClientRect().bottom < 0) el('order').scrollIntoView({block:'start'})
  }
  el('radii').append(button)
  return button
})
let stage = 'map'
const stageButtons = {map:'showMap', release:'showRelease', after:'showAfter'}
function showStage(view) {
  stage = view
  const m = moves[Number(el('progress').value)-1]
  const drawing = view === 'map'
  el('drawing').hidden = !drawing
  el('stageLink').hidden = drawing
  for (const [kind,id] of Object.entries(stageButtons)) {
    el(id).setAttribute('aria-pressed', String(kind === view))
  }
  if (!drawing) {
    el('stageLink').href = el('stagePic').src = m[view]
    el('stagePic').alt = m.name + (view === 'release' ? ' 놓는 순간' : ' 놓은 뒤')
  }
  el('stageNote').textContent = drawing
    ? '진한 초록색은 이번에 놓은 물체입니다.' +
      (distanceProfile[Number(el('progress').value)-1].different ? ' 주황색 점선은 가장 먼 통과 후보입니다.' : '')
    : (view === 'release' ? '그리퍼가 물체를 놓은 시점' : '물체를 놓고 ' + m.after_s.toFixed(1) + '초 뒤') +
      '의 자세입니다. 팔레트 ' + m.side + ' 방향에서 본 모습입니다.'
}
for (const [kind,id] of Object.entries(stageButtons)) el(id).onclick = () => showStage(kind)
function updateMap() {
  const i = Number(el('progress').value)
  const active = moves[i-1]
  columns.forEach((button,k) => button.setAttribute('aria-pressed', String(k===i-1)))
  const strip=el('radii'), column=columns[i-1]
  const left=column.offsetLeft-strip.offsetLeft
  if (left < strip.scrollLeft || left+column.offsetWidth > strip.scrollLeft+strip.clientWidth) {
    strip.scrollLeft = left+(column.offsetWidth-strip.clientWidth)/2
  }
  el('prev').disabled = i === 1
  el('next').disabled = i === moves.length
  el('map').replaceChildren()
  svg('rect', {x:0, y:0, width:300, height:200, rx:2, fill:'#e9efee', stroke:'#a6bbba'})
  for (let u=50;u<300;u+=50) svg('path',{d:'M'+u+' 0 v200',stroke:'#d5e1df','stroke-width':.7})
  for (let v=50;v<200;v+=50) svg('path',{d:'M0 '+v+' h300',stroke:'#d5e1df','stroke-width':.7})
  svg('text', {x:0, y:-5, class:'hint'}, 'X ' + box[0] + ' → ' + box[1] + ' mm')
  svg('text', {x:300, y:-5, class:'hint', 'text-anchor':'end'}, '↑ Y ' + box[3] + ' mm')
  svg('text', {x:0, y:214, class:'hint'}, '↙ 로봇 베이스 방향')
  svg('text', {x:300, y:214, class:'hint', 'text-anchor':'end'}, 'Y ' + box[2] + ' mm')
  for (const m of moves.slice(0,i)) {
    const row = byName.get(m.name)
    const hot = m === active
    const points = m.points.map(([x,y]) => (x-box[0])+','+(box[3]-y)).join(' ')
    const pos = {'text-anchor':'middle', x:row.x_mm-box[0], y:box[3]-row.y_mm, class:hot?'invert':''}
    svg('polygon', {points, class:hot?'hot':'', fill:hot?'#005e56':colours[row.read]})
    svg('text', {...pos, y:pos.y-1}, m.name)
    svg('text', {...pos, y:pos.y+10}, row.read + ' · ' + m.layer + '층')
  }
  const alternative = distanceProfile[i-1]
  if (alternative.different) {
    const [x,y] = alternative.far.xy
    const mark = { cx:1000*x-box[0], cy:box[3]-1000*y, r:17, fill:'none' }
    svg('circle', {...mark,stroke:'white','stroke-width':3.7})
    svg('circle', {...mark,stroke:'#a94800','stroke-width':2.1,'stroke-dasharray':'5 2'})
  }
  el('step').textContent = i+' / '+moves.length + '　' + active.name + ' · ' + active.layer + '층'
  el('routeInfo').replaceChildren()
  for (const [key,value] of [
    ['목표 반경', active.radius_mm.toFixed(0)+' mm'], ['탐색 시간', active.planning_ms.toFixed(0)+' ms'],
    ['이송 계획', active.carry_s.toFixed(2)+'초'], ['손목 6축 이동', active.wrist_deg.toFixed(1)+'°']
  ]) {
    const cell = node('span', key)
    cell.append(node('b', value))
    el('routeInfo').append(cell)
  }
  showStage(stage)
  el('candidateTitle').textContent = i + '번째 적재 · ' + active.name + ' 후보 비교'
  const valid = active.candidates.filter(t => !t.reject)
  const sites = new Set(valid.map(t => t.xy.join(',')))
  const chosen = valid.find(t => t.selected)
  const far = Math.max(...valid.map(t => Math.hypot(...t.xy)))
  const radius = Math.hypot(...chosen.xy)
  el('chosenDistance').textContent = sites.size === 1 ?
    '이 순번에서 검사한 경로 중 통과한 자리는 한 곳입니다.' :
    '이 순번에서는 ' + sites.size + '곳이 통과했습니다. ' + (Math.abs(far-radius) < .0001 ?
      '그중 가장 먼 자리에 놓았습니다.' :
      '가장 먼 후보는 반경 ' + Math.round(far*1000) + ' mm이고, 선택한 자리는 이보다 ' +
       Math.round((far-radius)*1000) + ' mm 가깝습니다.')
  el('previews').replaceChildren()
  for (const trial of active.candidates) {
    const row = node('tr', '')
    row.className = trial.selected ? 'picked' : trial.reject ? 'rejected' : ''
    if (trial.reject) row.title = trial.reject
    const fmt = (n, unit, digits) => n == null ? '–' : n.toFixed(digits)+unit
    for (const value of [verdict(trial), trial.xy.map(v=>Math.round(1000*v)).join(' · '),
      fmt(1000*Math.hypot(...trial.xy), ' mm', 0), trial.layer + '층', fmt(trial.travel, '°', 1),
      fmt(trial.wrist, '°', 1),
      fmt(trial.carry, '초', 2), fmt(trial.lower, '초', 2), fmt(trial.ms, ' ms', 0)]) {
      row.append(node('td', value))
    }
    el('previews').append(row)
  }
  el('inspect').onclick = () => {
    const r = byName.get(active.name)
    select(r, r.best)
    el('full').scrollIntoView({block:'center'})
  }
}
el('progress').max = moves.length
el('progress').value = moves.length
el('progress').oninput = updateMap
el('prev').onclick = () => { el('progress').stepDown(); updateMap() }
el('next').onclick = () => { el('progress').stepUp(); updateMap() }
updateMap()
