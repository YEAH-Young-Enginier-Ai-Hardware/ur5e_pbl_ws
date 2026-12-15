'use strict'
const el = id => document.getElementById(id)
const node = (tag, text) => {
  const element = document.createElement(tag)
  element.textContent = text
  return element
}
const { seed, rows, seconds } = window.feed
const count = filter => rows.filter(filter).length
const face = {top:'윗면', side:'옆면', bottom:'밑면', '-':'없음'}
const surface = row => row.on === 'deck' ? '팔레트' : row.on
const route = row => row.route === 'direct' ? '직행' : row.read + ' 버퍼'
const tag = letter => {
  const badge = node('i', letter)
  badge.className = letter
  return badge
}
const elapsed = Math.floor(seconds / 60) + '분 ' + seconds % 60 + '초'
el('experiment').textContent += ' · 시드 ' + seed
const metrics = [
  ['팔레트 적재', rows.length + ' / 18개'],
  ['라벨 일치', count(r => r.read === r.expected) + ' / 18개'],
  ['고정카메라 촬영', rows.reduce((a, r) => a + r.views, 0) + '장'],
  ['전체 작업 시간', elapsed],
]
for (const [title, amount] of metrics) {
  const metric = node('span', title)
  metric.append(node('strong', amount))
  el('summary').append(metric)
}
const layers = [...new Set(rows.map(r => r.layer))].sort()
const levels = layers.map(n => n + '층 ' + count(r => r.layer === n) + '개').join(' · ')
const scene = [
  ['팔레트', 'pallet.png', levels],
  ['뒤에서 보기', 'rear.png', '가운데 네 층으로 쌓은 상자 맨 위가 마지막에 적재한 B2입니다.'],
  ['위에서 보기', 'top.png', '300 × 200 mm 팔레트를 위에서 수직 투영했습니다. 일곱 위치의 맨 위 물체가 보입니다.'],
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
    ? item.name + ' · ' + item.read + ' 분류 · ' + label + ' · ' + item.layer + '층 적재'
    : '작업 완료 후 ' + label
  el('photo').alt = el('title').textContent
  el('caption').textContent = item
    ? info + '　' + route(item) + ' → ' + surface(item) + ' 위 · 지지 면적 ' + item.support_pct.toFixed(1) + '%'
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
  buttons.set(r, b)
  el('objects').append(b)
  const tr = document.createElement('tr')
  for (const value of [r.name, r.read, face[r.face], r.views + '장', route(r), r.layer, surface(r),
                       r.support_pct.toFixed(1) + '%', r.error_mm.toFixed(2) + ' mm',
                       r.tilt_deg.toFixed(2) + '°', r.edge_mm.toFixed(2) + ' mm']) {
    tr.append(node('td', value))
  }
  el('records').append(tr)
}
document.addEventListener('keydown', event => {
  if (event.ctrlKey || event.altKey || event.metaKey) return
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    event.preventDefault()
    select(selected, current + (event.key === 'ArrowRight' ? 1 : -1))
  } else if (event.key === 'Escape') select(null)
})
select(null)
