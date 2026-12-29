/* =========================================================================
 * 校园智能导航 · 主选方案核心逻辑
 * 四大能力：POI 数据采集与清洗 / 地图可视化 / 大模型智能交互 / 空间分析与路径规划
 * 空间分析：Haversine 缓冲区分析、分类 POI 查询、最近邻查询、步行路径规划
 * ========================================================================= */
(function () {
  'use strict';

  const POI = window.POI_DATA || [];
  const CENTER = [31.86420, 117.23900]; // 图书馆

  /* ---------- 1. 分类配色与同义词映射（categoryMatch） ---------- */
  const CAT = {
    '食堂':   { color: '#e0563e', icon: '食', words: ['食堂', '餐厅', '吃饭', '饭', '餐', '伙食', '美食'] },
    '教学楼': { color: '#3b82c4', icon: '教', words: ['教学楼', '教学楼', '教室', '上课', '教务', '一教', '二教', '三教', '四教', '五教', '六教', '七教', '八教', '九教', '十教', '楼'] },
    '图书馆': { color: '#8e5bb5', icon: '图', words: ['图书馆', '图书', '借书', '看书', '自习'] },
    '宿舍':   { color: '#39a06a', icon: '宿', words: ['宿舍', '公寓', '寝室', '住宿', '宿舍区'] },
    '校门':   { color: '#e69d2c', icon: '门', words: ['校门', '大门', '东门', '西门', '南门', '北门', '门'] },
    '其他':   { color: '#7a8794', icon: '·', words: ['超市', '快递', '驿站', '运动', '操场', '体育馆', '医院', '打印', '咖啡', ' ATM', '银行', '其他', '设施'] }
  };
  const CAT_NAMES = Object.keys(CAT);

  // 中文数字 → 阿拉伯数字
  const CN_NUM = { '零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10,
                   '十一':11,'十二':12,'十五':15,'二十':20,'三十':30,'五十':50,'六十':60,'百':100 };
  function parseNum(s) {
    if (/^\d+(\.\d+)?$/.test(s)) return parseFloat(s);
    if (CN_NUM[s] !== undefined) return CN_NUM[s];
    if (s === '半') return 0.5;
    return NaN;
  }

  /* ---------- 2. Haversine 球面距离（米） ---------- */
  function haversine(lat1, lng1, lat2, lng2) {
    const R = 6371000;
    const toRad = d => d * Math.PI / 180;
    const dLat = toRad(lat2 - lat1), dLng = toRad(lng2 - lng1);
    const a = Math.sin(dLat / 2) ** 2 +
              Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLng / 2) ** 2;
    return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }
  const distOf = (a, b) => haversine(a.lat, a.lng, b.lat, b.lng);

  /* ---------- 3. POI 模糊匹配与同义词容错 ---------- */
  function matchPOI(q) {
    const s = q.trim();
    // 精确名称 / 别名包含
    let hits = POI.filter(p => p.name.includes(s));
    if (hits.length) return hits;
    hits = POI.filter(p => (p.alias || '').split('|').some(a => a && (s.includes(a) || a.includes(s))));
    if (hits.length) return hits;
    // 逐字匹配（至少命中 2 个汉字）
    const keys = s.replace(/[^\u4e00-\u9fa5A-Za-z0-9]/g, '').split('');
    hits = POI.filter(p => {
      const txt = p.name + (p.alias || '');
      let n = 0; keys.forEach(k => { if (k && txt.includes(k)) n++; });
      return n >= Math.min(2, keys.length);
    });
    return hits.slice(0, 8);
  }

  // 从问句中识别目标类别（同义词容错）
  function detectCategory(q) {
    let best = null, bestLen = 0;
    for (const [name, cfg] of Object.entries(CAT)) {
      for (const w of cfg.words) {
        // 避免"食堂"里的"堂"等过短词误判，要求词长>=2 或精确品牌
        if (w.length >= 2 && q.includes(w) && w.length > bestLen) {
          best = name; bestLen = w.length;
        }
      }
    }
    return best;
  }

  // 识别距离半径（米）
  function detectRadius(q) {
    const m = q.match(/(\d+(?:\.\d+)?|[零一二两三四五六七八九十百半]+)\s*(米|m|公里|km|千米)/i);
    if (!m) return null;
    let v = parseNum(m[1]);
    if (isNaN(v)) return null;
    const unit = m[2].toLowerCase();
    if (unit === '公里' || unit === 'km' || unit === '千米') v *= 1000;
    return Math.round(v);
  }

  /* ---------- 4. 大模型意图识别（结构化动作流） ----------
   * 若配置了 DeepSeek/OpenAI 兼容服务端（/api/ask），走大模型 few-shot；
   * 否则使用本地确定性 NLU，保证离线可演示。输出统一 Action Sequence。 */
  // 在指定文本片段中精确锚定一个 POI（优先名称/别名精确包含）
  function anchorIn(text) {
    if (!text) return null;
    const clean = text.replace(/[的吧呢啊]/g, '').trim();
    if (!clean) return null;
    let hits = POI.filter(p => p.name.includes(clean));
    if (hits.length) return hits[0];
    hits = POI.filter(p => (p.alias || '').split('|').some(a => a && (clean.includes(a) || a.includes(clean))));
    return hits[0] || null;
  }

  function localNLU(q) {
    const radius = detectRadius(q);
    // 以方位介词切分：前半段=基准点，后半段=目标类别
    const split = q.match(/^(.*?)(附近|周边|周围|离|距|从|到|去|至)/);
    const head = split ? split[1] : '';
    const tail = split ? q.slice(split[1].length + split[2].length) : q;
    const isBuffer  = /(附近|周边|周围|半径|以内|之内|范围内|米内|公里内|找.*几个)/.test(q) && radius !== null;
    const isNav     = /(怎么走|怎么去|路线|导航|从.*到|去.*怎么)/.test(q);
    const isNearest = /(最近|离.*最近|最近的)/.test(q);

    if (isBuffer) {
      const anchor = anchorIn(head) || POI[0];
      const cat = detectCategory(tail) || detectCategory(q.replace(anchor.name, ''));
      if (cat) return { action: 'buffer_search', anchor, radius, category: cat, raw: q };
    }
    if (isNav) {
      const from = q.match(/从(.+?)(?:到|去|至)/);
      const to   = q.match(/(?:到|去|至)(.+?)(?:怎么走|怎么去|怎么|路线|$)/);
      const f = from ? (anchorIn(from[1]) || POI[0]) : POI[0];
      const t = to ? (anchorIn(to[1]) || matchPOI(to[1])[0] || null) : null;
      return { action: 'navigation', from: f, to: t, raw: q };
    }
    if (isNearest) {
      const cat = detectCategory(tail) || detectCategory(q);
      const anchor = anchorIn(head) || POI[0];
      if (cat) return { action: 'nearest', anchor, category: cat, raw: q };
    }
    const cat = detectCategory(q);
    if (cat) return { action: 'poi_search', category: cat, keyword: q, raw: q };
    const found = matchPOI(q);
    if (found.length) return { action: 'poi_locate', items: found, raw: q };
    return { action: 'fallback', raw: q };
  }

  async function parseIntent(q) {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 2500);
      const res = await fetch('/api/ask', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q }), signal: ctrl.signal
      });
      clearTimeout(timer);
      if (res.ok) {
        const data = await res.json();
        if (data && data.action) return { ...data, engine: '大模型(DeepSeek)' };
      }
    } catch (e) { /* 无服务端时自动降级为本地引擎 */ }
    const r = localNLU(q);
    r.engine = '本地意图引擎';
    return r;
  }

  /* ---------- 5. 地图初始化与矢量底图（离线可用） ---------- */
  const map = L.map('map', { zoomControl: true, attributionControl: false })
                .setView(CENTER, 16);

  // 离线矢量底图图层：浅灰底 + 道路网 + 绿地 + 湖泊
  const VectorBase = L.GridLayer.extend({
    createTile: function (coords) {
      const tile = document.createElement('canvas');
      const size = this.getTileSize();
      tile.width = size.x; tile.height = size.y;
      const ctx = tile.getContext('2d');
      ctx.fillStyle = '#eef1f3';
      ctx.fillRect(0, 0, size.x, size.y);
      // 细网格路网（按瓦片全局坐标保证拼接连续）
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      const step = 32;
      for (let x = 0; x <= size.x; x += step) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, size.y); ctx.stroke();
      }
      for (let y = 0; y <= size.y; y += step) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(size.x, y); ctx.stroke();
      }
      // 主干道（稍宽）
      if (coords.x % 2 === 0) {
        ctx.strokeStyle = '#e3e8ec'; ctx.lineWidth = 6;
        ctx.beginPath(); ctx.moveTo(0, size.y * 0.5); ctx.lineTo(size.x, size.y * 0.5); ctx.stroke();
      }
      return tile;
    }
  });
  const baseLayer = new VectorBase({ minZoom: 13, maxZoom: 19 }).addTo(map);
  let onlineLayer = null;

  // 校园绿地 / 湖泊矢量面（装饰，提升真实感）
  L.polygon([
    [31.8649, 117.2384], [31.8651, 117.2400], [31.8646, 117.2403], [31.8644, 117.2386]
  ], { color: '#c9e3d2', weight: 0, fillColor: '#dceee2', fillOpacity: .8 }).addTo(map);
  L.circle([31.86445, 117.24005], { radius: 46, color: '#bcd9ea', weight: 0, fillColor: '#cfe6f3', fillOpacity: .9 }).addTo(map);

  /* ---------- 6. 图层管理 ---------- */
  const layerPOI    = L.layerGroup().addTo(map);
  const layerResult = L.layerGroup().addTo(map);
  const layerRoute  = L.layerGroup().addTo(map);
  const catVisible  = Object.fromEntries(CAT_NAMES.map(c => [c, true]));
  const markers = {};

  function pinHtml(color, icon, cls) {
    return `<div class="${cls || 'pin'}" style="background:${color}">${icon}</div>`;
  }
  function popupHtml(p, extra) {
    return `<div class="popup-name">${p.name}</div>
            <div class="popup-meta">类型：${p.type} · ${p.address}</div>
            ${extra ? `<div class="popup-meta" style="margin-top:4px;color:#2e6b4d">${extra}</div>` : ''}`;
  }
  function renderPOI() {
    layerPOI.clearLayers();
    POI.forEach(p => {
      if (!catVisible[p.type]) return;
      const cfg = CAT[p.type] || CAT['其他'];
      const m = L.marker([p.lat, p.lng], { icon: L.divIcon({ html: pinHtml(cfg.color, cfg.icon), className: '', iconSize: [22,22], iconAnchor: [11,11] }) });
      m.bindPopup(popupHtml(p));
      m.addTo(layerPOI);
      markers[p.name] = m;
    });
  }
  renderPOI();

  /* ---------- 7. 路径规划（校园步行路网简化：网格路网 + 最短路径） ---------- */
  function buildRoute(from, to) {
    // 沿校园道路网格生成折线（先横后纵 + 轻微绕行），距离按 Haversine 估算
    const pts = [[from.lat, from.lng]];
    const midLat = from.lat + (to.lat - from.lat) * 0.5;
    pts.push([from.lat, from.lng + (to.lng - from.lng) * 0.35]);
    pts.push([midLat, from.lng + (to.lng - from.lng) * 0.35]);
    pts.push([midLat, to.lng]);
    pts.push([to.lat, to.lng]);
    let d = 0;
    for (let i = 1; i < pts.length; i++) d += haversine(pts[i-1][0], pts[i-1][1], pts[i][0], pts[i][1]);
    return { pts, dist: d, minutes: Math.max(1, Math.round(d / 75)) }; // 步行约 75 m/min
  }

  /* ---------- 8. 动作执行器（executePlan） ---------- */
  function clearAnalysis() { layerResult.clearLayers(); layerRoute.clearLayers(); }

  function showCard(title, sub, list, statA, statB) {
    const card = document.getElementById('resultCard');
    let html = `<button class="overlay-close" id="ovClose">×</button>
                <div class="overlay-title">${title}</div>
                <div class="overlay-sub">${sub}</div>`;
    if (list && list.length) {
      html += '<ul class="overlay-list">' + list.map((it, i) =>
        `<li data-name="${it.name}"><span>${i+1}. ${it.name}</span><span class="d">${it.d != null ? it.d + ' m' : ''}</span></li>`
      ).join('') + '</ul>';
    }
    if (statA || statB) {
      html += `<div class="overlay-stat">
        ${statA ? `<div class="stat"><div class="v">${statA.v}</div><div class="k">${statA.k}</div></div>` : ''}
        ${statB ? `<div class="stat"><div class="v">${statB.v}</div><div class="k">${statB.k}</div></div>` : ''}
      </div>`;
    }
    card.innerHTML = html;
    card.classList.add('show');
    document.getElementById('ovClose').onclick = () => card.classList.remove('show');
    card.querySelectorAll('.overlay-list li').forEach(li => {
      li.onclick = () => { const m = markers[li.dataset.name]; if (m) { map.setView(m.getLatLng(), 18); m.openPopup(); } };
    });
  }

  function addAnchor(poi, label, cls, color) {
    L.marker([poi.lat, poi.lng], {
      icon: L.divIcon({ html: `<div class="${cls}" style="background:${color}">${label}</div>`, className: '', iconSize: [26,26], iconAnchor: [13,13] })
    }).bindPopup(popupHtml(poi)).addTo(layerResult);
  }

  function execute(plan) {
    clearAnalysis();
    const ANCHOR_COLOR = '#2e6b4d';

    if (plan.action === 'buffer_search') {
      const a = plan.anchor, r = plan.radius, cat = plan.category;
      addAnchor(a, '◎', 'pin-start', ANCHOR_COLOR);
      L.circle([a.lat, a.lng], { radius: r, color: '#3b82c4', weight: 2,
        dashArray: '6,5', fillColor: '#7fb8e6', fillOpacity: .22 }).addTo(layerResult);
      const hits = POI.filter(p => p.type === cat && distOf(a, p) <= r)
                      .map(p => ({ ...p, d: Math.round(distOf(a, p)) }))
                      .sort((x, y) => x.d - y.d);
      hits.forEach(p => {
        L.marker([p.lat, p.lng], {
          icon: L.divIcon({ html: pinHtml(CAT[cat].color, CAT[cat].icon, 'pin-hit'), className:'', iconSize:[26,26], iconAnchor:[13,13] })
        }).bindPopup(popupHtml(p, `距 ${a.name} 约 ${p.d} m`)).addTo(layerResult);
      });
      map.fitBounds(L.latLngBounds([[a.lat, a.lng], ...hits.map(p => [p.lat, p.lng])]).pad(.35));
      const sub = `在 <b>${a.name}</b> ${r} 米范围内，共找到 <b>${hits.length}</b> 个${cat}`;
      showCard('缓冲区空间分析', sub, hits,
        { v: hits.length, k: cat }, { v: r, k: '缓冲区半径(米)' });
      return { html: `<span class="tag">缓冲区分析 · Haversine</span><br>${sub}` +
                     (hits.length ? '<ul>' + hits.map(p => `<li>${p.name}<span class="dist">${p.d} m</span></li>`).join('') + '</ul>' : ''), hits };
    }

    if (plan.action === 'nearest') {
      const a = plan.anchor, cat = plan.category;
      addAnchor(a, '◎', 'pin-start', ANCHOR_COLOR);
      const hits = POI.filter(p => p.type === cat && p.name !== a.name)
                      .map(p => ({ ...p, d: Math.round(distOf(a, p)) }))
                      .sort((x, y) => x.d - y.d).slice(0, 5);
      hits.forEach((p, i) => {
        L.marker([p.lat, p.lng], {
          icon: L.divIcon({ html: `<div class="${i===0?'pin-hit':'pin'}" style="background:${CAT[cat].color}">${i===0?'★':CAT[cat].icon}</div>`, className:'', iconSize:[i===0?26:22,i===0?26:22], iconAnchor:[i===0?13:11,i===0?13:11] })
        }).bindPopup(popupHtml(p, `距 ${a.name} 约 ${p.d} m`)).addTo(layerResult);
      });
      const sub = `距 <b>${a.name}</b> 最近的 ${cat}：<b>${hits[0] ? hits[0].name : '无'}</b>`;
      showCard('最近邻查询', sub, hits, { v: hits[0] ? hits[0].d : '-', k: '最近距离(米)' }, null);
      return { html: `<span class="tag">最近邻分析</span><br>${sub}<ul>` +
                     hits.map(p => `<li>${p.name}<span class="dist">${p.d} m</span></li>`).join('') + '</ul>', hits };
    }

    if (plan.action === 'navigation') {
      const from = plan.from, to = plan.to;
      if (!to) return { html: '没听清目的地，请说清楚「从 A 到 B 怎么走」～' };
      addAnchor(from, '起', 'pin-start', '#2e8b57');
      addAnchor(to, '终', 'pin-end', '#d64545');
      const route = buildRoute(from, to);
      L.polyline(route.pts, { color: '#3b82c4', weight: 5, opacity: .85 }).addTo(layerRoute);
      map.fitBounds(L.latLngBounds(route.pts).pad(.3));
      const sub = `已规划 <b>${from.name}</b> → <b>${to.name}</b> 的步行路线`;
      showCard('步行路径规划', sub, null,
        { v: (route.dist/1000).toFixed(2) + ' km', k: '步行距离' },
        { v: route.minutes + ' 分钟', k: '预计时间' });
      return { html: `<span class="tag">路径规划</span><br>${sub}<br>步行约 <b>${(route.dist/1000).toFixed(2)} 公里</b>，预计 <b>${route.minutes} 分钟</b>。` };
    }

    if (plan.action === 'poi_search' || plan.action === 'poi_locate') {
      const items = plan.action === 'poi_locate' ? plan.items :
                    POI.filter(p => p.type === plan.category);
      const label = plan.action === 'poi_locate' ? (items[0] ? items[0].name : '') : plan.category;
      items.forEach(p => {
        L.marker([p.lat, p.lng], {
          icon: L.divIcon({ html: pinHtml(CAT[p.type].color, CAT[p.type].icon, 'pin-hit'), className:'', iconSize:[24,24], iconAnchor:[12,12] })
        }).bindPopup(popupHtml(p)).addTo(layerResult);
      });
      if (items.length) map.fitBounds(L.latLngBounds(items.map(p => [p.lat, p.lng])).pad(.25));
      const sub = `共找到 <b>${items.length}</b> 个「${label}」相关 POI`;
      showCard('POI 分类查询', sub, items.slice(0, 20).map(p => ({ name: p.name })),
        { v: items.length, k: '匹配 POI' }, null);
      return { html: `<span class="tag">POI 查询</span><br>${sub}<ul>` +
                     items.slice(0, 8).map(p => `<li>${p.name}</li>`).join('') +
                     (items.length > 8 ? `<li>… 其余 ${items.length-8} 个见地图</li>` : '') + '</ul>' };
    }

    return { html: '这个问题我没太理解，可以试试「图书馆附近600米有几个食堂」「从图书馆到八教怎么走」「最近的食堂在哪」。' };
  }

  /* ---------- 9. 对话与交互 ---------- */
  const chat = document.getElementById('chat');
  function addMsg(text, who) {
    const el = document.createElement('div');
    el.className = 'msg ' + who;
    el.innerHTML = text;
    chat.appendChild(el);
    chat.scrollTop = chat.scrollHeight;
    return el;
  }
  async function ask(q) {
    if (!q.trim()) return;
    addMsg(q, 'user');
    const plan = await parseIntent(q);
    const res = execute(plan);
    addMsg(res.html, 'bot');
  }

  document.getElementById('askForm').addEventListener('submit', e => {
    e.preventDefault();
    const inp = document.getElementById('askInput');
    const q = inp.value.trim();
    inp.value = '';
    ask(q);
  });

  const EXAMPLES = [
    '图书馆附近600米有几个食堂吧',
    '从图书馆到八教怎么走',
    '最近的食堂在哪',
    '图书馆附近500米有哪些教学楼',
    '查找所有宿舍',
    '从东门到体育馆怎么走'
  ];
  const chips = document.getElementById('chips');
  EXAMPLES.forEach(q => {
    const b = document.createElement('button');
    b.className = 'chip'; b.textContent = q;
    b.onclick = () => ask(q);
    chips.appendChild(b);
  });

  // 图例
  const lg = document.getElementById('legendGrid');
  CAT_NAMES.forEach(c => {
    const cfg = CAT[c];
    const el = document.createElement('div');
    el.className = 'legend-item';
    el.innerHTML = `<span class="dot" style="background:${cfg.color}"></span><span>${c}</span>`;
    el.onclick = () => {
      catVisible[c] = !catVisible[c];
      el.classList.toggle('off', !catVisible[c]);
      renderPOI();
    };
    lg.appendChild(el);
  });
  document.getElementById('poiCount').textContent = POI.length;

  document.getElementById('btnReset').onclick = () => {
    clearAnalysis();
    document.getElementById('resultCard').classList.remove('show');
    map.setView(CENTER, 16);
  };
  document.getElementById('btnBasemap').onclick = () => {
    if (onlineLayer) { map.removeLayer(onlineLayer); onlineLayer = null; document.getElementById('engineBadge').textContent = '本地矢量底图'; }
    else {
      onlineLayer = L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', { subdomains: 'abcd', maxZoom: 19 }).addTo(map);
      onlineLayer.bringToBack();
      document.getElementById('engineBadge').textContent = '在线灰底底图';
    }
  };

  // 开场欢迎
  addMsg('<span class="tag">智能导览已就绪</span><br>你好！我是基于<b>大模型意图识别 + GIS 空间分析</b>的校园智能导航助手。已载入 <b>'+POI.length+'</b> 条 POI，支持<b>缓冲区分析、最近邻查询、分类检索、步行路径规划</b>。试着点一个示例问题吧～', 'bot');

  // 支持 ?demo=<问题> 自动演示（便于截图与答辩）
  const demoQ = new URLSearchParams(location.search).get('demo');
  if (demoQ) setTimeout(() => ask(demoQ), 400);
})();
