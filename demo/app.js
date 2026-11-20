/* 시연 페이지 (demo/index.html). 자료는 data.js의 window.DEMO_DATA
   (python -m memcliff export-demo, memcliff/demo_export.py). 외부 라이브러리 없음.
   글은 모두 textContent로 넣는다: 모델 출력에 "<" 같은 글자가 있어도 그대로 보인다. */
(function () {
  "use strict";

  var D = window.DEMO_DATA;
  var PAGE = 100;              // 목록에 한 번에 그리는 개수 (더 보기로 이어서)
  var TABS = ["browse", "compare", "lengths", "metrics"];

  function $(id) { return document.getElementById(id); }

  // 밝은 화면이 기본. 단추로 어두운 화면 (이 브라우저에만 기억, 못 하면 그냥 넘어감)
  var themeBtn = $("theme-toggle");
  function setTheme(dark, save) {
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    themeBtn.setAttribute("aria-pressed", dark ? "true" : "false");
    themeBtn.textContent = dark ? "밝은 화면" : "어두운 화면";
    if (save) { try { localStorage.setItem("memcliff-demo-theme", dark ? "dark" : "light"); } catch (e) { /* 없음 */ } }
  }
  var savedTheme = null;
  try { savedTheme = localStorage.getItem("memcliff-demo-theme"); } catch (e) { savedTheme = null; }
  setTheme(savedTheme === "dark", false);
  themeBtn.addEventListener("click", function () {
    setTheme(document.documentElement.getAttribute("data-theme") !== "dark", true);
  });

  var SCHEMA = 1;              // memcliff/demo_export.py의 SCHEMA와 같아야 한다
  if (!D || !D.trials || !D.tasks || D.schema !== SCHEMA) {
    if (D && D.schema !== SCHEMA) {
      $("load-error").textContent = "자료 파일(data.js)의 형식(" + D.schema + ")이 이 페이지(" + SCHEMA +
        ")와 다릅니다. python -m memcliff export-demo로 다시 만드세요.";
    }
    $("load-error").hidden = false;
    TABS.forEach(function (t) { $("view-" + t).hidden = true; });
    return;
  }
  var R = D.rules;

  // ---------------------------------------------------------------- 이름표
  var MODELS = {
    "llama31-8b-q4km": { name: "Llama 3.1 8B (Q4_K_M)", short: "Llama·Q4" },
    "llama31-8b-q8": { name: "Llama 3.1 8B (Q8_0)", short: "Llama·Q8" },
    "gemma3-12b-q4km": { name: "Gemma 3 12B (Q4_K_M)", short: "Gemma" }
  };
  var KVS = {
    "f16-f16": { name: "압축 없음", short: "압축 없음" },
    "q8_0-q8_0": { name: "8비트 압축", short: "8비트" },
    "q8_0-q4_0": { name: "K 8비트 · V 4비트", short: "K8·V4" },
    "q4_0-f16": { name: "K만 4비트", short: "K만 4비트" },
    "f16-q4_0": { name: "V만 4비트", short: "V만 4비트" },
    "q4_0-q4_0": { name: "4비트 압축", short: "4비트" }
  };
  var KV_ORDER = ["f16-f16", "q8_0-q8_0", "q8_0-q4_0", "q4_0-f16", "f16-q4_0", "q4_0-q4_0"];
  var SCENARIOS = {
    S1: "문장 (요리 재료)", S2: "숫자 7자리", S3: "해시 32자", S3c: "긴 문구 (해시와 비교용)",
    S6: "로그 속 IP 주소", S7: "숫자 7자리 (비슷한 문장 사이)"
  };
  var SC_ORDER = ["S1", "S2", "S3", "S3c", "S6", "S7"];
  var FAILURES = { partial: "일부만 맞은 값", wrong_value: "다른 값", refusal: "답하지 않음" };
  var DATA_LABEL = { reference: "기준 데이터", test: "사후 데이터" };
  var MONO_SCENARIOS = { S6: true };
  // 숫자 값은 쉼표·공백을 뺀 숫자만으로 문서와 비교한다 (memcliff/ask.py NUMBER_SCENARIOS)
  var NUMBER_SCENARIOS = { S2: true, S7: true };
  var NUMBER_COMPARE_NOTE = " (쉼표·공백 없이 비교)";
  function numberNote(sc) { return NUMBER_SCENARIOS[sc] ? NUMBER_COMPARE_NOTE : ""; }

  function modelName(id) { return MODELS[id] ? MODELS[id].name : id; }
  function modelShort(id) { return MODELS[id] ? MODELS[id].short : id; }
  function kvName(kv) { return (KVS[kv] ? KVS[kv].name + " · " : "") + kv; }
  function kvShort(kv) { return KVS[kv] ? KVS[kv].short : kv; }
  function scName(sc) { return SCENARIOS[sc] || sc; }
  function depthName(d) {
    var names = { "0": "맨 앞", "0.25": "1/4 지점", "0.5": "가운데", "0.75": "3/4 지점", "1": "맨 끝" };
    return names[String(d)] || Math.round(d * 100) + "% 지점";
  }
  function fmtInt(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ","); }
  function tokens(n) { return fmtInt(n) + "토큰"; }
  function pct(x) { return x === null || x === undefined ? "-" : (100 * x).toFixed(1) + "%"; }
  function pp(x) {
    if (x === null || x === undefined) return "-";
    var v = 100 * x;
    return (v >= 0 ? "+" : "") + v.toFixed(1) + "%p";
  }
  function ciText(ci, signed) {
    if (!ci || ci[0] === null || ci[0] === undefined) return "";
    var f = function (x) { var v = 100 * x; return (signed && v > 0 ? "+" : "") + v.toFixed(1); };
    return "[" + f(ci[0]) + ", " + f(ci[1]) + "]";
  }
  function conf3(x) { return x === null || x === undefined ? "-" : x.toFixed(3); }
  function rank(list, v) { var i = list.indexOf(v); return i < 0 ? list.length : i; }

  // ---------------------------------------------------------------- DOM 도우미
  function el(tag, attrs, kids) {
    var n = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) return;
        if (k === "class") n.className = v;
        else if (k === "text") n.textContent = v;
        else if (k === "style") n.setAttribute("style", v);
        else n.setAttribute(k, v === true ? "" : v);
      });
    }
    (kids || []).forEach(function (c) {
      if (c === null || c === undefined || c === false) return;
      n.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return n;
  }
  function badge(kind, text, title) { return el("span", { class: "badge " + kind, text: text, title: title }); }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }

  /* text 안의 정답(ans)과 모델이 답한 값(val)을 대소문자 무시로 찾아 표시한다.
     두 값이 같으면(맞은 답) 한 표시(both)로. 색만이 아니라 밑줄·점선 상자로도 구분. */
  function highlight(text, ans, val) {
    var terms = [];
    var a = (ans || "").toLowerCase(), v = (val || "").toLowerCase();
    if (a && v && a === v) terms.push({ t: a, cls: "both", title: "정답 = 모델이 답한 값" });
    else {
      if (a) terms.push({ t: a, cls: "ans", title: "정답" });
      if (v) terms.push({ t: v, cls: "val", title: "모델이 답한 값" });
    }
    var frag = document.createDocumentFragment();
    if (!terms.length) { frag.appendChild(document.createTextNode(text)); return frag; }
    var low = text.toLowerCase(), pos = 0;
    while (pos < text.length) {
      var best = null;
      terms.forEach(function (term) {
        var i = low.indexOf(term.t, pos);
        if (i >= 0 && (!best || i < best.i || (i === best.i && term.t.length > best.term.t.length))) {
          best = { i: i, term: term };
        }
      });
      if (!best) break;
      if (best.i > pos) frag.appendChild(document.createTextNode(text.slice(pos, best.i)));
      var end = best.i + best.term.t.length;
      frag.appendChild(el("mark", { class: best.term.cls, title: best.term.title }, [text.slice(best.i, end)]));
      pos = end;
    }
    if (pos < text.length) frag.appendChild(document.createTextNode(text.slice(pos)));
    return frag;
  }

  function legend() {
    return el("p", { class: "legend" }, [
      el("span", {}, [el("span", { class: "key-ans", text: "정답" }), " 굵은 밑줄"]),
      el("span", {}, [el("span", { class: "key-val", text: "모델이 답한 값" }), " 점선 상자"])
    ]);
  }

  /* 문서 조각: [{line, text, cut_left, cut_right}] -> 줄 번호가 붙은 블록 */
  function docBlock(segments, hitLine, ans, val, mono) {
    var box = el("div", { class: "doc" + (mono ? " mono" : "") });
    segments.forEach(function (s) {
      var txt = el("span", { class: "txt" });
      if (s.cut_left) txt.appendChild(el("span", { class: "cut", text: "… " }));
      txt.appendChild(highlight(s.text, ans, val));
      if (s.cut_right) txt.appendChild(el("span", { class: "cut", text: " …" }));
      var hit = s.line === hitLine;
      box.appendChild(el("div", { class: "row" + (hit ? " hit" : "") }, [
        el("span", { class: "no", text: (hit ? "▶ " : "") + s.line, title: "줄 " + s.line }), txt
      ]));
    });
    return box;
  }

  // ---------------------------------------------------------------- 판정 글 (ask 명령과 같은 말)
  function gradeBadge(r) {
    if (r.correct) return badge("ok", "✓ 맞음");
    return badge("bad", "✗ 틀림 · " + (FAILURES[r.failure] || r.failure));
  }
  /* warn: 시도는 t.check.warn, 설정별 답(results, f16, short)은 r.warn — 객체가 아니라 그 값을 넘긴다 */
  function warnBadge(warn) {
    if (warn === true) return badge("warn", "⚠ 경고");
    return badge("neutral", "경고 없음");
  }
  function verdictNode(c) {
    if (c.refusal) {
      return el("div", { class: "verdict refusal" }, ["⊘ 거절 (모델이 답하지 않음)" + (c.warn ? " · 경고" : "")]);
    }
    if (c.warn) {
      return el("div", { class: "verdict warn" }, ["⚠ 경고 — 틀렸을 수 있는 답",
        el("small", { text: "아래 ‘경고 뒤 할 일’을 순서대로 해 보세요." })]);
    }
    return el("div", { class: "verdict ok" }, ["✓ 경고 없음 (맞다는 보장은 아님)"]);
  }
  function stageRows(t) {
    var c = t.check, rows = [];
    var one;
    if (R.literal_scenarios.indexOf(t.scenario) < 0) one = [badge("neutral", "해당 없음"), "문장 질문은 값을 뽑지 않음"];
    else if (c.absent === null) one = [badge("neutral", "뽑은 값 없음"), "답에서 값을 찾지 못함"];
    else if (c.absent) one = [badge("warn", "⚠ 문서에 없음"), "모델이 답한 값 " + c.extracted + "이(가) 문서에 그대로 없음" + numberNote(t.scenario)];
    else one = [badge("ok", "✓ 문서에 있음"), "모델이 답한 값이 문서에 있음 (그 줄이 질문에 맞는 줄인지는 따로 확인)"];
    var two;
    if (c.confidence === null) two = [badge("neutral", "판정 못 함"), "확률을 받지 못함"];
    else if (c.low_confidence) two = [badge("warn", "⚠ 확신 낮음"), conf3(c.confidence) + " ≤ " + R.conf_threshold];
    else two = [badge("ok", "✓ 통과"), conf3(c.confidence) + " > " + R.conf_threshold];
    var three;
    if (c.over_reliable === null) {
      three = [badge("neutral", "표시 안 함"), t.rotation === "off" ? "회전을 끈 조건은 run1에서 재지 않아 표시하지 않음"
        : "run1에서 재지 않은 조건이라 표시하지 않음"];
    } else if (c.reliable_length === null) {
      three = [badge("warn", "신뢰 길이 없음"), "run1에서 이 조건은 성공률 90%에 든 길이가 없음"];
    } else if (c.over_reliable) {
      three = [badge("warn", "▲ 신뢰 길이 초과"), "측정된 신뢰 길이 초과 (" + fmtInt(t.length) + " > " + tokens(c.reliable_length) + ")"];
    } else {
      three = [badge("ok", "✓ 신뢰 길이 안"), fmtInt(t.length) + " ≤ " + tokens(c.reliable_length)];
    }
    three.push(el("span", { class: "grading note", text: " — 표시만, 경고에 넣지 않음" }));
    return el("ul", { class: "stages" }, [
      el("li", {}, [el("span", { class: "name", text: "1단계 문자열" }), el("span", { class: "desc" }, one)]),
      el("li", {}, [el("span", { class: "name", text: "2단계 확신도" }), el("span", { class: "desc" }, two)]),
      el("li", {}, [el("span", { class: "name", text: "3단계 길이" }), el("span", { class: "desc" }, three)])
    ]);
  }
  /* low: 시도의 check.low_confidence (반올림한 conf로 다시 판정하지 않는다) */
  function gauge(conf, lowConfidence) {
    var thr = R.conf_threshold;
    if (conf === null || conf === undefined) {
      return el("p", { class: "gauge-text", text: "확률을 받지 못해 확신도를 계산하지 못했습니다." });
    }
    var low = lowConfidence === true;
    var label = "확신도 " + conf3(conf) + ", 기준 " + thr + (low ? " 이하라 확신 낮음" : "보다 높아 통과");
    var w = Math.max(0, Math.min(1, conf)) * 100;
    return el("div", { class: "gauge-wrap" }, [
      el("div", { class: "gauge", role: "img", "aria-label": label }, [
        el("div", { class: "gauge-track" }, [
          el("div", { class: "gauge-fill" + (low ? " low" : ""), style: "width:" + w.toFixed(1) + "%" }),
          el("div", { class: "gauge-mark", style: "left:" + (thr * 100) + "%" }, [el("span", { text: "기준 " + thr })])
        ]),
        el("div", { class: "gauge-scale" }, [el("span", { text: "0 (모름)" }), el("span", { text: "0.5" }), el("span", { text: "1 (확실)" })])
      ]),
      el("p", { class: "gauge-text", text: conf3(conf) + " — " + (low ? "⚠ 확신 낮음 (" + thr + " 이하)" : "✓ 통과 (" + thr + "보다 높음)") })
    ]);
  }

  // ---------------------------------------------------------------- 필터 공통
  function uniq(list) {
    var seen = {}, out = [];
    list.forEach(function (v) { var k = String(v); if (!seen[k]) { seen[k] = true; out.push(v); } });
    return out;
  }
  /* defs: [{key, label, options: [[value, text], ...]}] -> <select>들. onChange(state) */
  function buildFilters(box, defs, state, onChange) {
    clear(box);
    var selects = {};
    defs.forEach(function (d) {
      var sel = el("select", { id: box.id + "-" + d.key });
      d.options.forEach(function (o) { sel.appendChild(el("option", { value: o[0], text: o[1] })); });
      sel.value = state[d.key] || "";
      sel.addEventListener("change", function () { state[d.key] = sel.value; onChange(); });
      selects[d.key] = sel;
      box.appendChild(el("label", { for: sel.id }, [d.label, sel]));
    });
    var reset = el("button", { type: "button", class: "reset", text: "거르기 지우기" });
    reset.addEventListener("click", function () {
      defs.forEach(function (d) { state[d.key] = d.initial || ""; selects[d.key].value = state[d.key]; });
      onChange();
    });
    box.appendChild(reset);
    return selects;
  }
  function allOption(list) { return [["", "전체"]].concat(list); }

  /* 목록 + 더 보기: items 중 앞에서 shown개를 그린다 */
  function renderList(listNode, moreBtn, items, shown, makeItem, currentId) {
    clear(listNode);
    var frag = document.createDocumentFragment();
    items.slice(0, shown).forEach(function (it) {
      var b = makeItem(it);
      if (b.getAttribute("data-id") === currentId) b.setAttribute("aria-current", "true");
      frag.appendChild(el("li", {}, [b]));
    });
    listNode.appendChild(frag);
    var left = items.length - shown;
    moreBtn.hidden = left <= 0;
    moreBtn.textContent = "더 보기 (" + fmtInt(Math.min(PAGE, left)) + "개 더, 남은 " + fmtInt(Math.max(0, left)) + "개)";
  }
  function markCurrent(listNode, id) {
    Array.prototype.forEach.call(listNode.querySelectorAll(".item"), function (b) {
      if (b.getAttribute("data-id") === id) b.setAttribute("aria-current", "true");
      else b.removeAttribute("aria-current");
    });
  }
  function showDetail(pane) {
    if (window.matchMedia && window.matchMedia("(max-width: 899px)").matches) {
      pane.scrollIntoView({ behavior: "auto", block: "start" });
    }
    pane.focus({ preventScroll: true });
  }
  function backButton(listNode) {
    var b = el("button", { type: "button", class: "back", text: "↑ 목록으로" });
    b.addEventListener("click", function () { listNode.scrollIntoView({ block: "start" }); });
    return b;
  }

  // ---------------------------------------------------------------- 둘러보기
  var trialById = {};
  D.trials.forEach(function (t) { trialById[t.id] = t; });
  var browse = { state: {}, shown: PAGE, items: [], current: null, ready: false };

  function grade(t) {
    if (t.correct) return "ok";
    return t.failure === "refusal" ? "refusal" : "wrong";
  }
  function browseDefs() {
    var tr = D.trials;
    var defs = [];
    var datas = uniq(tr.map(function (t) { return t.data; }));
    if (datas.length > 1) {
      defs.push({ key: "data", label: "데이터", options: allOption(datas.map(function (d) { return [d, DATA_LABEL[d] || d]; })) });
    }
    defs.push({ key: "model", label: "모델", options: allOption(uniq(tr.map(function (t) { return t.model_id; })).map(function (m) { return [m, modelName(m)]; })) });
    defs.push({ key: "kv", label: "압축", options: allOption(uniq(tr.map(function (t) { return t.kv; }))
      .sort(function (a, b) { return rank(KV_ORDER, a) - rank(KV_ORDER, b); }).map(function (k) { return [k, kvName(k)]; })) });
    defs.push({ key: "scenario", label: "질문 종류", options: allOption(uniq(tr.map(function (t) { return t.scenario; }))
      .sort(function (a, b) { return rank(SC_ORDER, a) - rank(SC_ORDER, b); }).map(function (s) { return [s, scName(s)]; })) });
    defs.push({ key: "length", label: "문서 길이", options: allOption(uniq(tr.map(function (t) { return t.length; }))
      .sort(function (a, b) { return a - b; }).map(function (n) { return [String(n), tokens(n)]; })) });
    defs.push({ key: "grade", label: "맞고 틀림 (채점)", options: allOption([["ok", "맞음"], ["bad", "틀림 (모두)"], ["wrong", "틀림 · 값을 답함"], ["refusal", "틀림 · 답하지 않음"]]) });
    defs.push({ key: "warn", label: "경고", options: allOption([["warn", "경고 있음"], ["none", "경고 없음"]]) });
    return defs;
  }
  function browseMatch(t, s) {
    if (s.data && t.data !== s.data) return false;
    if (s.model && t.model_id !== s.model) return false;
    if (s.kv && t.kv !== s.kv) return false;
    if (s.scenario && t.scenario !== s.scenario) return false;
    if (s.length && String(t.length) !== s.length) return false;
    var g = grade(t);
    if (s.grade === "ok" && g !== "ok") return false;
    if (s.grade === "bad" && g === "ok") return false;
    if ((s.grade === "wrong" || s.grade === "refusal") && g !== s.grade) return false;
    if (s.warn === "warn" && !t.check.warn) return false;
    if (s.warn === "none" && t.check.warn) return false;
    return true;
  }
  function trialItem(t) {
    var value = t.check.extracted !== null ? t.check.extracted : t.output.trim();
    return el("button", { type: "button", class: "item", "data-id": t.id }, [
      el("span", { class: "badges" }, [gradeBadge(t), warnBadge(t.check.warn), t.data !== "reference" ? badge("src", DATA_LABEL[t.data]) : null]),
      el("span", { class: "meta", text: modelShort(t.model_id) + " · " + kvShort(t.kv) + " · " + scName(t.scenario) + " · " + tokens(t.length) }),
      el("span", { class: "preview", text: "답: " + (value || "(빈 답)") })
    ]);
  }
  function applyBrowse(keepShown) {
    var s = browse.state;
    browse.items = D.trials.filter(function (t) { return browseMatch(t, s); });
    if (!keepShown) browse.shown = PAGE;
    var nWarn = browse.items.filter(function (t) { return t.check.warn; }).length;
    var nBad = browse.items.filter(function (t) { return !t.correct; }).length;
    $("browse-count").textContent = "시도 " + fmtInt(D.trials.length) + "개 중 " + fmtInt(browse.items.length) +
      "개 (틀린 답 " + fmtInt(nBad) + "개, 경고 " + fmtInt(nWarn) + "개)" +
      (browse.items.length > browse.shown ? " — 앞의 " + fmtInt(browse.shown) + "개를 보여 줌" : "");
    renderList($("browse-list"), $("browse-more"), browse.items, browse.shown, trialItem, browse.current);
  }
  function quickViews(selects) {
    var box = el("div", { class: "legend", role: "group", "aria-label": "빠른 보기" }, [el("span", { text: "빠른 보기:" })]);
    [["경고가 잡은 오답", "bad", "warn"], ["놓친 오답 (경고 없음)", "bad", "none"], ["괜한 경고 (맞았는데 경고)", "ok", "warn"]]
      .forEach(function (q) {
        var b = el("button", { type: "button", class: "reset", text: q[0] });
        b.addEventListener("click", function () {
          browse.state.grade = q[1]; browse.state.warn = q[2];
          selects.grade.value = q[1]; selects.warn.value = q[2];
          applyBrowse();
        });
        box.appendChild(b);
      });
    return box;
  }
  function initBrowse() {
    var box = $("browse-filters");
    var selects = buildFilters(box, browseDefs(), browse.state, function () { applyBrowse(); });
    box.parentNode.insertBefore(quickViews(selects), box.nextSibling);
    $("browse-list").addEventListener("click", function (e) {
      var b = e.target.closest(".item");
      if (b) selectTrial(b.getAttribute("data-id"), true);
    });
    $("browse-more").addEventListener("click", function () { browse.shown += PAGE; applyBrowse(true); });
    applyBrowse();
    browse.ready = true;
    // 넓은 화면: 처음부터 한 시도를 보여 준다 (압축해서 틀렸고 경고가 붙었으며, 압축 없이는 맞은 것)
    if (wide()) {
      var show = D.trials.filter(function (t) { return !t.correct && t.check.warn && t.f16 && t.f16.correct && t.short && t.short.correct; })[0] ||
        D.trials.filter(function (t) { return !t.correct && t.check.warn; })[0] || D.trials[0];
      if (show) selectTrial(show.id, false);
    }
  }
  function wide() { return !!(window.matchMedia && window.matchMedia("(min-width: 900px)").matches); }
  function selectTrial(id, scroll) {
    var t = trialById[id];
    if (!t) return;
    browse.current = id;
    markCurrent($("browse-list"), id);
    var pane = $("browse-detail");
    clear(pane);
    pane.appendChild(backButton($("browse-list")));
    pane.appendChild(renderTrial(t));
    if (scroll) showDetail(pane);
  }

  /* 같은 길이의 값(숫자·해시·IP)이 정답과 몇 글자 다른지: 다른 글자를 점선 상자로 */
  function charDiff(value, answer) {
    if (!value || !answer) return null;
    var v = value.toLowerCase(), a = answer.toLowerCase();
    if (v === a || v.length !== a.length || v.length > 64) return null;
    var n = 0, line = el("span", { class: "answer-text" });
    for (var i = 0; i < v.length; i++) {
      if (v[i] === a[i]) line.appendChild(document.createTextNode(value[i]));
      else { n++; line.appendChild(el("mark", { class: "val", title: (i + 1) + "번째 글자: 정답은 " + answer[i] }, [value[i]])); }
    }
    return el("p", { class: "grading" }, ["정답과 다른 글자 " + n + "개 (" + v.length + "글자 중): ", line]);
  }

  /* "값이 든 줄 N개" 또는 처음 몇 줄만 보일 때 "값이 든 줄 총 N개 중 처음 k개" (ask와 같은 말) */
  function evidenceCount(t) {
    var shown = t.evidence.length, total = t.evidence_total;
    return total > shown ? "값이 든 줄 총 " + fmtInt(total) + "개 중 처음 " + shown + "개"
      : "값이 든 줄 " + fmtInt(total) + "개";
  }
  /* 근거 줄이 없는 까닭: 1단계 결과(c.absent)에 맞춘다. S3c는 문장부호·띄어쓰기를 무시하고 비교하므로
     문서에 있다(absent === false)고 나와도 그대로 적힌 줄이 없을 수 있다 */
  function noEvidenceText(t) {
    var c = t.check;
    if (R.literal_scenarios.indexOf(t.scenario) < 0) return "문장 질문은 값을 뽑지 않아 근거 줄이 없습니다.";
    if (c.extracted === null) return "답에서 값을 뽑지 못해 근거 줄이 없습니다.";
    if (c.absent === true) return "모델이 답한 값 " + c.extracted + "이(가) 문서에 없어" + numberNote(t.scenario) + " 근거 줄이 없습니다.";
    return "문장부호·띄어쓰기를 무시하면 문서에 있으나, 그대로 적힌 줄은 찾지 못했습니다.";
  }

  function resultBlock(r, emptyText) {
    if (!r) return [el("p", { class: "small", text: emptyText })];
    var value = r.extracted !== null && r.extracted !== undefined ? r.extracted : r.output.trim();
    return [
      el("p", { class: "answer-text", text: value || "(빈 답)" }),
      el("p", { class: "badges" }, [gradeBadge(r), warnBadge(r.warn)]),
      el("p", { class: "small", text: "확신도 " + conf3(r.confidence) + (r.run_id ? " · " + r.run_id : "") })
    ];
  }

  function renderTrial(t) {
    var task = D.tasks[t.task];
    var c = t.check;
    var art = el("article", { class: "trial", "aria-label": "시도 자세히" });
    art.appendChild(verdictNode(c));
    var where = [badge("src", DATA_LABEL[t.data] || t.data), " " + t.run_id + " · " + t.job + (t.rotation === "off" ? " · 회전 끔" : "")];
    art.appendChild(el("dl", { class: "setting" }, [
      el("dt", { text: "모델" }), el("dd", { text: modelName(t.model_id) }),
      el("dt", { text: "압축" }), el("dd", { text: kvName(t.kv) }),
      el("dt", { text: "질문 종류" }), el("dd", { text: scName(t.scenario) }),
      el("dt", { text: "문서 길이" }), el("dd", { text: tokens(t.length) }),
      el("dt", { text: "바늘 위치" }), el("dd", { text: depthName(t.depth) + " · 반복 " + t.rep }),
      el("dt", { text: "자료" }), el("dd", {}, where)
    ]));

    art.appendChild(el("h3", { text: "질문" }));
    art.appendChild(el("p", { class: "question", lang: "en", text: task.question }));
    var out = el("p", { class: "answer-text" });
    out.appendChild(highlight(t.output.trim() || "(빈 답)", null, c.extracted));
    art.appendChild(el("div", { class: "pair" }, [
      el("div", { class: "box" }, [el("h4", { text: "모델의 답" }), out,
        el("p", { class: "small grading" }, ["뽑은 값: ", c.extracted !== null ? el("code", { text: c.extracted })
          : (R.literal_scenarios.indexOf(t.scenario) < 0 ? "문장 질문이라 뽑지 않음" : "없음")])]),
      el("div", { class: "box" }, [el("h4", { text: "정답" }), el("p", { class: "answer-text", text: task.answer })])
    ]));
    art.appendChild(el("p", { class: "grading" }, ["채점: ", gradeBadge(t),
      el("span", { class: "note", text: " (정답을 아는 실험이라 보이는 줄입니다. 실제로 쓸 때는 아래 확인만 보입니다.)" })]));
    var diff = charDiff(c.extracted, task.answer);
    if (diff) art.appendChild(diff);

    art.appendChild(el("h3", { text: "확신도" }));
    art.appendChild(gauge(c.confidence, c.low_confidence));

    art.appendChild(el("h3", { text: "세 단계 확인" }));
    art.appendChild(stageRows(t));

    art.appendChild(el("h3", { text: "근거 줄" }));
    var mono = !!MONO_SCENARIOS[t.scenario];
    if (t.evidence.length) {
      art.appendChild(el("p", { class: "small", text: evidenceCount(t) + ", 모델이 답한 값이 들어 있는 줄과 그 앞뒤 줄입니다(▶가 그 줄, 긴 줄은 값 둘레만). 이 줄이 질문에 맞는 줄인지 보세요." }));
      art.appendChild(legend());
      t.evidence.forEach(function (e) { art.appendChild(docBlock(e.lines, e.line, task.answer, c.extracted, mono)); });
    } else {
      art.appendChild(el("p", { class: "guide-none", text: noEvidenceText(t) }));
    }

    art.appendChild(el("h3", { text: "문서 발췌" }));
    var ex = task.excerpt;
    art.appendChild(el("p", { class: "small", text: ex.found
      ? "정답이 숨겨진 곳(바늘 문장) 앞뒤 약 " + fmtInt(R.excerpt_chars) + "자입니다. 문서 전체는 " + fmtInt(ex.doc_chars) + "자, " + fmtInt(ex.doc_lines) + "줄입니다."
      : "문서에서 정답 글자를 찾지 못해 앞부분을 보여 줍니다." }));
    art.appendChild(legend());
    art.appendChild(docBlock(ex.lines, ex.needle_line, task.answer, c.extracted, mono));

    art.appendChild(el("h3", { text: "경고 뒤 할 일" }));
    if (c.warn && t.guidance.length) {
      art.appendChild(el("ul", { class: "guide" }, t.guidance.map(function (g) { return el("li", { text: g }); })));
      art.appendChild(el("p", { class: "small", text: "같은 설정으로 다시 물어보라는 안내는 하지 않습니다: 같은 설정이면 같은 답이 나옵니다." }));
    } else {
      art.appendChild(el("p", { class: "guide-none", text: "경고가 없어 따로 할 일은 없습니다. (경고가 없어도 틀릴 수 있습니다.)" }));
    }

    art.appendChild(el("h3", { text: "다른 설정이었다면" }));
    var f16Empty = t.kv === "f16-f16" ? "이 시도가 이미 압축 없음입니다." : "같은 과제의 압축 없음 기록이 없습니다.";
    var shortEmpty = t.length <= R.short_length ? "이 문서가 이미 " + tokens(R.short_length) + " 이하입니다." : "같은 설정의 짧은 문서 기록이 없습니다.";
    art.appendChild(el("div", { class: "alts" }, [
      el("div", { class: "box alt" }, [el("h4", { text: "압축 없이 (f16-f16), 같은 문서" })].concat(resultBlock(t.f16, f16Empty))),
      el("div", { class: "box alt" }, [el("h4", { text: "짧은 문서였다면 (" + tokens(R.short_length) + ", 같은 바늘·위치·반복, 같은 압축)" })].concat(resultBlock(t.short, shortEmpty)))
    ]));
    var go = el("button", { type: "button", class: "linkbtn", text: "같은 질문, 다른 설정에서 모두 보기 →" });
    go.addEventListener("click", function () { openCompare(t.task); });
    art.appendChild(go);
    return art;
  }

  // ---------------------------------------------------------------- 같은 질문, 다른 설정
  /* 질문 순서: 압축 없이는 맞았는데 압축해서 틀린 것, 짧은 문서였다면 모두 맞은 것을 앞에 (그다음 자료 순서) */
  function interest(task) {
    var f16 = task.results.filter(function (r) { return r.kv === "f16-f16"; })[0];
    var wrong = task.results.some(function (r) { return !r.correct; });
    var shortRight = task.short_results && task.short_results.length &&
      task.short_results.every(function (r) { return r.correct; });
    return (f16 && f16.correct && wrong ? 2 : 0) + (shortRight && wrong ? 1 : 0);
  }
  var taskOrder = uniq(D.trials.map(function (t) { return t.task; }));
  taskOrder = taskOrder.map(function (id, i) { return { id: id, i: i, s: interest(D.tasks[id]) }; })
    .sort(function (a, b) { return b.s - a.s || a.i - b.i; }).map(function (x) { return x.id; });
  var compare = { state: { split: "split" }, shown: PAGE, items: [], current: null, ready: false };

  function isSplit(task) {
    var all = task.results.concat(task.short_results || []);
    var right = all.some(function (r) { return r.correct; }), wrong = all.some(function (r) { return !r.correct; });
    return right && wrong;
  }
  function compareDefs() {
    var ts = taskOrder.map(function (id) { return D.tasks[id]; });
    return [
      { key: "model", label: "모델", options: allOption(uniq(ts.map(function (t) { return t.model_id; })).map(function (m) { return [m, modelName(m)]; })) },
      { key: "scenario", label: "질문 종류", options: allOption(uniq(ts.map(function (t) { return t.scenario; }))
        .sort(function (a, b) { return rank(SC_ORDER, a) - rank(SC_ORDER, b); }).map(function (s) { return [s, scName(s)]; })) },
      { key: "length", label: "문서 길이", options: allOption(uniq(ts.map(function (t) { return t.length; }))
        .sort(function (a, b) { return a - b; }).map(function (n) { return [String(n), tokens(n)]; })) },
      { key: "split", label: "보기", initial: "split", options: [["split", "설정마다 답이 갈린 질문"], ["", "전체"]] }
    ];
  }
  function compareMatch(task, s) {
    if (s.model && task.model_id !== s.model) return false;
    if (s.scenario && task.scenario !== s.scenario) return false;
    if (s.length && String(task.length) !== s.length) return false;
    if (s.split === "split" && !isSplit(task)) return false;
    return true;
  }
  function taskItem(task) {
    var marks = task.results.map(function (r) { return kvShort(r.kv) + (r.correct ? " ✓" : " ✗"); }).join(" · ");
    return el("button", { type: "button", class: "item", "data-id": task.id }, [
      el("span", { class: "meta", text: modelShort(task.model_id) + " · " + scName(task.scenario) + " · " + tokens(task.length) + " · " + depthName(task.depth) }),
      el("span", { class: "marks", text: marks }),
      el("span", { class: "preview", lang: "en", text: task.question })
    ]);
  }
  function applyCompare(keepShown) {
    compare.items = taskOrder.map(function (id) { return D.tasks[id]; }).filter(function (t) { return compareMatch(t, compare.state); });
    if (!keepShown) compare.shown = PAGE;
    $("compare-count").textContent = "질문 " + fmtInt(taskOrder.length) + "개 중 " + fmtInt(compare.items.length) + "개" +
      (compare.items.length > compare.shown ? " — 앞의 " + fmtInt(compare.shown) + "개를 보여 줌" : "");
    renderList($("compare-list"), $("compare-more"), compare.items, compare.shown, taskItem, compare.current);
  }
  function initCompare() {
    buildFilters($("compare-filters"), compareDefs(), compare.state, function () { applyCompare(); });
    $("compare-list").addEventListener("click", function (e) {
      var b = e.target.closest(".item");
      if (b) selectTask(b.getAttribute("data-id"), true);
    });
    $("compare-more").addEventListener("click", function () { compare.shown += PAGE; applyCompare(true); });
    applyCompare();
    compare.ready = true;
    if (wide() && compare.items.length && !compare.current) selectTask(compare.items[0].id, false);
  }
  function selectTask(id, scroll) {
    var task = D.tasks[id];
    if (!task) return;
    compare.current = id;
    markCurrent($("compare-list"), id);
    var pane = $("compare-detail");
    clear(pane);
    pane.appendChild(backButton($("compare-list")));
    pane.appendChild(renderTask(task));
    if (scroll) showDetail(pane);
  }
  function openCompare(id) {
    showTab("compare");
    selectTask(id, false);
    $("compare-detail").scrollIntoView({ block: "start" });
  }
  function renderTask(task) {
    var art = el("article", { "aria-label": "같은 질문, 설정별 답" });
    art.appendChild(el("dl", { class: "setting" }, [
      el("dt", { text: "모델" }), el("dd", { text: modelName(task.model_id) }),
      el("dt", { text: "질문 종류" }), el("dd", { text: scName(task.scenario) }),
      el("dt", { text: "문서 길이" }), el("dd", { text: tokens(task.length) }),
      el("dt", { text: "바늘 위치" }), el("dd", { text: depthName(task.depth) + " · 반복 " + task.rep })
    ]));
    art.appendChild(el("h3", { text: "질문" }));
    art.appendChild(el("p", { class: "question", lang: "en", text: task.question }));
    art.appendChild(el("div", { class: "box" }, [el("h4", { text: "정답" }), el("p", { class: "answer-text", text: task.answer })]));

    var hasShort = task.short_results !== null;
    var nRight = task.results.filter(function (r) { return r.correct; }).length;
    var line = "이 문서(" + tokens(task.length) + "): 설정 " + task.results.length + "개 중 " + nRight + "개 맞음";
    if (hasShort) {
      var sr = task.short_results.filter(function (r) { return r.correct; }).length;
      line += " · 짧은 문서(" + tokens(R.short_length) + "): " + task.short_results.length + "개 중 " + sr + "개 맞음";
    }
    art.appendChild(el("h3", { text: "설정별 답" }));
    art.appendChild(el("p", { class: "grading", text: line }));
    if (!hasShort) {
      art.appendChild(el("p", { class: "small", text: "이 문서가 이미 " + tokens(R.short_length) + " 이하라 ‘짧은 문서였다면’ 비교는 없습니다." }));
    }
    var cards = el("div", { class: "results" });
    task.results.forEach(function (r) {
      var short = null;
      if (hasShort) {
        short = task.short_results.filter(function (s) { return s.run_id === r.run_id && s.kv === r.kv && s.rotation === r.rotation; })[0] || null;
      }
      var head = el("h4", {}, [kvName(r.kv), " ",
        el("span", { class: "badges" }, [r.kv === "f16-f16" ? badge("neutral", "기준점") : null,
          badge("src", DATA_LABEL[r.data] || r.data), r.rotation === "off" ? badge("neutral", "회전 끔") : null])]);
      var halves = el("div", { class: "halves" + (hasShort ? "" : " one") }, [
        el("div", { class: "half" }, [el("span", { class: "cap", text: "이 문서 (" + tokens(task.length) + ")" })].concat(resultBlock(r, ""))),
        hasShort ? el("div", { class: "half" }, [el("span", { class: "cap", text: "짧은 문서였다면 (" + tokens(R.short_length) + ")" })]
          .concat(resultBlock(short, "기록 없음"))) : null
      ]);
      var card = el("div", { class: "result-card" + (r.kv === "f16-f16" ? " base" : "") }, [head, halves]);
      if (r.trial && trialById[r.trial]) {
        var b = el("button", { type: "button", class: "linkbtn", text: "이 답 자세히 (근거 줄·확인) →" });
        b.addEventListener("click", function () { showTab("browse"); selectTrial(r.trial, true); });
        card.appendChild(b);
      }
      cards.appendChild(card);
    });
    art.appendChild(cards);
    return art;
  }

  // ---------------------------------------------------------------- 두 길이
  var lengthsState = { model: "" };
  var SCALE = Math.max(131072, R.max_length);
  function pos(n) { return (100 * Math.max(0, Math.min(SCALE, n)) / SCALE).toFixed(2) + "%"; }
  function relText(rel) {
    if (rel.length === null) return "없음 (가장 짧은 길이에서도 90% 미만)";
    var t = tokens(rel.length);
    if (rel.length >= R.max_length && !rel.stop_reason) t += " (끝까지)";
    if (rel.censored) t += " (메모리 부족으로 더 길게 재지 못함)";
    return t;
  }
  function fitText(fit) {
    if (!fit) return "자료 없음";
    var t = fit.capped ? tokens(fit.doc_length) + " 이상" : tokens(fit.doc_length);
    return fit.extrapolated ? t + " (측정 범위 밖으로 늘려 계산)" : t;
  }
  /* run1에서 믿을 수 있는 길이를 잰 질문 종류 (이 설정의 reliable 줄) */
  function measuredText(row) {
    return row.reliable.map(function (rel) { return scName(rel.scenario); }).join(", ");
  }
  function hasGap(row) {
    return row.reliable.some(function (rel) { return rel.length === null || rel.length < row.fit.doc_length; });
  }
  function lrow(label, cls, value, lo, hi, text, title) {
    var track = el("div", { class: "ltrack", role: "img", "aria-label": label + ": " + text });
    if (value !== null && value !== undefined) track.appendChild(el("div", { class: "lbar " + cls, style: "width:" + pos(value) }));
    if (lo !== null && hi !== null && lo !== undefined && hi !== undefined && hi > lo) {
      track.appendChild(el("div", { class: "lrange", style: "left:" + pos(lo) + ";width:calc(" + pos(hi) + " - " + pos(lo) + ")", title: title }));
    }
    return el("div", { class: "lrow" }, [el("div", { class: "llabel", text: label }), track, el("div", { class: "lvalue", text: text })]);
  }
  function axis() {
    var ticks = el("div", { class: "ticks" });
    [0, 32768, 65536, 98304, 131072].forEach(function (n) {
      if (n <= SCALE) ticks.appendChild(el("span", { style: "left:" + pos(n), text: n === 0 ? "0" : Math.round(n / 1024) + "K" }));
    });
    return el("div", { class: "laxis", "aria-hidden": "true" }, [el("div", { class: "spacer" }), ticks, el("div", { class: "spacer" })]);
  }
  function renderLengths() {
    var body = $("lengths-body");
    clear(body);
    D.lengths.filter(function (row) { return !lengthsState.model || row.model_id === lengthsState.model; }).forEach(function (row) {
      var block = el("div", { class: "lblock" }, [el("h3", { text: modelName(row.model_id) + " — " + kvName(row.kv) })]);
      block.appendChild(axis());
      var fit = row.fit;
      block.appendChild(lrow("들어가는 길이 (" + R.fit_gpu_gib + " GiB GPU, 계산)", "fit", fit ? fit.doc_length : null,
        fit ? fit.lo : null, fit ? fit.hi : null, fitText(fit),
        fit && fit.lo !== null ? "여유 메모리 " + R.reserve_range_gib[1] + "~" + R.reserve_range_gib[0] + " GiB: " + tokens(fit.lo) + "~" + tokens(fit.hi) : null));
      var gaps = [];
      row.reliable.forEach(function (rel) {
        var lo = rel.reliable_lo === null ? 0 : rel.reliable_lo;
        block.appendChild(lrow("믿을 수 있는 길이 · " + scName(rel.scenario), "rel", rel.length, lo, rel.reliable_hi,
          relText(rel), "95% 구간: " + (rel.reliable_lo === null ? "없음" : tokens(rel.reliable_lo)) + "~" + (rel.reliable_hi === null ? "없음" : tokens(rel.reliable_hi))));
        if (fit && (rel.length === null || rel.length < fit.doc_length)) {
          gaps.push(scName(rel.scenario) + " " + (rel.length === null ? "모든 길이" : fmtInt(rel.length) + "토큰 초과 ~ " + tokens(fit.doc_length)));
        }
      });
      if (!row.reliable.length) block.appendChild(el("p", { class: "small", text: "이 설정의 믿을 수 있는 길이는 run1에서 재지 않았습니다." }));
      var measured = measuredText(row);
      if (fit && gaps.length) {
        block.appendChild(el("p", { class: "lnote", text: "⚠ 들어가지만 믿기 어려운 구간 — " + gaps.join(" / ") + " (잰 질문 종류: " + measured + ")" }));
      } else if (fit && row.reliable.length) {
        block.appendChild(el("p", { class: "lnote fine", text: "✓ 잰 질문 종류(" + measured + ")에서는 들어가는 길이 안쪽이 모두 믿을 수 있는 길이 안입니다. 재지 않은 질문 종류는 알 수 없습니다." }));
      }
      body.appendChild(block);
    });
  }
  function initLengths() {
    $("gib-1").textContent = R.fit_gpu_gib;
    $("gib-2").textContent = R.fit_gpu_gib;
    var lg = $("lengths-legend");
    clear(lg);
    lg.appendChild(el("span", {}, [el("span", { class: "lkey fit" }), "들어가는 길이 (계산: 여유 메모리 " + R.reserve_gib + " GiB, 가는 선은 " + R.reserve_range_gib[0] + "~" + R.reserve_range_gib[1] + " GiB 범위)"]));
    lg.appendChild(el("span", {}, [el("span", { class: "lkey rel" }), "믿을 수 있는 길이 (측정: 정답률 " + Math.round(R.reliable_threshold * 100) + "% 이상, 가는 선은 95% 구간)"]));
    lg.appendChild(el("span", { text: "“끝까지” = 실험한 가장 긴 문서(" + tokens(R.max_length) + ")까지 " + Math.round(R.reliable_threshold * 100) + "% 이상" }));
    var gapRows = D.lengths.filter(function (row) { return row.fit && hasGap(row); });
    var sum = $("lengths-summary");
    sum.textContent = "잰 질문 종류에서 보면, 모델·압축 설정 " + D.lengths.length + "개 중 " + gapRows.length +
      "개는 들어가지만 믿기 어려운 구간이 있습니다" +
      (gapRows.length ? ": " + gapRows.map(function (r) { return modelShort(r.model_id) + " " + kvShort(r.kv); }).join(", ") + "." : ".") +
      " 설정마다 잰 질문 종류는 아래에 있고, 재지 않은 질문 종류는 알 수 없습니다.";
    var models = uniq(D.lengths.map(function (r) { return r.model_id; }));
    buildFilters($("lengths-filters"), [{ key: "model", label: "모델", options: allOption(models.map(function (m) { return [m, modelName(m)]; })) }],
      lengthsState, renderLengths);
    renderLengths();
  }

  // ---------------------------------------------------------------- 경고 성적
  var SECTION_NOTE = {
    reference: "0.79 기준을 정한 데이터(등록 실험 run1)에서 잰 값입니다. 기준을 같은 데이터에서 정했으므로 처음 보는 데이터보다 좋게 나올 수 있습니다.",
    test: "기준을 고정한 뒤 모은 데이터(사후 실행)에서, 기준을 바꾸지 않고 잰 값입니다."
  };
  function groupName(g) {
    if (g.group_by === "all") return "전체";
    if (g.group_by === "model") return modelName(g.group);
    return "run " + g.group;
  }
  function cell(main, ci, signed) {
    return el("td", {}, [el("span", {}, [main, ci ? el("span", { class: "ci", text: ciText(ci, signed) }) : null])]);
  }
  function table(caption, heads, rows) {
    rows.forEach(function (tr) {      // 좁은 화면에서 칸 이름을 보여 주려고
      Array.prototype.forEach.call(tr.children, function (c, i) {
        if (c.tagName === "TD") c.setAttribute("data-label", heads[i]);
      });
    });
    return el("div", { class: "table-wrap" }, [el("table", {}, [
      el("caption", { text: caption }),
      el("thead", {}, [el("tr", {}, heads.map(function (h) { return el("th", { scope: "col", text: h }); }))]),
      el("tbody", {}, rows)
    ])]);
  }
  /* 기준 데이터(run1)의 판정은 참고용: 색 없는 배지 */
  function yesNo(v, reference) {
    if (v === null || v === undefined) return badge("neutral", "판정 불가");
    if (reference) return badge("neutral", v ? "예" : "아니오");
    return v ? badge("ok", "✓ 예") : badge("bad", "✗ 아니오");
  }
  var VERDICT_CAPTION = "미리 정한 판정";
  var PROVISIONAL = "일부 run만 — 잠정";
  var REFERENCE_VERDICT_CAPTION = "참고 (기준을 정한 데이터 — 판정은 사후 데이터로)";
  /* 판정 표 제목: 기준 데이터는 참고, 사후 데이터는 읽지 못한 run이 있으면 잠정 (verify.missing_runs와 같은 규칙) */
  function verdictCaption(sec, missing) {
    if (sec.data === "reference") return REFERENCE_VERDICT_CAPTION;
    if (missing.length) return VERDICT_CAPTION + " — " + PROVISIONAL + " (읽지 못한 run: " + missing.join(", ") + ")";
    return VERDICT_CAPTION;
  }
  function renderSection(sec, body) {
    body.appendChild(el("div", { class: "section-head" }, [el("h2", { text: sec.label }), badge("src", sec.label)]));
    body.appendChild(el("p", { text: SECTION_NOTE[sec.data] || "" }));
    var missing = sec.runs.filter(function (r) { return r.status !== "ok"; }).map(function (r) { return r.run_id; });
    if (sec.runs.length) {
      body.appendChild(el("p", { class: "small", text: "실행: " + sec.runs.map(function (r) {
        return r.run_id + " (" + r.tasks_dir + ") " + (r.status === "ok" ? "유효 시도 " + fmtInt(r.n_valid) + "개" : r.status === "not run" ? "아직 없음" : "읽지 못함");
      }).join(", ") + (missing.length && sec.data !== "reference" && missing.length < sec.runs.length
        ? " — 판정은 " + PROVISIONAL + "입니다." : "") }));
    }
    var groups = sec.groups.filter(function (g) { return g.group_by !== "run" || sec.groups.filter(function (x) { return x.group_by === "run"; }).length > 1; });
    if (!groups.length) {
      body.appendChild(el("p", { class: "guide-none", text: "아직 값이 없습니다." }));
      return;
    }
    var top = groups.filter(function (g) { return g.group_by === "all"; })[0];
    if (top) {
      body.appendChild(el("p", { class: "headline", text: "한눈에: 경고는 시도 " + fmtInt(top.n) + "개 중 " + fmtInt(top.n_warn) + "개(" + pct(top.warn_rate) +
        ")에 붙었고, 거절이 아닌 오답 " + fmtInt(top.n_target) + "개 중 " + fmtInt(top.n_caught) + "개(" + pct(top.recall) + ")를 잡았습니다. " +
        "경고가 붙은 답 가운데 실제로 틀린 답은 " + pct(top.precision) + "입니다." }));
    }
    body.appendChild(table("경고 성적 (경고 = 1단계 또는 2단계)", ["묶음", "시도", "경고 비율", "잡은 오답 (재현율)", "오답 전체 중", "정밀도", "오탐률", "AUC"],
      groups.map(function (g) {
        return el("tr", {}, [
          el("th", { scope: "row", text: groupName(g) }),
          el("td", { text: fmtInt(g.n) }),
          cell(fmtInt(g.n_warn) + "개 · " + pct(g.warn_rate), g.warn_rate_ci),
          cell(fmtInt(g.n_caught) + " / " + fmtInt(g.n_target) + " · " + pct(g.recall), g.recall_ci),
          el("td", { text: fmtInt(g.n_caught_wrong) + " / " + fmtInt(g.n_wrong) + " · " + pct(g.recall_all_wrong) }),
          cell(pct(g.precision), g.precision_ci),
          cell(pct(g.false_alarm_rate), g.false_alarm_rate_ci),
          el("td", { text: g.auc === null ? "-" : g.auc.toFixed(3) })
        ]);
      })));
    body.appendChild(table("확신도 규칙만(2단계) 대 길이 규칙 — 같은 수의 경고, 거절이 아닌 오답 기준", ["묶음", "같은 경고 수", "확신도 규칙 재현율", "길이 규칙 재현율", "차이"],
      groups.map(function (g) {
        var c = g.length_comparisons.filter(function (x) { return x.role === "primary"; })[0];
        return el("tr", {}, [
          el("th", { scope: "row", text: groupName(g) }),
          el("td", { text: fmtInt(c.n_warn) + "개 · " + pct(c.warn_rate) }),
          cell(fmtInt(c.caught) + " / " + fmtInt(c.n_targets) + " · " + pct(c.recall), c.recall_ci),
          cell(pct(c.length_recall), c.length_recall_ci),
          cell(pp(c.recall_minus_length), c.recall_minus_length_ci, true)
        ]);
      })));
    var sub = el("details", {}, [el("summary", { text: "보조 비교 보기 (경고 전체, 오답 전체 기준)" })]);
    groups.forEach(function (g) {
      sub.appendChild(table(groupName(g), ["규칙", "대상", "같은 경고 수", "규칙 재현율", "길이 규칙 재현율", "차이"],
        g.length_comparisons.map(function (c) {
          return el("tr", {}, [
            el("th", { scope: "row", text: c.rule === "confidence" ? "확신도 규칙만 (2단계)" : "경고 전체 (1·2단계)" }),
            el("td", { text: c.targets === "all_wrong" ? "오답 전체" : "거절 아닌 오답" }),
            el("td", { text: fmtInt(c.n_warn) }),
            cell(pct(c.recall), c.recall_ci),
            cell(pct(c.length_recall), c.length_recall_ci),
            cell(pp(c.recall_minus_length), c.recall_minus_length_ci, true)
          ]);
        })));
    });
    body.appendChild(sub);
    var ref = sec.data === "reference";
    body.appendChild(table(verdictCaption(sec, missing), ["묶음", "도움이 된다 (재현율 ≥ " + pct(R.helpful_min_recall) + ", 경고 비율 ≤ " + pct(R.helpful_max_warn_rate) + ")", "확신도가 길이보다 낫다 (차이, 95% 구간)"],
      groups.map(function (g) {
        var c = g.length_comparisons.filter(function (x) { return x.role === "primary"; })[0];
        var beats = [yesNo(g.verdicts.confidence_beats_length, ref)];
        if (c && g.verdicts.confidence_beats_length !== null && g.verdicts.confidence_beats_length !== undefined) {
          beats.push(el("span", { class: "ci", text: pp(c.recall_minus_length) + " " + ciText(c.recall_minus_length_ci, true) }));
        }
        return el("tr", {}, [el("th", { scope: "row", text: groupName(g) }),
          el("td", {}, [yesNo(g.verdicts.helpful, ref)]), el("td", {}, beats)]);
      })));
    var all = groups.filter(function (g) { return g.group_by === "all"; })[0];
    if (all && all.stages) {
      body.appendChild(el("p", { class: "small", text: "전체: 1단계(문서에 없음)에 걸린 오답 " + fmtInt(all.stages.n_absent_wrong) +
        "개, 2단계(확신 낮음)에 걸린 오답 " + fmtInt(all.stages.n_low_confidence_wrong) + "개, 3단계 길이 초과 표시 " +
        fmtInt(all.stages.n_over_reliable) + "개(경고에 넣지 않음)." }));
    }
  }
  function initMetrics() {
    var body = $("metrics-body");
    clear(body);
    var m = D.metrics;
    body.appendChild(el("p", { class: "srcnote", text: m.source === "analyze-verify"
      ? "값 출처: analyze-verify 결과 (" + m.path + (m.created ? ", 만든 시각 " + m.created : "") + ")"
      : "값 출처: export-demo가 확인 모듈(memcliff/verify.py)의 같은 함수로 계산" }));
    m.sections.forEach(function (sec) { renderSection(sec, body); });
  }

  // ---------------------------------------------------------------- 탭
  var inits = { browse: initBrowse, compare: initCompare, lengths: initLengths, metrics: initMetrics };
  var done = {};
  function showTab(name, focusTab) {
    if (TABS.indexOf(name) < 0) name = "browse";
    TABS.forEach(function (t) {
      var on = t === name, tab = $("tab-" + t);
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      $("view-" + t).hidden = !on;
    });
    if (!done[name]) { done[name] = true; inits[name](); }
    if (focusTab) $("tab-" + name).focus();
    if (location.hash !== "#" + name) {
      try { history.replaceState(null, "", "#" + name); } catch (e) { /* 파일로 열면 막힐 수 있음 */ }
    }
  }
  TABS.forEach(function (t, i) {
    var tab = $("tab-" + t);
    tab.addEventListener("click", function () { showTab(t); });
    tab.addEventListener("keydown", function (e) {
      var j = null;
      if (e.key === "ArrowRight") j = (i + 1) % TABS.length;
      else if (e.key === "ArrowLeft") j = (i + TABS.length - 1) % TABS.length;
      else if (e.key === "Home") j = 0;
      else if (e.key === "End") j = TABS.length - 1;
      if (j !== null) { e.preventDefault(); showTab(TABS[j], true); }
    });
  });
  window.addEventListener("hashchange", function () { showTab(location.hash.slice(1)); });

  // 머리말: 자료 한 줄, 기준값
  $("thr-1").textContent = R.conf_threshold;
  $("short-1").textContent = fmtInt(R.short_length);
  $("dataline").textContent = "자료: " + D.sources.runs.map(function (r) {
    var wrong = D.conditions.filter(function (c) { return c.run_id === r.run_id; })
      .reduce(function (s, c) { return s + c.n_wrong; }, 0);
    return r.run_id + " (" + r.label + ") 유효 시도 " + fmtInt(r.n_valid) + "개(틀린 답 " + fmtInt(wrong) + "개) 중 " + fmtInt(r.n_selected) + "개";
  }).join(", ") + " — 모델·압축·질문 종류마다 틀린 답 전부와 길이마다 맞은 답 " + R.correct_per_length + "개를 담았습니다.";

  showTab(location.hash.slice(1) || "browse");
})();
