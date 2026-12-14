(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  function element(tag, value, cls) {
    const el = document.createElement(tag);
    if (value !== undefined) el.textContent = value;
    if (cls) el.className = cls;
    return el;
  }
  function button(text, handler) {
    const node = element('button', text);
    node.type = 'button';
    node.addEventListener('click', handler);
    return node;
  }
  function runLab() {
    const drive = byId('drive'), factor = byId('factor'), play = byId('tap-run');
    const next = byId('tap-next'), prev = byId('tap-prev'), bars = byId('tap-bars');
    let n = 0, timer = null;
    const paren = x => x < 0 ? '(' + x + ')' : String(x);
    function pause() {
      clearInterval(timer);
      timer = null;
      play.textContent = n === 7 ? '重播' : '播放';
    }
    function draw() {
      const a = Number(factor.value.replace('−','-'));
      const inputs = Array.from({length:8}, (_,i) =>
        drive.value === 'flat' ? 4 : drive.value === 'alt' ? (i%2 ? -4 : 4) : (i ? 0 : 4));
      const out = [];
      inputs.forEach((x,i) => out.push(x + a * (out[i-1] || 0)));
      const scale = Math.max(4, ...out.map(Math.abs));
      bars.replaceChildren();
      out.forEach((v,i) => {
        const col = element('div',undefined,'tap-column');
        const plot = element('div',undefined,'tap-plot');
        if (i <= n) {
          const bar = element('div', undefined, v < 0 ? 'tap-minus' : 'tap-plus');
          bar.style.height = (Math.abs(v) * 49 / scale) + '%';
          plot.append(bar);
          if (i === n) col.classList.add('tap-active');
        }
        col.append(element('span',i <= n ? String(v) : '·'),plot,element('small','n=' + i));
        bars.append(col);
      });
      byId('tap-calc').textContent = 'y[' + n + '] = ' + inputs[n] + ' + ' + paren(a) + ' × ' +
        paren(out[n-1] || 0) + ' = ' + out[n];
      prev.disabled = n === 0;
      next.disabled = n === 7;
      if (n === 7) pause();
      else play.textContent = timer === null ? '播放' : '暂停';
    }
    function reset() { pause(); n = 0; draw(); }
    next.onclick = () => { pause(); n = Math.min(n+1,7); draw(); };
    prev.onclick = () => { pause(); n = Math.max(n-1,0); draw(); };
    play.onclick = () => {
      if (timer !== null) { pause(); return; }
      if (n === 7) reset();
      timer = setInterval(() => { n++; draw(); },1100);
      play.textContent = '暂停';
    };
    byId('tap-reset').onclick = reset;
    drive.onchange = factor.onchange = reset;
    document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
    reset();
    byId('lab').hidden = false;
  }

  function numeric(s) {
    const parts = s.normalize('NFKC').trim().replace(/−/g,'-').split('/');
    if (parts.length > 2 || !parts.every(v => /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(v.trim()))) return NaN;
    const nums = parts.map(Number);
    if (!nums.every(Number.isFinite) || nums[1] === 0) return NaN;
    return nums[0] / (nums[1] ?? 1);
  }

  function runQuiz() {
    const storageKey = 'dsp-unit01-20261215-v1';
    let saved = {}, canSave = true;
    try { saved = JSON.parse(localStorage.getItem(storageKey)) || {}; } catch { canSave = false; }
    const questions = Array.from(document.querySelectorAll('.dsp-question')).map(box => {
      const id = box.id, num = id.slice(1), answer = box.dataset.answer.split(',');
      const fields = [], choice = !!box.querySelector('ul');
      const old = Array.isArray(saved[id]) ? saved[id] : [];
      const actions = box.querySelector('.dsp-actions');
      if (choice) {
        box.querySelectorAll('li').forEach((li,i) => {
          const label = element('label'), radio = element('input');
          radio.type = 'radio';
          radio.name = id;
          radio.value = 'ABCD'[i];
          radio.checked = old[0] === radio.value;
          const text = element('span');
          text.append(...li.childNodes);
          label.append(radio,text);
          li.append(label);
          fields.push(radio);
        });
      } else {
        const row = element('div',undefined,'dsp-fields');
        box.dataset.fields.split('|').forEach((text,i) => {
          const label = element('label',text);
          const input = element('input');
          input.type = 'text';
          input.maxLength = 40;
          input.spellcheck = false;
          input.autocomplete = 'off';
          input.value = typeof old[i] === 'string' ? old[i] : '';
          input.setAttribute('aria-label','第 ' + num + ' 题 ' + text);
          fields.push(input);
          label.append(input);
          row.append(label);
        });
        box.querySelector('.dsp-labels').replaceWith(row);
      }
      const state = element('span','','dsp-state');
      state.setAttribute('role','status');
      actions.prepend(state);
      function read() {
        return choice ? [fields.find(f => f.checked)?.value || ''] : fields.map(f => f.value.trim());
      }
      function check() {
        const values = read();
        if (values.some(v => v === '')) return '未答完';
        if (!choice && values.some(v => !Number.isFinite(numeric(v)))) return '请检查数字格式';
        const ok = values.every((v,i) => choice ? v === answer[i] : Math.abs(numeric(v)-Number(answer[i])) < 1e-8);
        return ok ? '正确' : '再试一次';
      }
      return {box,id,num,fields,state,read,check};
    });
    const controls = ['quiz-top','quiz-end'].map(id => {
      const panel = byId(id);
      const result = element('p'), links = element('div',undefined,'dsp-links'), memo = element('small');
      result.setAttribute('role','status');
      const grade = button('检查全卷', () => update(true));
      const locate = button('下一道未完成', () => {
        const target = questions.find(q => ['未答完','请检查数字格式'].includes(q.check()));
        if (target) location.hash = target.id;
      });
      panel.append(result,grade,locate,links,memo);
      panel.hidden = false;
      return {result,links,memo,locate};
    });
    function update(grade) {
      let correct = 0, count = 0;
      const misses = [];
      questions.forEach(q => {
        const status = q.check();
        const ready = status === '正确' || status === '再试一次';
        if (ready) count++;
        if (grade && status === '正确') correct++;
        else if (grade) misses.push([q, status]);
        q.state.textContent = grade ? status : '';
        q.box.dataset.result = !grade ? '' : status === '正确' ? 'ok' : 'review';
      });
      controls.forEach(({result,links,memo,locate}) => {
        result.textContent = '已完成 ' + count + ' / ' + questions.length + (grade ? '　答对 ' + correct + ' 题' : '');
        links.replaceChildren();
        if (misses.length) links.append(element('span','回看'));
        for (const [q,status] of misses) {
          const link = element('a',q.num);
          link.href = '#' + q.id;
          link.setAttribute('aria-label','第 ' + q.num + ' 题，' + status);
          links.append(link);
        }
        locate.disabled = count === questions.length;
        memo.textContent = canSave ? '作答仅保存在当前浏览器。修改后可重新检查。' : '浏览器无法保存作答，请在关闭页面前核对。';
      });
    }
    for (const q of questions) {
      for (const f of q.fields) f.addEventListener('input',() => {
        if (canSave) {
          try {
            saved[q.id] = q.read();
            localStorage.setItem(storageKey, JSON.stringify(saved));
          } catch { canSave = false; }
        }
        update(false);
      });
    }
    update(false);
  }

  function showTarget() {
    const id = location.hash.slice(1);
    if (/^a\d{2}$/.test(id) && byId(id)?.matches('details.dsp-answer')) {
      byId(id).open = true;
      byId(id).scrollIntoView({block:'start'});
    }
  }
  window.addEventListener('hashchange', showTarget);
  document.querySelectorAll('.dsp-actions a').forEach(link => link.addEventListener('click', () => {
    if (link.hash === location.hash) showTarget();
  }));
  document.querySelectorAll('main figure img').forEach(img => {
    const link = element('a');
    link.href = img.getAttribute('src');
    link.target = '_blank';
    link.rel = 'noopener';
    link.title = '在新标签页查看原图';
    img.replaceWith(link);
    link.append(img);
  });
  runLab();
  runQuiz();
  showTarget();
})();
