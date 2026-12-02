const current=location.pathname.split('/').pop()||'index.html';
document.querySelectorAll('#sidebar a').forEach(a=>{if(a.getAttribute('href')===current)a.setAttribute('aria-current','page');});
document.querySelectorAll('main table').forEach(t=>{const wrap=document.createElement('div');wrap.className='table-scroll';t.before(wrap);wrap.append(t);});
const menu=document.getElementById('menu');menu.addEventListener('click',()=>{const open=document.body.classList.toggle('menu-open');menu.setAttribute('aria-expanded',String(open));menu.setAttribute('aria-label',open?'关闭章节目录':'打开章节目录');});
document.querySelector('main').addEventListener('click',()=>{document.body.classList.remove('menu-open');menu.setAttribute('aria-expanded','false');});
const safeRead=k=>{try{return JSON.parse(localStorage.getItem(k));}catch{return null;}};
const save=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v));}catch{}};
if(/^\d\d\.html$/.test(current)){const previous=safeRead('dsp-position-'+current)??safeRead('dsp-position-chapter-'+current);if(!location.hash&&previous)requestAnimationFrame(()=>scrollTo(0,previous));let timer;addEventListener('scroll',()=>{clearTimeout(timer);timer=setTimeout(()=>save('dsp-position-'+current,scrollY),250);},{passive:true});save('dsp-last',{url:current,title:document.querySelector('h1').textContent});}
const last=safeRead('dsp-last');if(current==='index.html'&&last&&/^(?:chapter-)?\d\d\.html$/.test(last.url)){const a=document.getElementById('continue');a.href=last.url.replace(/^chapter-/,'');a.textContent='继续上次阅读';document.getElementById('reading-state').textContent='上次读到：'+last.title;}
const dialog=document.getElementById('search-dialog'),input=document.getElementById('search-input'),results=document.getElementById('search-results'),status=document.getElementById('search-status');let data=null,pending=null;
async function openSearch(){dialog.showModal();input.focus();if(!pending){pending=fetch('search.json').then(r=>{if(!r.ok)throw Error();return r.json();}).then(v=>{data=v;search();}).catch(()=>{status.textContent='搜索暂时无法加载，请检查网络后重试。';pending=null;});}}
document.getElementById('search-open').addEventListener('click',openSearch);addEventListener('keydown',e=>{if(e.key==='/'&&!['INPUT','TEXTAREA'].includes(document.activeElement.tagName)&&!dialog.open){e.preventDefault();openSearch();}});
function search(){results.replaceChildren();const q=input.value.trim().toLowerCase();if(!q){status.textContent='输入关键词，查找全书。';return;}if(!data){status.textContent='正在加载搜索内容…';return;}const matches=data.filter(x=>(x.title+' '+x.text).toLowerCase().includes(q));status.textContent=matches.length?`找到 ${matches.length} 个相关页面`:'没有找到结果，试试更短的关键词。';matches.forEach(x=>{const a=document.createElement('a');a.href=x.url;a.className='search-result';const h=document.createElement('strong');h.textContent=x.title+' · '+x.kind;const p=document.createElement('p'),idx=x.text.toLowerCase().indexOf(q),start=Math.max(0,idx-45);p.textContent=(start?'…':'')+x.text.slice(start,start+160)+'…';a.append(h,p);results.append(a);});}
input.addEventListener('input',search);

/* final-review-course-switcher:start */
(function () {
 'use strict';
 if (document.getElementById('course-switcher-open')) return;
 const courses = [
  ['机器学习', 'https://tavis-jiang.github.io/final-review/ml/'],
  ['通信原理', 'https://tavis-jiang.github.io/communication-textbook/'],
  ['微波技术', 'https://tavis-jiang.github.io/microwave-textbook/'],
  ['硬件描述语言与系统仿真', 'https://tavis-jiang.github.io/final-review/hdl/'],
  ['数字信号处理', 'https://tavis-jiang.github.io/dsp-textbook/']
 ];
 const controls = document.querySelector('.reader-controls, .toolbar-actions') || document.querySelector('body > header');
 if (!controls) return;
 const style = document.createElement('style');
 style.textContent = `
 #course-switcher-open{font:inherit;font-size:12px;line-height:1.5;white-space:nowrap;border:1px solid var(--line,#c8d4ce);border-radius:5px;background:transparent;color:inherit;padding:6px 10px;cursor:pointer;flex-shrink:0}
 #course-switcher-dialog{box-sizing:border-box;width:min(440px,calc(100vw - 32px));max-height:calc(100dvh - 32px);margin:auto;padding:22px;border:1px solid var(--line,#c8d4ce);border-radius:12px;background:var(--paper,var(--bg,#fff));color:var(--text,var(--ink,#18352d));font:16px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;overflow:auto}
 #course-switcher-dialog::backdrop{background:#0008}
 #course-switcher-dialog .course-switcher-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}
 #course-switcher-dialog h2{font:600 21px/1.4 inherit;margin:0}
 #course-switcher-dialog button{font:inherit;font-size:13px;color:inherit;border:1px solid var(--line,#c8d4ce);border-radius:5px;background:transparent;padding:6px 10px;cursor:pointer}
 #course-switcher-dialog nav{display:grid;gap:8px}
 #course-switcher-dialog nav a{display:block;padding:12px 14px;border:1px solid var(--line,#c8d4ce);border-radius:7px;font:inherit;color:inherit;text-decoration:none;overflow-wrap:anywhere}
 #course-switcher-dialog nav a:hover,#course-switcher-dialog nav a:focus-visible{background:var(--accent-light,#e7f0ec);outline:2px solid var(--accent,#176248);outline-offset:1px}
 #course-switcher-dialog nav a[aria-current=page]{font-weight:650;border-color:var(--accent,#176248)}
 #course-switcher-dialog .course-switcher-footer{display:flex;flex-wrap:wrap;gap:16px;margin-top:18px;font-size:13px}
 #course-switcher-dialog .course-switcher-footer a{color:inherit;text-decoration:underline}
 @media(max-width:600px){#course-switcher-open{padding:6px 8px}.reader-controls:has(#course-switcher-open){gap:5px}.toolbar-actions:has(#course-switcher-open){gap:5px}body>header:has(#course-switcher-open){flex-wrap:wrap}}
 `;
 document.head.append(style);
 const opener=document.createElement('button');opener.id='course-switcher-open';opener.type='button';opener.textContent='换学科';opener.setAttribute('aria-haspopup','dialog');opener.setAttribute('aria-controls','course-switcher-dialog');
 controls.prepend(opener);
 const dialog=document.createElement('dialog');dialog.id='course-switcher-dialog';dialog.setAttribute('aria-labelledby','course-switcher-title');
 const heading=document.createElement('div');heading.className='course-switcher-heading';
 const title=document.createElement('h2');title.id='course-switcher-title';title.textContent='选择学科';
 const close=document.createElement('button');close.type='button';close.textContent='关闭';close.setAttribute('aria-label','关闭学科切换');heading.append(title,close);dialog.append(heading);
 const nav=document.createElement('nav');nav.setAttribute('aria-label','五科教材');
 for(const [name,url] of courses){const a=document.createElement('a');a.href=url;a.textContent=name;if(location.href.startsWith(url)){a.setAttribute('aria-current','page');a.textContent+=' · 当前学科';}nav.append(a);}
 dialog.append(nav);
 const footer=document.createElement('div');footer.className='course-switcher-footer';
 for(const [name,url] of [['全部教材书架','https://tavis-jiang.github.io/final-review/'],['学习资料','https://tavis-jiang.github.io/learning/'],['个人主页','https://tavis-jiang.github.io/']]){const a=document.createElement('a');a.textContent=name;a.href=url;footer.append(a);}
 dialog.append(footer);document.body.append(dialog);
 opener.addEventListener('click',()=>dialog.showModal());close.addEventListener('click',()=>dialog.close());
 dialog.addEventListener('close',()=>opener.focus());
 dialog.addEventListener('click',event=>{if(event.target!==dialog)return;const b=dialog.getBoundingClientRect();if(event.clientX<b.left||event.clientX>b.right||event.clientY<b.top||event.clientY>b.bottom)dialog.close();});
})();
/* final-review-course-switcher:end */
