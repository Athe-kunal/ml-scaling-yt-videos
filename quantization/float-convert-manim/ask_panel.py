"""Ask panel for the browser lecture: Q opens a drawer on the right, the question goes to ask_server.py
with the current frame and position, the answer is rendered as Markdown + KaTeX. Earlier answers for
the same beat are shown when you come back to it. Needs the page served by ask_server.py (http)."""

ASK_HEAD = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/marked@14.1.2/marked.min.js"></script>
"""

ASK_CSS = """
#ask-btn{position:fixed;top:14px;right:14px;z-index:30;height:40px;padding:0 14px;border-radius:8px;
  border:1px solid #334053;background:#161D29cc;color:#C7D1DD;font:15px/38px 'Helvetica Neue',sans-serif;cursor:pointer}
#ask-btn .n{color:#6EF3DD;margin-left:6px}
#ask{position:fixed;top:0;right:0;bottom:0;width:440px;z-index:29;display:flex;flex-direction:column;
  background:#0A0E14f2;border-left:1px solid #334053;font-family:'Helvetica Neue',sans-serif;color:#C7D1DD;
  transform:translateX(100%);transition:transform .2s ease}
#ask.open{transform:none}
body.ask-open .reveal{width:calc(100% - 440px) !important}
body.ask-open.toc-open .reveal{width:calc(100% - 760px) !important}
#ask .where{padding:66px 18px 10px;font-size:13px;color:#94A1B2;border-bottom:1px solid #1d2635}
#ask .where b{color:#F5F8FB;font-weight:600;display:block;font-size:15px;margin-bottom:2px}
#ask .thread{flex:1;overflow-y:auto;padding:12px 18px;font-size:15px;line-height:1.5;scrollbar-width:thin;
  scrollbar-color:#334053 transparent}
#ask .q{margin:14px 0 6px;color:#6EF3DD;font-weight:600}
#ask .q small{color:#334053;font-weight:400;margin-left:6px}
#ask .a{color:#C7D1DD}
#ask .a p{margin:.45em 0}#ask .a code{background:#161D29;padding:1px 4px;border-radius:4px;font-size:13px}
#ask .a pre{background:#161D29;padding:8px;border-radius:6px;overflow-x:auto;font-size:12px}
#ask .a ul,#ask .a ol{padding-left:20px;margin:.4em 0}
#ask .old{opacity:.75;border-left:2px solid #334053;padding-left:10px}
#ask .wait{color:#94A1B2;font-style:italic}
#ask .bar{padding:12px 18px 18px;border-top:1px solid #1d2635}
#ask textarea{width:100%;box-sizing:border-box;height:84px;resize:vertical;background:#161D29;color:#F5F8FB;
  border:1px solid #334053;border-radius:8px;padding:8px 10px;font:15px/1.4 'Helvetica Neue',sans-serif}
#ask textarea:focus{outline:none;border-color:#6EF3DD}
#ask .row{display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:12px;color:#94A1B2}
#ask button{background:#6EF3DD;color:#0A0E14;border:0;border-radius:6px;padding:6px 14px;font-weight:600;cursor:pointer}
#ask button:disabled{opacity:.4;cursor:default}
#ask a.new{color:#94A1B2;cursor:pointer;text-decoration:underline}
"""

ASK_HTML = """
<div id="ask-btn" title="Ask about this slide (Q)">Ask<span class="n"></span></div>
<aside id="ask"><div class="where"></div><div class="thread"></div>
<div class="bar"><textarea placeholder="What happened here? (⌘↵ to send, Esc to close)"></textarea>
<div class="row"><span><a class="new" title="start a fresh conversation">new chat</a></span><button>Ask</button></div></div></aside>
"""

ASK_JS = r"""
(function(){
  var S=window.LECTURE_SCENES||[], panel=document.getElementById('ask'), btn=document.getElementById('ask-btn'),
      where=panel.querySelector('.where'), thread=panel.querySelector('.thread'), ta=panel.querySelector('textarea'),
      send=panel.querySelector('button'), live=location.protocol.indexOf('http')===0,
      session=null, history=[];
  function pos(){                                   // flat beat index → scene, beat within it
    var h=Reveal.getIndices().h, s=S[0];
    for (var i=0;i<S.length;i++) if (S[i].h<=h) s=S[i];
    return {h:h, scene:s.scene, lesson:s.lesson, topic:s.topic, beat:h-s.h+1, n:s.n};
  }
  function md(el, text){
    el.innerHTML = window.marked ? marked.parse(text) : text.replace(/</g,'&lt;').replace(/\n/g,'<br>');
    if (window.renderMathInElement) renderMathInElement(el, {throwOnError:false,
      delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false},
                  {left:'\\(',right:'\\)',display:false},{left:'\\[',right:'\\]',display:true}]});
  }
  function add(q, a, cls, when){
    var d=document.createElement('div'); d.className=cls||'';
    var qe=document.createElement('div'); qe.className='q'; qe.textContent=q;
    if (when) { var sm=document.createElement('small'); sm.textContent=when; qe.appendChild(sm); }
    var ae=document.createElement('div'); ae.className='a'; d.appendChild(qe); d.appendChild(ae);
    thread.appendChild(d); if (a!=null) md(ae, a); thread.scrollTop=thread.scrollHeight; return ae;
  }
  function here(){ var p=pos(); return history.filter(function(r){ return r.scene===p.scene && r.beat===p.beat; }); }
  function refresh(){
    var p=pos(), old=here();
    btn.querySelector('.n').textContent = old.length ? old.length : '';
    if (!panel.classList.contains('open')) return;
    where.innerHTML='<b></b><span></span>';
    where.querySelector('b').textContent=p.lesson;
    where.querySelector('span').textContent=(p.topic||p.scene)+' · beat '+p.beat+' of '+p.n;
    thread.querySelectorAll('.old').forEach(function(e){ e.remove(); });
    if (!live) { thread.innerHTML='<p class="wait">Asking needs the page served by ask_server.py: run <code>make float-convert-manim</code>.</p>'; return; }
    old.filter(function(r){ return !r.fresh; }).forEach(function(r){ var ae=add(r.question, r.answer, 'old', r.time.slice(9,11)+':'+r.time.slice(11,13));
      thread.insertBefore(ae.parentNode, thread.firstChild); });
  }
  function load(){ if (live) fetch('/asks').then(function(r){ return r.json(); }).then(function(r){ history=r; refresh(); }); }
  function frame(){
    var v=document.querySelector('.slide-background.present video');
    if (!v || !v.videoWidth) return null;
    var c=document.createElement('canvas'), k=Math.min(1, 1600/v.videoWidth);
    c.width=v.videoWidth*k; c.height=v.videoHeight*k; c.getContext('2d').drawImage(v,0,0,c.width,c.height);
    try { return c.toDataURL('image/png'); } catch(e) { return null; }
  }
  function toggle(open){
    var o = open==null ? !panel.classList.contains('open') : open;
    panel.classList.toggle('open', o); document.body.classList.toggle('ask-open', o);
    setTimeout(function(){ Reveal.layout(); }, 220);
    if (o) { refresh(); setTimeout(function(){ ta.focus(); }, 50); } else ta.blur();
  }
  function ask(){
    var q=ta.value.trim(); if (!q || send.disabled || !live) return;
    var p=pos(); p.question=q; p.image=frame(); p.session=session;
    ta.value=''; send.disabled=true;
    var ae=add(q, null); ae.innerHTML='<span class="wait">thinking… (reading the frame and the lesson source)</span>';
    fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(p)})
      .then(function(r){ return r.json(); })
      .then(function(r){
        if (!r.pending) return r;
        ae.innerHTML='<span class="wait">sent to the Claude Code chat · waiting for the answer…</span>';
        return new Promise(function(done){ (function poll(){
          fetch('/answer?id='+encodeURIComponent(r.id)).then(function(x){ return x.json(); })
            .then(function(x){ x.answer ? done(x) : setTimeout(poll, 2000); }, function(){ setTimeout(poll, 4000); });
        })(); });
      })
      .then(function(r){ session=r.session||session; md(ae, r.answer);
        history.push({scene:p.scene, beat:p.beat, question:q, answer:r.answer, time:'', fresh:true}); refresh(); })
      .catch(function(e){ ae.textContent='request failed: '+e; })
      .finally(function(){ thread.scrollTop=thread.scrollHeight; });
    send.disabled=false;
  }
  btn.addEventListener('click', function(){ toggle(); });
  send.addEventListener('click', ask);
  panel.querySelector('.new').addEventListener('click', function(){
    session=null; thread.querySelectorAll(':scope > div:not(.old)').forEach(function(e){ e.remove(); }); ta.focus(); });
  ta.addEventListener('keydown', function(e){
    e.stopPropagation();                               // arrows / letters stay in the box, not in Reveal
    if (e.key==='Enter' && (e.metaKey||e.ctrlKey)) { e.preventDefault(); ask(); }
    if (e.key==='Escape') { toggle(false); }
  });
  document.addEventListener('keydown', function(e){
    if (/^(INPUT|TEXTAREA)$/.test(e.target.tagName) || e.metaKey || e.ctrlKey) return;
    if (e.key==='q' || e.key==='Q') { e.preventDefault(); toggle(); }
  });
  Reveal.on('slidechanged', refresh);
  load();
})();
"""
