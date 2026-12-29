(()=>{const here=location.pathname.split('/').pop()||'index.html';
const dashUrl=/^(localhost|127\.0\.0\.1)$/.test(location.hostname)&&location.port&&location.port!=='8000'?'http://127.0.0.1:5173/':'/dashboard/';
const a=(h,t,c='')=>`<a class="${c}" href="${h}"${h===here?' aria-current="page"':''}>${t}</a>`;
document.head.insertAdjacentHTML('beforeend',`<style>#root header{display:none}
.nav{position:fixed;inset:0 0 auto;z-index:9;display:flex;align-items:center;gap:28px;padding:calc(14px + env(safe-area-inset-top,0px)) 4vw 14px;background:#0005;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);font:500 .95rem Figtree,system-ui,sans-serif}
.nav a{color:#fff;text-decoration:none;white-space:nowrap}.nav a:hover,.nav a[aria-current]{color:#ffb86b}
.nav .brand{display:inline-flex;align-items:center;gap:9px;font:800 1.05rem Unbounded,system-ui,sans-serif}.nav .links{display:flex;gap:28px;overflow-x:auto;flex:1;min-width:0}
.nav .cta{background:#fff;color:#000!important;border-radius:99px;padding:8px 20px}
html{--reveal:0}.nav .repo{margin-left:-16px;border:1px solid #fff8;border-radius:99px;padding:7px 18px}
.fs-hero{min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:90px 22px 40px;text-shadow:0 2px 18px #08041f}
.fs-hero h1{font-size:clamp(2.2rem,5.5vw,4.8rem);max-width:18em;margin:0 0 32px;text-wrap:balance}
body:has(.fs-hero) :is(.scene,.glow){opacity:var(--reveal)}
.fs-cards{height:240vh;pointer-events:none}
.fs-stage{position:sticky;top:0;height:100vh;display:grid;place-items:center;perspective:1300px;opacity:calc(1 - (var(--e,0) - .7)*3.4)}
.fs-card{--s:-1;grid-area:1/1;position:relative;width:min(780px,90vw);aspect-ratio:1.586;transform-style:preserve-3d;
transform:translate3d(calc(var(--s)*(15vw + var(--e,0)*40vw)),calc(var(--s)*(21vh + var(--e,0)*20vh)),calc(var(--e,0)*180px)) rotateX(calc(14deg - var(--e,0)*var(--s)*50deg)) rotateY(calc(var(--s)*(-16deg + var(--e,0)*375deg))) rotateZ(calc(-11deg + var(--s)*var(--e,0)*28deg));animation:fsin 1.4s cubic-bezier(.2,.8,.2,1) backwards}
.fs-card.b{--s:1}
.fs-card .face{container-type:inline-size;position:absolute;inset:0;border-radius:22px;overflow:hidden;backface-visibility:hidden;-webkit-backface-visibility:hidden;border:1px solid #fff5;box-shadow:0 30px 70px #0009,inset 0 1px 0 #fff6;text-shadow:0 1px 3px #0008}
.a .face{background:radial-gradient(120% 90% at 0 0,#ffb86b,transparent 55%),linear-gradient(135deg,#c0448f,#4b1d95 55%,#160a45)}
.b .face{background:radial-gradient(120% 90% at 100% 0,#6ee7f9,transparent 55%),linear-gradient(135deg,#2563eb,#312e81 55%,#0b0730)}
.fs-card .face::after{content:"";position:absolute;inset:0;background:linear-gradient(105deg,transparent 30%,#fff4 46%,transparent 62%) no-repeat;background-size:250% 100%;background-position:calc(100% - var(--e,0)*160%) 0}
.fs-card .back{transform:rotateY(180deg)}
.fs-card span,.fs-card .face div{position:absolute}
.fs-card .name{left:8%;top:10%;font:600 5cqw Unbounded,system-ui,sans-serif}
.fs-card .chip{left:8%;top:35%;width:13%;height:16%;border-radius:7px;background:repeating-linear-gradient(0deg,transparent 0 7px,#7a5a1a88 7px 8px),linear-gradient(135deg,#fde9a9,#c9973f)}
.fs-card .wave{left:25%;top:38%;width:8cqw;height:8cqw;border-radius:50%;background:repeating-radial-gradient(circle,transparent 0 4px,#fffc 4px 6px);clip-path:polygon(50% 50%,100% 10%,100% 90%)}
.fs-card .num{left:8%;top:62%;font:600 6cqw Figtree,system-ui,sans-serif;letter-spacing:.08em;white-space:pre}
.fs-card .small{left:8%;bottom:9%;font-size:3.6cqw;opacity:.85}
.fs-card .stripe{left:0;right:0;top:14%;height:22%;background:#05030f}
.fs-card .sign{left:8%;right:28%;top:48%;height:15%;background:repeating-linear-gradient(-45deg,#fff 0 6px,#e4dcff 6px 12px);border-radius:4px}
@keyframes fsin{from{transform:translate3d(0,40vh,-500px) rotateY(calc(var(--s)*-200deg)) rotateZ(0deg)}}
.fs-hero{margin-top:-60vh;position:relative}
@media(prefers-reduced-motion:reduce){.fs-cards{height:100vh}.fs-card{animation:none}.fs-stage{opacity:1}.fs-hero{margin-top:0}}
.fs-stage{background:rgba(0,0,0,.76)}
.fs-card.a .face{background:radial-gradient(120% 90% at 0 0,#d4d4d4,transparent 55%),linear-gradient(135deg,#8a8a8a,#484848 55%,#1c1c1c)}
.fs-card.b .face{background:radial-gradient(120% 90% at 100% 0,#777,transparent 55%),linear-gradient(135deg,#3a3a3a,#161616 55%,#000)}
.fs-hero .btn{display:inline-flex;align-items:center;gap:8px;padding:12px 12px 12px 6px;background:#fff;color:#000}
.fs-hero .btn::before{content:"";width:22px;height:22px;border-radius:50%;background:#000 url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23fff' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 12h15M13 6l6 6-6 6'/%3E%3C/svg%3E") center/14px no-repeat}
.fs-hero .btn.ghost{padding:12px 24px;background:rgba(255,255,255,.08);color:#fff;border-color:rgba(255,255,255,.4)}
.fs-hero .btn.ghost::before{display:none}
@media(max-width:700px){.nav .repo{margin-left:-8px}.nav .brand{flex-basis:100%}.nav{flex-wrap:wrap;gap:8px 16px}.nav .links{order:3;flex-basis:100%;gap:20px}.nav .cta{margin-left:auto}}</style>`);
document.body.insertAdjacentHTML('afterbegin',`<nav class="nav">${a('index.html','<svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="0.6" y="0.6" width="18.8" height="18.8" rx="4.6" fill="#1a0b4d" stroke="rgba(255,255,255,0.4)" stroke-width="1.2"/><line x1="9.2" y1="10" x2="10.8" y2="10" stroke="#cfc6f5" stroke-width="1.4" stroke-linecap="round"/><circle cx="6.8" cy="10" r="2.3" fill="#ffffff"/><circle cx="13.2" cy="10" r="2.3" fill="#ffb86b"/></svg><span>PiQuard</span>','brand')}<div class="links">${a('index.html','Home')}${a('approach.html','Our approach')}${a('why.html','Why QSVM?')}${a('team.html','Team and Tech')}</div><a class="cta" href="${dashUrl}" target="_blank" rel="noopener">Try PiQuard ↗</a><a class="repo" href="https://github.com/Ullas-007/unisys-codered-qsvm" target="_blank" rel="noopener">GitHub repo ↗</a></nav>`)})();
(()=>{const still=matchMedia('(prefers-reduced-motion: reduce)').matches,clamp=v=>Math.min(1,Math.max(0,v));let p=0;
(function f(){const c=document.querySelector('.fs-cards'),h=document.querySelector('.fs-hero');if(c&&h){const goal=still?0:clamp(scrollY/(c.offsetHeight-innerHeight));p+=(goal-p)*.09;
c.firstChild.style.setProperty('--e',(p*p*(3-2*p)).toFixed(4));document.documentElement.style.setProperty('--reveal',clamp((scrollY-h.offsetTop)/(innerHeight*.8)-.15))}requestAnimationFrame(f)})()})();
