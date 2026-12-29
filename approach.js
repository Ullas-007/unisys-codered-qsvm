(()=>{const S=[
['Input checks','Every request is validated before any model sees it.','#38bdf8',[['Rejected with HTTP 422','NaN or infinite values, wrong shape, negative amounts'],['Never accepted','Card numbers and other personal fields'],['Retries','Same transaction ID is not scored or logged twice']]],
['Feature preparation','Features are scaled and reduced without leaking test data.','#22d3ee',[['Fitted','Inside each cross-validation fold only'],['Compared','PCA and mutual-information selection'],['Quantum input','4 features, one per qubit']]],
['Logistic regression','Stage 1 gives a fast, calibrated fraud probability, p.','#34d399',[['Calibration','Platt (sigmoid) scaling'],['Role','First opinion, and the fallback if Stage 2 fails'],['Also benchmarked','XGBoost and LR + XGBoost soft voting, as selectable modes']]],
['Confidence gate','Only unsure payments go on to the quantum model.','#fbbf24',[['Gray zone','p from 0.20 to 0.80'],['Outside it','Decided on the fast path'],['Escalated in our test','4% of payments']]],
['Quantum SVM','Stage 2 compares the payment with past ones using a quantum kernel.','#f472b6',[['Circuit','4-qubit ZZ feature map'],['Simulator','PennyLane lightning.qubit'],['Cost to scale','Kernel work grows with the square of training size']]],
['3-tier verdict','Every payment maps to APPROVE, REVIEW, or BLOCK with a policy action and reason code.','#c084fc',[['APPROVE (p < t*)','ALLOW · TIER_APPROVE — auto-clear low-risk payments'],['REVIEW (t* \u2264 p < 0.80)','STEP_UP_OR_REVIEW · TIER_REVIEW_STEP_UP — step-up auth or analyst review'],['BLOCK (p \u2265 0.80)','DENY · TIER_BLOCK — auto-decline high-risk fraud']]],
['Safety net','The service keeps answering when the quantum step misbehaves.','#fb7185',[['Timeout','After 2 s, p is used alone'],['Circuit breaker','Skips Stage 2 after repeated failures, then probes it again'],['Audit','Decisions written to a shadow log']]]];
const $=s=>document.querySelector(s),stack=$('#stack'),box=$('#scroll'),still=matchMedia('(prefers-reduced-motion: reduce)').matches,N=S.length-1;
stack.innerHTML='<i id="floor"></i>'+S.map(([n,,c],i)=>`<button class="slab" style="--c:${c}"><span>${n}</span></button>`).join('')+'<i id="packet"></i>';
$('#info').insertAdjacentHTML('beforeend','<dl id="facts"></dl><div id="rail">'+S.map(s=>`<button style="--c:${s[2]}" aria-label="${s[0]}"></button>`).join('')+'</div>');
const el=[...stack.querySelectorAll('.slab')],rail=[...$('#rail').children];let p=0,last=-1;
const go=i=>scrollTo({top:box.offsetTop+(box.offsetHeight-innerHeight)*i/N,behavior:still?'auto':'smooth'});
[el,rail].forEach(a=>a.forEach((e,i)=>e.onclick=()=>go(i)));
function show(n){const d=n>last?1:-1;last=n;const[name,text,c,f]=S[n];$('#name').textContent=name;$('#text').textContent=text;
$('#facts').innerHTML=f.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');$('#info').style.setProperty('--c',c);
rail.forEach((r,i)=>r.classList.toggle('on',i===n));
if(!still)[$('#name'),$('#text'),...$('#facts').children].forEach((e,i)=>e.animate([{opacity:0,transform:`translateY(${d*22}px)`,filter:'blur(6px)'},{opacity:1,transform:'none',filter:'blur(0)'}],{duration:520,delay:i*65,easing:'cubic-bezier(.2,.8,.2,1)',fill:'backwards'}))}
(function frame(t){const goal=Math.max(0,Math.min(1,(scrollY-box.offsetTop)/(box.offsetHeight-innerHeight)));p+=(goal-p)*(still?1:.085);
const x=p*N,n=Math.round(x),open=Math.min(1,x),gap=20+open*34;
stack.style.transform=`rotateX(57deg) rotateZ(${-42+(still?0:Math.sin(t/2400)*5)+p*14}deg)`;
el.forEach((e,i)=>{let w=Math.max(0,1-Math.abs(i-x));w=w*w*(3-2*w);
e.style.transform=`translateZ(${(N/2-i)*gap+w*14}px) translate(${w*46}px,${-w*46}px) scale(${1+w*.08})`;e.style.opacity=.55+.45*Math.max(w,1-open);e.classList.toggle('on',i===n)});
$('#packet').style.transform=`translateZ(${(N/2-x)*gap+34}px)`;
$('#floor').style.transform=`translateZ(${-N/2*gap-50}px)`;
if(n!==last)show(n);requestAnimationFrame(frame)})(0)})();
