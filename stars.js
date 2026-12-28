(()=>{const c=document.createElement('canvas'),x=c.getContext('2d'),still=matchMedia('(prefers-reduced-motion: reduce)').matches;c.id='scene';document.body.prepend(c);
const s=Array.from({length:260},()=>[Math.random(),Math.random(),Math.random()*1.8+.4]);
function size(){c.width=innerWidth;c.height=innerHeight}addEventListener('resize',size);size();
(function f(t){x.clearRect(0,0,c.width,c.height);for(const [a,b,r] of s){const y=((b*c.height-(still?0:t*r*.008)-scrollY*r*.1)%c.height+c.height)%c.height;x.fillStyle=`rgba(255,255,255,${.3+r*.3})`;x.beginPath();x.arc(a*c.width,y,r,0,7);x.fill()}requestAnimationFrame(f)})(0)})();
