const $ = id => document.getElementById(id);
let current, noiseData, results, timer = null, request = 0;
const colors = {point:'#61dfc4', real:'#ad9cff', grid:'#27374a', text:'#aab9ca'};
function context(id) {
  const canvas = $(id), rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width*dpr); canvas.height = Math.round(rect.height*dpr);
  const ctx = canvas.getContext('2d'); ctx.scale(dpr,dpr);
  return [ctx,rect.width,rect.height];
}
function points(id, data, color, extent=1.5) {
  const [ctx,w,h] = context(id), scale = Math.min(w,h)*0.92/(2*extent);
  ctx.strokeStyle=colors.grid; ctx.lineWidth=1;
  for(let k=-6;k<=6;k++){
    const offset=k*0.5*scale;
    ctx.beginPath();ctx.moveTo(w/2+offset,0);ctx.lineTo(w/2+offset,h);ctx.stroke();
    ctx.beginPath();ctx.moveTo(0,h/2+offset);ctx.lineTo(w,h/2+offset);ctx.stroke();
  }
  ctx.fillStyle=color;ctx.globalAlpha=.8;
  for(const [x,y] of data || []){ctx.beginPath();ctx.arc(w/2+x*scale,h/2-y*scale,2.1,0,Math.PI*2);ctx.fill();}
  ctx.globalAlpha=1;
}
function lossPlot() {
  const [ctx,w,h]=context('loss'); if(!current)return;
  const a=current.loss, max=Math.max(...a)*1.08, pad=38, bottom=h-28;
  ctx.strokeStyle=colors.grid;ctx.fillStyle=colors.text;ctx.font='11px system-ui';
  for(let i=0;i<=4;i++){let y=bottom-(bottom-12)*i/4;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-8,y);ctx.stroke();ctx.fillText((max*i/4).toFixed(2),2,y+4);}
  const px=i=>pad+(w-pad-10)*i/Math.max(1,a.length-1), py=v=>bottom-(bottom-12)*v/max;
  ctx.strokeStyle=colors.point;ctx.lineWidth=2;ctx.beginPath();
  a.forEach((v,i)=>i?ctx.lineTo(px(i),py(v)):ctx.moveTo(px(i),py(v)));ctx.stroke();
  const i=Number($('epoch').value)-1;
  ctx.fillStyle=colors.real;ctx.beginPath();ctx.arc(px(i),py(a[i]),4,0,7);ctx.fill();
  ctx.fillStyle=colors.text;ctx.fillText('1',pad,h-7);ctx.fillText(String(a.length),w-28,h-7);
}
function render(){
  if(!current)return;
  const snap=current.snapshots.find(s=>s.epoch===Number($('epoch').value)) || current.snapshots[0];
  const step=Number($('step').value);
  $('stepLabel').textContent=step+' / 100';
  points('generated',snap.frames[step],colors.point,1.5+2*(1-step/100));points('real',current.real,colors.real);
  lossPlot();
  $('status').textContent='Época '+snap.epoch+' · Chamfer '+snap.chamfer.toFixed(4)+' · erro '+current.loss[snap.epoch-1].toFixed(4);
  renderNoise();
}
function renderNoise(){
  if(!noiseData)return;
  const t=Number($('noiseStep').value);$('noiseLabel').textContent=t;
  points('noise',noiseData[$('schedule').value].frames[t],colors.point,1.5+2*t/99);
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='▶ Reproduzir';}
async function load(){
  stop();const token=++request;
  try{
    const r=await fetch('data/'+$('schedule').value+'-'+$('seed').value+'.json');
    if(!r.ok)throw Error('Dados indisponíveis');
    const data=await r.json();if(token!==request)return;
    current=data;
    const previous=$('epoch').value;
    $('epoch').replaceChildren(...data.snapshots.map(s=>new Option(s.epoch,s.epoch)));
    $('epoch').value=data.snapshots.some(s=>String(s.epoch)===previous)?previous:String(data.snapshots.at(-1).epoch);
    render();
  }catch(e){$('status').textContent='Falha ao carregar dados. Abra o painel por um servidor HTTP.';}
}
function summary(){
  if(!results)return;
  const root=$('results');root.replaceChildren();
  const groups=['linear','cosine'].map(s=>{const a=results.filter(r=>r.schedule===s).map(r=>r.chamfer);return [s,a.reduce((x,y)=>x+y,0)/a.length,a];});
  const max=Math.max(...groups.map(g=>g[1]));
  for(const [s,mean,values] of groups){
    const row=document.createElement('div');row.className='barrow';
    row.textContent=(s==='linear'?'Linear':'Cosseno')+' · '+mean.toFixed(4)+' ('+values.map(v=>v.toFixed(4)).join(', ')+')';
    const bar=document.createElement('div');bar.className='bar '+s;bar.style.width=100*mean/max+'%';row.append(bar);root.append(row);
  }
}
$('schedule').onchange=load;$('seed').onchange=load;$('epoch').onchange=()=>{stop();render();};
$('step').oninput=()=>{stop();render();};$('noiseStep').oninput=renderNoise;
$('play').onclick=()=>{if(timer!==null){stop();return;}if(!current)return;
  if(Number($('step').value)>=100)$('step').value=0;
  $('play').textContent='Ⅱ Pausar';timer=setInterval(()=>{let t=Number($('step').value)+1;$('step').value=Math.min(100,t);render();if(t>=100)stop();},80);
};
window.addEventListener('resize',render);
Promise.all([fetch('data/noise.json').then(r=>r.json()),fetch('data/results.json').then(r=>r.json())])
  .then(([n,r])=>{noiseData=n;results=r;summary();renderNoise();}).catch(()=>{});
load();
