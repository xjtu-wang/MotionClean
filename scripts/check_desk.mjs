// Run a local, offline browser smoke without a dev server or a downloaded test framework.
import {spawn} from 'node:child_process'
import {mkdirSync, mkdtempSync, writeFileSync, readFileSync, readdirSync} from 'node:fs'
import {resolve,join} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {setTimeout as delay} from 'node:timers/promises'
const page=resolve(process.argv[2],'index.html')
const work=resolve(process.argv[3]||'.work/browser')
mkdirSync(work,{recursive:true})
const tmp=mkdtempSync(join(work,'session-'))
const chrome=spawn(process.env.CHROME||'google-chrome-stable',[
 '--headless=new','--disable-dev-shm-usage','--disable-gpu','--no-first-run','--no-default-browser-check',
 '--disable-extensions','--disable-sync','--disable-component-update','--disable-background-networking',
 '--host-resolver-rules=MAP * ~NOTFOUND','--remote-debugging-pipe','--user-data-dir='+tmp,'about:blank'],
 {stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,TMPDIR:tmp,XDG_CACHE_HOME:tmp,XDG_CONFIG_HOME:tmp}})
let current=0, input='', session
const awaiting=new Map(),errors=[]
chrome.stderr.on('data',buf=>{const s=buf.toString();if(s.includes('FATAL')||s.includes('sandbox'))console.error(s.slice(0,500))})
chrome.stdio[4].on('data',buf=>{
 input+=buf.toString()
 let i
 while((i=input.indexOf('\0'))!==-1){
  const msg=JSON.parse(input.slice(0,i));input=input.slice(i+1)
  if(msg.method==='Runtime.exceptionThrown')errors.push(msg.params.exceptionDetails.exception?.description)
  const job=awaiting.get(msg.id)
  if(job){awaiting.delete(msg.id);msg.error?job.reject(new Error(msg.error.message)):job.resolve(msg.result)}
 }
})
const send=(method,params={},sessionId=session)=>new Promise((resolve,reject)=>{
 const id=++current;awaiting.set(id,{resolve,reject})
 chrome.stdio[3].write(JSON.stringify({id,sessionId,method,params})+'\0')
})
const ev=async expression=>{
 const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})
 if(r.exceptionDetails)throw Error(r.exceptionDetails.exception.description)
 return r.result.value
}
async function until(expr){
 for(let i=0;i<60;i++){if(await ev(expr))return;await delay(100)}
 throw Error('Condition timed out '+expr+' '+errors)
}
const limit=setTimeout(()=>{chrome.kill();console.error('No browser response');process.exit(1)},30000)
try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'})
 session=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId
 await send('Page.enable');await send('Runtime.enable')
 await send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:tmp})
 await send('Page.navigate',{url:pathToFileURL(page).href})
 await until('document.getElementById("video")?.readyState >= 3')
 assert.equal(await ev('el("video").poster'),"")
 assert.equal(await ev('el("clock").textContent==="源帧 "+current().overview_frames[0]'),true)
 await ev("el('video').play()")
 await until("el('video').currentTime>0.18")
 await ev("el('video').pause();el('video').currentTime=0")
 await until('el("clock").textContent==="源帧 "+current().overview_frames[0]')
 const info=await ev('({code:current().case_id,cases:cases.length,hidden:el("reveal").open,width:el("video").videoWidth,source:el("range").innerText})')
 assert.equal(info.width,1200);assert.equal(info.hidden,false)
 for(const [width,height] of [[1440,1000],[390,900]]){
  await send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false})
  await delay(250)
  assert.equal(await ev('document.documentElement.scrollWidth<=innerWidth'),true,'overflow '+width)
  const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false})
  writeFileSync(join(work,width+'.png'),Buffer.from(data,'base64'))
 }
 await ev("el('detail').click()")
 await until("el('video').readyState>=3&&el('video').currentSrc.includes('detail.mp4')")
 assert(Math.abs(await ev("el('video').duration*30-current().detail_frames.length"))<.1)
 await ev("el('video').currentTime=4/30")
 await until("el('clock').textContent==='源帧 '+current().detail_frames[4]")
 await ev("el('keys').children[0].click()")
 await until("el('image').naturalWidth===1200")
 assert.equal(await ev("el('image').hidden"),false)
 await ev("el('keys').children[0].dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}))")
 assert.equal(await ev('frameIndex'),1)
 await ev("el('verdict').requestSubmit()")
 assert.equal(await ev("el('feedback').innerText.includes('请分别')"),true)
 for(const id of ['quality','support','interaction'])await ev("el('"+id+"').querySelector('input').click()")
 await ev("el('interaction').querySelector('input[value=unknown]').click()")
 assert.equal(await ev("new FormData(el('verdict')).getAll('interaction').length"),1)
 await ev("el('verdict').requestSubmit()")
 assert.equal(await ev("Object.values(saved).filter(x=>x.recorded).length"),1)
 await ev("el('export').click()")
 await delay(400)
 const file=join(tmp,readdirSync(tmp).find(n=>n.startsWith('MotionClean-')&&n.endsWith('.json')))
 const output=JSON.parse(readFileSync(file,'utf8'))
 assert.equal(output.decisions.length,1)
 writeFileSync(join(work,'fixture-ballot.json'),JSON.stringify(output))
 await ev("saved={};persist();show(0)")
 const doc=await send('DOM.getDocument')
 const {nodeId}=await send('DOM.querySelector',{nodeId:doc.root.nodeId,selector:'#file'})
 await send('DOM.setFileInputFiles',{nodeId,files:[file]})
 await until("Object.values(saved).length===1")
 if(await ev('!!current().evidence')){
   await ev("el('reveal').open=true")
   await until("el('revealed').querySelector('img')?.naturalWidth===1200")
   await ev("el('revealed').querySelector('video').play()")
   await until("el('revealed').querySelector('video').currentTime>0.2")
 }
 assert.deepEqual(errors,[])
 console.log(JSON.stringify({page,info,checks:'playback detail keyframes keyboard form export import evidence desktop mobile',errors}))
}finally{
 clearTimeout(limit);chrome.kill('SIGTERM')
}
