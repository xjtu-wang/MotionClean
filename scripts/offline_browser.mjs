// Run a local, offline browser smoke without a dev server or a downloaded test framework.
import {spawn} from 'node:child_process'
import {mkdirSync, mkdtempSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {setTimeout as delay} from 'node:timers/promises'

export async function checkOffline(page,work,inspect){
mkdirSync(work,{recursive:true})
// Chromium puts its local sockets under the profile's temporary directory.
// In a nested checkout the screenshot directory can exhaust the Unix path limit.
const short=Buffer.byteLength(work)>47
const root=short?join(process.cwd(),'.work'):work
mkdirSync(root,{recursive:true})
const tmp=mkdtempSync(join(root,short?'b-':'session-'))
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
  if(msg.method==='Network.requestWillBeSent'&&/^https?:/.test(msg.params.request.url))errors.push('network access')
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
 await send('Page.enable');await send('Runtime.enable');await send('Network.enable')
 await send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:tmp})
 await send('Page.navigate',{url:pathToFileURL(page).href})
 await inspect({page,work,tmp,send,ev,until,delay,errors})
}finally{
 clearTimeout(limit);chrome.kill('SIGTERM')
}
}
