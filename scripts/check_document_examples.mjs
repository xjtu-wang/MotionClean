import {checkOffline} from "./offline_browser.mjs"
import {resolve,join} from "node:path"
import {writeFileSync} from "node:fs"
import assert from "node:assert/strict"
const work=resolve(".work/quality-examples")
await checkOffline(join(work,"index.html"),work,async({ev,send,until,errors,delay})=>{
  await until("document.body?.dataset.ready==='true'")
  async function snap(name,width=1290,height=940){
    await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false})
    await delay(90)
    assert(await ev("document.documentElement.scrollWidth<=innerWidth"),"overflow "+name)
    const {data}=await send("Page.captureScreenshot",{format:"png"})
    writeFileSync(join(work,name+".png"),Buffer.from(data,"base64"))
  }
  assert.equal(await ev("list.length"),10)
  for (let i=0;i<10;i++){
    await ev("$('nav').children["+i+"].click()")
    assert(await ev("m.lo===k+m.start && $('title').textContent===m.title"))
    assert(await ev("Object.values(m.traces).every(t=>t.keep.length===m.original.length)"))
    assert(await ev("m.original.every(p=>p.every(x=>x.length===3&&x.every(Number.isFinite)))"))
    assert(!await ev("/undefined|NaN/.test(document.body.innerText)"))
    if(i===0)await snap("walk")
    if(i===4){
      assert.equal(await ev("m.delta[k].toFixed(2)"),"62.39")
      assert(await ev("Object.values(m.traces).every(t=>t.keep[k]===-1 && t.keep[k-1]===1 && t.keep[k+1]===1)"))
      await snap("seam")
    }
    if(i===6)await snap("twist")
    if(i===8){
      assert(await ev("!m.traces.incomplete.keep[k] && m.traces.practical_solved5.keep[k]"))
      await snap("run")
    }
    await ev("$('forth').click()")
    assert(await ev("k===m.lo-m.start+1"))
    await ev("$('key').click()")
    await ev("$('play').click()")
    await delay(50)
    assert(await ev("play && k<m.lo-m.start"))
    await ev("$('play').click()")
  }
  await ev("show(4)")
  await snap("narrow",375,980)
  await snap("tiny",320,812)
  assert.deepEqual(errors,[])
  console.log("10 recordings inspected on a shared native clock, including 3 injected cases")
})
await checkOffline(join(work,"bridges.html"),work,async({ev,send,until,errors,delay})=>{
  await until("document.body?.dataset.ready==='true'")
  assert.equal(await ev("list.length"),24)
  let n=0
  for(let i=0;i<24;i++){
    await ev("$('nav').children["+i+"].click()")
    assert(await ev("m.bridges.index===active+1 && m.bridges.gaps.length===$('jump').children.length"))
    const count=await ev("m.bridges.gaps.length")
    for(let j=0;j<count;j++){
      await ev("$('jump').children["+j+"].click()")
      assert(await ev("m.lo===m.start+k && m.lo===m.bridges.gaps["+j+"][0]"))
      assert(await ev("!m.traces.pressure0.keep.slice(k,m.hi-m.start).some(Boolean) && m.traces.load.keep.slice(k,m.hi-m.start).some(Boolean)"))
      if(await ev("!!m.bridges.tests")){
      assert(await ev("!$('checks').hidden && $('offsets').children.length===4 && $('certificates').children.length===4 && $('checkTitle').textContent.includes('['+m.lo+', '+m.hi+')')"))
      assert(await ev("$('offsets').querySelectorAll('.stable').length===m.bridges.tests["+j+"].filter(t=>t[2]).length"))
      }else assert(await ev("$('checks').hidden"))
      assert(await ev("m.traces.practical_solved5.keep.every(Boolean) && $('stats').children.length===4"))
      assert(!await ev("/undefined|NaN|Infinity/.test(document.body.innerText)"))
      await ev("$('forth').click();$('key').click()")
      assert(await ev("k===m.lo-m.start"))
      n++
    }
  }
  assert.equal(n,38)
  await ev("location.hash='1-3'")
  await until("m.lo===6454 && k===83")
  for(const [name,width,height] of [["bridges",1340,1090],["bridges-phone",360,1040],["certainty",1280,750],["certainty-phone",365,900]]){
    await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false})
    if(name.startsWith("certainty"))await ev("$('checks').scrollIntoView()")
    await delay(140)
    assert(await ev("document.documentElement.scrollWidth<=innerWidth"),"overflow "+name)
    const {data}=await send("Page.captureScreenshot",{format:"png"})
    writeFileSync(join(work,name+".png"),Buffer.from(data,"base64"))
  }
  assert.deepEqual(errors,[])
  console.log("24 full clips and 38 pressure-sensitive gaps checked")
})
