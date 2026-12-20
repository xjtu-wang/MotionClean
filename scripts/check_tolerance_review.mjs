// Headless offline regression for the source-level comparison.
import assert from "node:assert/strict"
import {writeFileSync} from "node:fs"
import {join,resolve} from "node:path"
import {checkOffline} from "./offline_browser.mjs"

const page=resolve("evidence/lafan/run-tolerance/index.html")
const work=resolve(".work/tolerance-browser")
await checkOffline(page,work,async({send,ev,until,errors,delay})=>{
  await until("document.body?.dataset.ready==='true'")
  async function snap(name,width=1360,height=940){
    await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false})
    await delay(80)
    assert(await ev("document.documentElement.scrollWidth<=innerWidth"),"page overflow "+name)
    assert(!await ev("/undefined|NaN|Infinity/.test(document.body.innerText)"),"bad number "+name)
    const {data}=await send("Page.captureScreenshot",{format:"png",captureBeyondViewport:false})
    writeFileSync(join(work,name+".png"),Buffer.from(data,"base64"))
  }
  const click=selector=>ev("document.querySelector("+JSON.stringify(selector)+").click()")
  const choose=(key,value)=>ev("$('"+key+"').value="+JSON.stringify(value)+";$('"+key+"').dispatchEvent(new Event('change'))")
  const tally=()=>ev("Array.from($('cells').children,x=>+x.dataset.n)")
  const values=(id,index)=>ev("Array.from($('"+id+"').querySelectorAll('tr')["+index+"].cells, x=>x.textContent)")
  assert.deepEqual(await tally(),[486166,44,9563,899])
  await snap("cross")
  await snap("phone",390,844)
  await snap("small",320,720)
  await click("#plus");assert.equal(await ev("pose"),149)
  await click("#next");assert.equal(await ev("pose"),196)
  await choose("frame",7380);assert.equal(await ev("pose"),7380)
  for(const key of await ev("Object.keys(views)")){
    await choose("view",key)
    for(let i=0;i<4;i++)await click("#cells button.c"+i)
  }
  await choose("view","native");assert.deepEqual(await tally(),[334331,108588,9228,44525])
  await choose("view","same_A");assert.deepEqual(await tally(),[333746,115038,3552,33830])
  await choose("view","matched");assert.deepEqual(await tally(),[255886,187033,6267,47486])
  await choose("family","run");await choose("view","A");assert.deepEqual(await tally(),[28762,1,118,79])
  await choose("take","run2_subject4");await click("#cells .c1");assert.equal(await ev("pose"),6018)
  await click("#reset");await snap("source",1120,1000)
  await click('button[data-tab="challenge"]')
  await snap("tests");await snap("tests-phone",385,840)
  assert.deepEqual((await values("tests",1)).slice(1),["453","93","0","187","173"])
  assert.deepEqual((await values("jitter",1)).slice(2,6),["495,729","817","285","492,339"])
  await choose("jKind","aligned/jitter_3")
  assert.equal((await values("jitter",1))[1],"17 / 39")
  assert.equal((await values("jitter",2))[1],"2 / 39")
  await choose("jKind","originals/foot1")
  assert.equal((await values("jitter",3))[1],"75 / 446")
  await choose("jLayer","R2")
  assert.equal((await values("jitter",1))[1],"181 / 250")
  await choose("replicate","batch")
  await choose("seam","cut")
  assert.deepEqual((await values("byError",1)).slice(1),["453","93","0","157","203"])
  await choose("seam","long")
  assert.deepEqual((await values("byError",1)).slice(1),["204","43","0","91","70"])
  await choose("hz","120");await choose("head","fixed")
  assert.equal((await values("holds",1))[2],"0")
  await choose("head","head");assert.equal((await values("holds",1))[2],"241")
  assert.equal((await values("scenes",1))[4],"3,237")
  await choose("unit","whole");assert.equal((await values("scenes",1))[5],"6")
  await click('button[data-tab="run"]')
  assert(await ev("$('variants').textContent.includes('464.63')"))
  await snap("run");await snap("run-phone",390,844)
  for(const k of ["p","h","t","f","guard","runTake","sort"]){
    const a=await ev("Array.from($('"+k+"').options,x=>x.value)")
    for(const v of a)await choose(k,v)
  }
  await click("#baseline")
  assert(await ev("$('readings').textContent.includes('470.73')"))
  await click('button[data-tab="policy"]')
  assert.deepEqual((await values("crossed",3)).slice(1,3),["17","102 / 102"])
  assert.deepEqual((await values("byDecision",1)).slice(1,5),["17","169","167","168"])
  await choose("gMode","shelf_30")
  const status=await ev("Array.from($('byDecision').querySelectorAll('tbody tr'),r=>Array.from(r.cells,c=>c.textContent))")
  assert.deepEqual(status.find(r=>r[0]==="都未拦截").slice(1,5),["39","387","385","386"])
  for(const v of await ev("Array.from($('gMode').options,x=>x.value)"))await choose("gMode",v)
  await snap("post");await snap("post-phone",390,844)
  for(const m of ["scene","trial","trial_vs_r2","trial_vs_anchor","quality"]){
    await choose("method",m)
    for(const scope of ["within","complete"]){
      await choose("postScope",scope)
      assert.equal(await ev("Array.from($('crossed').querySelectorAll('tbody tr'),r=>+r.cells[1].textContent).reduce((a,b)=>a+b)"),240)
    }
  }
  await click('button[data-tab="cross"]')
  assert.deepEqual(errors,[])
  console.log("Verified source intervals, four-way counts, paired trials, thresholds, and narrow screens")
})
