import assert from "node:assert/strict"
import {writeFileSync} from "node:fs"
import {join, resolve} from "node:path"
import {checkOffline} from "./offline_browser.mjs"

const page=resolve("evidence/lafan/index.html")
const work=resolve(".work/lafan-browser")
await checkOffline(page,work,async({send,ev,until,delay,errors})=>{
  await until("document.querySelectorAll('#groupTable tbody tr').length===15")
  const tab=async name=>ev("document.querySelector('[data-page="+name+"]').click()")
  const select=async(key,value)=>ev("el('"+key+"').value="+JSON.stringify(value)+";el('"+key+"').onchange()")
  const expect=async(id,value)=>assert((await ev("el('"+id+"').innerText")).includes(value),id+" "+value)
  async function shot(name,width=1360,height=1000){
    await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false})
    await delay(60)
    assert(await ev("document.documentElement.scrollWidth<=innerWidth"),"overflow "+name)
    assert(!await ev("/NaN|undefined|Infinity/.test(document.body.innerText)"))
    const {data}=await send("Page.captureScreenshot",{format:"png",captureBeyondViewport:false})
    writeFileSync(join(work,name+".png"),Buffer.from(data,"base64"))
  }
  await expect("headline","69.17%")
  for(const name of ["bridge","clearance","coverage"]){
    await ev("location.hash="+JSON.stringify(name))
    await until("!el('"+name+"').hidden && document.querySelector('nav button[aria-pressed=true]').dataset.page==='"+name+"'")
  }
  await expect("startsTable","207,821")
  await shot("all")
  await shot("all-small",360,1000)
  await select("mode","return")
  await expect("startsTable","320,929")
  await ev("document.querySelector('[data-group=walk]').click()")
  await expect("headline","92.60%")
  assert.equal(await ev("el('groupTable').querySelectorAll('tbody tr').length"),12)
  await tab("forces")
  await expect("factor","81,133")
  await select("physics","wrench")
  await expect("stress","14")
  await select("family","all")
  await expect("factor","318,555")
  await shot("forces")
  await shot("forces-small",320,1000)
  const views=await ev(`(()=>{
    let checks=0
    for(const group of el("family").options){
      el("family").value=group.value
      for(const sm of el("mode").options){
        el("mode").value=sm.value
        coverage(one("overall",{family:group.value}))
        if(el("startsTable").querySelectorAll("tbody tr").length!==3)throw Error("modes")
        checks++
      }
      for(const cm of el("cadence").options)for(const ph of el("physics").options){
        el("cadence").value=cm.value
        el("physics").value=ph.value
        forces(one("overall",{family:group.value}))
        if(el("factor").querySelectorAll("tbody tr").length!==3||/NaN|undefined|Infinity/.test(el("forces").textContent))throw Error("physics")
        checks++
      }
    }
    return checks
  })()`)
  await tab("bridge")
  await select("family","all")
  await expect("joinCompare","341,649")
  await expect("joined","341.50")
  await expect("joinSamples","227,720")
  await shot("bridge",1360,1130)
  await select("family","walk")
  await expect("joined","93.17%")
  await expect("joinCompare","80,938")
  await select("joinStart","return")
  await expect("joinSamples","79,884")
  await shot("bridge-tiny",320,1120)
  const joins=await ev(`(()=>{
    let tests=0
    for(const g of el("family").options) for(const opt of el("joinMode").options)for (const rule of el("joinStart").options){
      el("family").value=g.value
      el("joinMode").value=opt.value
      el("joinStart").value=rule.value
      render()
      const n=one("gaps",{family:g.value,arm:opt.value})
      if(!el("joinCompare").querySelector(".mark").innerText.includes(number(n.kept)))throw Error("bridge arm")
      if(/NaN|undefined|Infinity/.test(el("bridge").textContent))throw Error("bridge numbers")
      tests++
    }
    return tests
  })()`)
  await tab("clearance")
  await expect("soleCounterTable","5.51 mm")
  await expect("counterReason","近处标定偏差")
  await expect("falseSupport","11")
  assert.deepEqual(await ev(`Array.from(el("gapStress").querySelectorAll("tbody tr"),r=>Array.from(r.cells,c=>c.innerText))`),[
    ["3 mm","574","282","571","470","188"],
    ["12 mm","548","0","543","0","0"],
    ["24 mm","492","0","431","0","0"],
  ])
  await shot("clearance")
  const gaps=await ev(`(()=>{
    let checks=0
    for(const d of el("trueGap").options){
      el("trueGap").value=d.value
      render()
      if(el("soleCounterTable").querySelectorAll("tbody tr").length!==3||/NaN|undefined|Infinity/.test(el("clearance").innerText))throw Error("calibration")
      checks++
    }
    return checks
  })()`)
  await select("trueGap","18")
  await expect("soleCounterTable","8.51 mm")
  await shot("clearance-small",320,1000)
  await tab("stairs")
  await expect("real","5,907")
  await expect("limit","430")
  await shot("terrain")
  await select("set","extension")
  await expect("real","1,827")
  await select("levels","8")
  await expect("limit","825")
  await select("set","revised")
  await expect("real","232")
  await shot("terrain-small",390,900)
  await tab("queue")
  await expect("benefit","25 处")
  await shot("queue")
  await select("tier","stable_pressure")
  await expect("reviewList","没有完整缺口")
  await shot("queue-small",320,900)
  const cases=await ev(`(()=>{
    let n=0
    for(const a of el("subset").options)for(const b of el("tier").options)for(const c of el("budget").options){
      el("tier").value=b.value
      el("subset").value=a.value
      el("budget").value=c.value
      queue()
      if(/NaN|undefined|Infinity/.test(el("queue").innerText))throw Error("review")
      n++
    }
    for(const l of el("levels").options){
      el("levels").value=l.value
      boundaries()
      for(const h of el("rise").options){
        el("rise").value=h.value
        boundary()
        if(/NaN|undefined|Infinity/.test(el("limit").textContent))throw Error("steps")
        n++
      }
    }
    return n
  })()`)
  await send("Emulation.setEmulatedMedia",{features:[{name:"prefers-color-scheme",value:"dark"}]})
  await tab("coverage")
  await select("family","walk")
  await shot("walk-dark",1024,900)
  assert.deepEqual(errors,[])
  console.log({pairedSets:views,reviewAndLimits:cases,joins,gaps,deepLinks:3,network:0})
})
