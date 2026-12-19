import assert from "node:assert/strict"
import {writeFileSync} from "node:fs"
import {join,resolve} from "node:path"
import {checkOffline} from "./offline_browser.mjs"

const film=process.argv.includes("--movie")
const page=film?".work/run-break-review-01/index.html":"evidence/lafan/run-review.html"
const work=resolve(".work/run-browser")
await checkOffline(resolve(page),work,async({send,ev,until,errors,delay})=>{
 await until("document.querySelectorAll('#playlist button').length===13")
 async function snap(name,width,height){
   await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false})
   await delay(100)
   assert(await ev("document.documentElement.scrollWidth<=innerWidth"),"overflow "+name)
   assert(!await ev("/undefined|NaN|Infinity/.test(document.body.innerText)"))
   const {data}=await send("Page.captureScreenshot",{format:"png",captureBeyondViewport:false})
   writeFileSync(join(work,name+".png"), Buffer.from(data,"base64"))
 }
 const click=id=>ev("el('"+id+"').click()")
 const choose=(key,value)=>ev("el('"+key+"').value="+JSON.stringify(value)+";el('"+key+"').onchange()")
 const here=async f=>{
   await until("current==="+f)
   if(film)await until("!video.hidden&&!video.seeking&&video.readyState>=2&&Math.floor(video.currentTime*10)===chapters[active][3]+current-start")
 }
 await here(3142)
 assert.equal(await ev("el('current').textContent"),"筛出 · 无接触，所需合力超限")
 await snap(film?"video":"table",1340,990)
 await click("back");await here(3141)
 assert.equal(await ev("el('current').textContent"),"保留")
 await click("next");await here(3142)
 await choose("scope","focus")
 assert.equal(await ev("selected.length"),15)
 await click("nextPage");assert.equal(await ev("el('items').children.length"),5)
 await choose("scope","only")
 assert.equal(await ev("selected.length"),1589)
 await choose("scope","boundary")
 assert.equal(await ev("selected.length"),5)
 await choose("scope","all")
 await choose("reason","1")
 assert.equal(await ev("selected.length"),1799)
 await choose("take","0")
 assert.equal(await ev("selected.length"),466)
 await choose("reason","")
 await ev("el('items').querySelector('button').click()")
 assert(await ev("active===-1 && video.hidden && current===370"))
 for(const [id,f] of [3142,2827,4195,1333,2469,1349,1271,3177,6059,3994,3172,7095,2177].entries()){
   await ev("el('playlist').children["+id+"].click()");await here(f)
   assert.notEqual(await ev("el('current').textContent"),"保留")
 }
 await ev("scrollTo(0,0)")
 await snap(film?"movie-small":"table-small",360,916)
 await snap(film?"movie-mini":"table-mini",320,910)
 await ev("el('playlist').children[0].click()")
 await here(3142)
 if(film){
    await click("play");await until("current>3112 && current<3140 && !video.paused")
    await click("jump");await here(3142)
    assert(await ev("video.paused"))
 }
 assert.deepEqual(errors,[])
 console.log("Run review verified",page)
})
