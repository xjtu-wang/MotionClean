// Exercise every configuration offline, with all network hostnames disabled.
import {writeFileSync} from 'node:fs'
import {resolve,join} from 'node:path'
import assert from 'node:assert/strict'
import {checkOffline} from './offline_browser.mjs'

const page=resolve('evidence/validation/index.html')
const work=resolve('.work/result-browser')
await checkOffline(page,work, async({send,ev,until,delay,errors})=>{
  await until("document.getElementById('faultPlot')?.querySelectorAll('tbody tr').length===3")
  const click=async sel=>ev('document.querySelector('+JSON.stringify(sel)+').click()')
  const select=async(id,v)=>ev("el('"+id+"').value="+JSON.stringify(v)+";el('"+id+"').onchange()")
  async function shot(name,width=1440,height=1040){
    await send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false})
    await delay(75)
    assert(await ev('document.documentElement.scrollWidth<=innerWidth'),'viewport '+name)
    assert(!await ev('/NaN|undefined|Infinity/.test(document.body.innerText)'))
    const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false})
    writeFileSync(join(work,name+'.png'),Buffer.from(data,'base64'))
  }
  assert.equal(await ev("el('costs').textContent.includes('漏放 40 个中心，另损失 30 个')"),true)
  assert.equal(await ev("el('faultPlot').innerText.includes('502 / 504')"),true)
  await shot('quality')
  await shot('narrow',390,1000)
  await click('#align')
  assert.equal(await ev("el('costs').textContent.includes('漏放 0 个中心，另损失 0 个')"),true)
  await click('[data-split=calibration]')
  assert.equal(await ev("el('faultPlot').innerText.includes('162 / 162')"),true)
  const checks=await ev(`(()=>{
    let comparisons=0
    for(const cohort of ['development','calibration']){
      split=cohort
      for(const f of el('fault').options){
        el('fault').value=f.value
        for(const opt of el('extra').options) {
          const s=one('faults',{fault:f.value,method:opt.value||'fusion'})
          if(!s||s.event_count<=0||s.new_hit>s.event_count||s.unsafe_centers_s>s.required_blocked_s+1e-6)throw Error('Missing or bad value '+opt.value+' '+f.value)
          comparisons++
        }
        quality()
        if(/NaN|undefined|Infinity/.test(el('quality').textContent))throw Error(f.value)
      }
      for(const opt of el('extra').options){el('extra').value=opt.value;quality()}
      for(const item of el('metric').options){el('metric').value=item.value;coverage()}
    }
    return comparisons
  })()`)
  await select('extra','raw-no-pace-repeat')
  await shot('compact',320,1000)
  await click('[data-split=development]')
  await click('[data-page=scene]')
  await shot('scene')
  await select('bCount','all')
  assert.equal(await ev("el('bPlot').querySelectorAll('tbody tr').length"),18)
  await shot('scene-mobile',360,830)
  await click('[data-page=coverage]')
  await select('metric','ankles')
  await shot('coverage')
  await click('[data-budget="120"]')
  assert(await ev("el('sample').innerText.includes('25.00%')"))
  await shot('coverage-mobile',390,900)
  await click('[data-page=verification]')
  await shot('receipt')
  assert(await ev("el('checks').innerText.includes('1,354,409')"))
  await shot('receipt-mobile',390,900)
  assert.deepEqual(errors,[])
  console.log(JSON.stringify({checks,errors,work}))
})
