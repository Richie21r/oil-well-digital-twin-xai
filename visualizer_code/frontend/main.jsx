import React, { useEffect, useMemo, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Canvas } from '@react-three/fiber'
import { ContactShadows, Environment, Html, OrbitControls, PerspectiveCamera } from '@react-three/drei'
import { Activity, AlertTriangle, BrainCircuit, CheckCircle2, ChevronDown, CircleGauge, Cpu, Database, Gauge, Layers3, RotateCcw, ShieldCheck, Waves } from 'lucide-react'
import './style.css'

const API = 'http://127.0.0.1:8000'
const fmt = (v, n=3) => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString(undefined,{maximumFractionDigits:n})
const pct = v => `${(Number(v||0)*100).toFixed(1)}%`

function Pipe({ start, end, radius=0.055, color='#7997a9' }) {
  const a = new THREE.Vector3(...start), b = new THREE.Vector3(...end)
  const mid = a.clone().add(b).multiplyScalar(0.5)
  const direction = b.clone().sub(a)
  return <mesh position={mid.toArray()} quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),direction.clone().normalize())}>
    <cylinderGeometry args={[radius,radius,direction.length(),16]} />
    <meshStandardMaterial color={color} metalness={0.72} roughness={0.3} />
  </mesh>
}
import * as THREE from 'three'

function SensorNode({ position, label, color='#47d7b0', onSelect, active }) {
  return <group position={position}>
    <mesh onClick={(e)=>{e.stopPropagation();onSelect(label)}} scale={active?1.3:1}>
      <sphereGeometry args={[0.105,20,20]}/>
      <meshStandardMaterial color={color} emissive={color} emissiveIntensity={active?1.5:0.55} metalness={0.25} roughness={0.25}/>
    </mesh>
    <Html distanceFactor={12} position={[0.13,0.12,0]} center>
      <button className={`scene-label ${active?'selected':''}`} onClick={(e)=>{e.stopPropagation();onSelect(label)}}>{label}</button>
    </Html>
  </group>
}

function WellScene({ risk=0, sensors=[], selected, setSelected }) {
  const danger = risk >= .5
  const accent = danger ? '#ff785f' : '#47d7b0'
  const sensorMap = useMemo(() => {
    const positions = {
      'ABER-CKP':[0.7,2.2,0.42], 'P-MON-CKP':[1.18,1.95,0.42], 'P-JUS-CKP':[1.18,1.55,0.42],
      'PT-P':[1.65,1.18,0.42], 'P-PDG':[-0.55,0.45,0.42], 'P-TPT':[-0.55,0.9,0.42],
      'P-ANULAR':[-0.9,1.25,0.42], 'ABER-CKGL':[0.65,1.3,-0.48], 'P-MON-CKGL':[0.25,1.05,-0.48],
      'P-JUS-CKGL':[0.25,0.78,-0.48], 'QGL':[0.0,0.52,-0.48], 'QBS':[1.45,0.58,-0.48],
      'P-JUS-BS':[1.6,0.85,-0.48], 'T-MON-CKP':[0.95,2.45,0.42], 'T-JUS-CKP':[1.4,1.72,0.42],
      'T-PDG':[-0.75,0.2,0.42], 'T-TPT':[-0.7,0.65,0.42], 'ESTADO-DHSV':[-0.28,0.35,0.42],
      'ESTADO-SDV-P':[1.78,1.15,0.42], 'ESTADO-W1':[1.92,1.42,0.42]
    }
    return positions
  }, [])
  return <Canvas shadows dpr={[1,1.8]}>
    <PerspectiveCamera makeDefault position={[4.8,3.7,7.4]} fov={42}/>
    <color attach="background" args={['#081521']}/>
    <fog attach="fog" args={['#081521',10,20]}/>
    <ambientLight intensity={0.8}/>
    <directionalLight position={[5,8,4]} intensity={2.1} castShadow/>
    <pointLight position={[-4,3,-3]} intensity={35} color="#2f8da7"/>
    <group position={[0,-0.7,0]}>
      {/* ground pad */}
      <mesh receiveShadow rotation={[-Math.PI/2,0,0]} position={[0,-0.08,0]}>
        <circleGeometry args={[3.7,64]}/><meshStandardMaterial color="#122633" metalness={0.15} roughness={0.88}/>
      </mesh>
      <gridHelper args={[7,28,'#1e4655','#142c3b']} position={[0,-0.065,0]}/>
      {/* wellhead base and vertical tree */}
      <mesh position={[0,0.12,0]} castShadow><cylinderGeometry args={[0.78,0.92,0.22,32]}/><meshStandardMaterial color="#536a77" metalness={0.75} roughness={0.32}/></mesh>
      <mesh position={[0,0.72,0]} castShadow><cylinderGeometry args={[0.34,0.42,1.05,24]}/><meshStandardMaterial color="#78909d" metalness={0.82} roughness={0.26}/></mesh>
      <mesh position={[0,1.28,0]} castShadow><cylinderGeometry args={[0.5,0.5,0.12,24]}/><meshStandardMaterial color="#b2c4cc" metalness={0.82} roughness={0.24}/></mesh>
      <mesh position={[0,1.64,0]} castShadow><cylinderGeometry args={[0.27,0.27,0.62,20]}/><meshStandardMaterial color="#657e8c" metalness={0.8} roughness={0.3}/></mesh>
      {/* choke body */}
      <mesh position={[0.78,1.75,0.1]} rotation={[0,0,-Math.PI/2]} castShadow><cylinderGeometry args={[0.24,0.24,0.65,20]}/><meshStandardMaterial color="#b57b43" metalness={0.72} roughness={0.3}/></mesh>
      <mesh position={[0.78,1.75,0.1]} castShadow><boxGeometry args={[0.42,0.42,0.42]}/><meshStandardMaterial color="#c38d50" metalness={0.65} roughness={0.32}/></mesh>
      {/* production path and gas lift line */}
      <Pipe start={[0.2,1.68,0.1]} end={[1.85,1.68,0.1]} radius={0.085}/>
      <Pipe start={[1.85,1.68,0.1]} end={[1.85,1.1,0.1]} radius={0.085}/>
      <Pipe start={[1.85,1.1,0.1]} end={[2.45,1.1,0.1]} radius={0.085}/>
      <Pipe start={[-1.8,0.25,-0.45]} end={[-1.8,1.85,-0.45]} radius={0.075} color="#4b9aa9"/>
      <Pipe start={[-1.8,1.85,-0.45]} end={[-0.25,1.85,-0.45]} radius={0.075} color="#4b9aa9"/>
      <Pipe start={[-0.25,1.85,-0.45]} end={[-0.25,0.7,-0.45]} radius={0.075} color="#4b9aa9"/>
      {/* flange rings */}
      {[0.35,0.62,0.91,1.12,1.43,1.82].map(y=><mesh key={y} position={[0,y,0]}><torusGeometry args={[y===1.12?0.43:0.35,0.035,8,28]}/><meshStandardMaterial color="#a9bac2" metalness={0.85} roughness={0.22}/></mesh>)}
      {/* alert beacon */}
      <mesh position={[0.03,2.24,0]}><sphereGeometry args={[0.12,20,20]}/><meshStandardMaterial color={accent} emissive={accent} emissiveIntensity={2}/></mesh>
      {Object.entries(sensorMap).map(([tag,pos]) => <SensorNode key={tag} position={pos} label={tag} color={tag===selected?'#ffffff':accent} active={tag===selected} onSelect={setSelected}/>)}
      <ContactShadows position={[0,-0.06,0]} opacity={0.35} scale={8} blur={2.4} far={3}/>
    </group>
    <Environment preset="city"/>
    <OrbitControls makeDefault enableDamping minDistance={4} maxDistance={13} maxPolarAngle={Math.PI*0.49}/>
  </Canvas>
}

function App(){
  const [status,setStatus] = useState(null)
  const [data,setData] = useState(null)
  const [scenario,setScenario] = useState('normal')
  const [selected,setSelected] = useState('PT-P')
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const [tick,setTick] = useState(0)
  async function refreshStatus(){
    try { const r=await fetch(`${API}/api/status`); setStatus(await r.json()) }
    catch { setStatus({model_status:'unavailable',error:'API not reachable. Start the FastAPI backend using README.md.'}) }
  }
  async function predict(nextScenario=scenario){
    setBusy(true);setError('')
    try{
      const r=await fetch(`${API}/api/predict`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scenario:nextScenario})})
      const body=await r.json()
      if(!r.ok) throw new Error(body.detail||'Prediction request failed')
      setData(body);setTick(v=>v+1)
    }catch(e){setError(e.message)}
    finally{setBusy(false)}
  }
  useEffect(()=>{refreshStatus()},[])
  useEffect(()=>{if(status?.model_status==='loaded') predict('normal')},[status?.model_status])
  const pred=data?.prediction
  const sensor=data?.sensors?.find(s=>s.tag===selected)
  const topSensitivity=data?.occlusion_sensitivity?.filter(x=>x.sensor).slice(0,7)||[]
  const riskDrivers=data?.risk_drivers||[]
  return <div className="app-shell">
    <header className="topbar">
      <div className="brand-mark"><Layers3 size={23}/></div>
      <div className="brand-copy"><div className="eyebrow">ADAPTIVE MULTIMODAL COGNITIVE DIGITAL TWIN</div><div className="brand-title">Well Asset <span>Intelligence</span></div></div>
      <div className="top-meta"><span className="status-dot"/><span>{status?.model_status==='loaded'?'MODEL CONNECTED':'MODEL NOT CONNECTED'}</span><span className="meta-divider"/><span>RESEARCH PROTOTYPE</span></div>
    </header>
    <main>
      <section className="hero-row">
        <div><div className="section-kicker">ASSET OVERVIEW / WELL-001-DEMO</div><h1>Production well <em>digital twin</em></h1><p>Short-horizon operational event forecasting · Petrobras 3W Dataset 2.0.0</p></div>
        <div className="scenario-select"><label htmlFor="scenario">SCENARIO REPLAY</label><select id="scenario" value={scenario} onChange={e=>{setScenario(e.target.value);predict(e.target.value)}}><option value="normal">Normal replay</option><option value="choke_restriction">Choke restriction (illustrative)</option><option value="flow_instability">Flow instability (illustrative)</option><option value="dhsv_state_demo">DHSV state demo (illustrative)</option><option value="sensor_dropout_demo">Sensor dropout demo</option></select><button className="icon-btn" onClick={()=>predict()} title="Refresh prediction"><RotateCcw size={16}/></button></div>
      </section>
      {status?.error && <div className="notice"><AlertTriangle size={17}/><div><b>Backend/model unavailable</b><br/>{status.error}<br/><small>Start the backend and verify the project root/model artifacts. The interface will not fabricate prediction results.</small></div></div>}
      {error && <div className="notice"><AlertTriangle size={17}/><div>{error}</div></div>}
      <section className="kpi-grid">
        <Kpi icon={<BrainCircuit/>} label="PREDICTED OPERATIONAL STATE" value={pred?.predicted_event||'Waiting for model'} sub={pred?`Class ${pred.predicted_class} · ${pct(pred.prediction_confidence)} top-class confidence`:'Requires connected saved model'} wide/>
        <Kpi icon={<CircleGauge/>} label="AGGREGATE EVENT RISK" value={pred?pct(pred.event_risk):'—'} sub={pred?`Validation-derived threshold ${pct(pred.risk_threshold)}`:'Not available'} alert={pred&&pred.event_risk>=pred.risk_threshold}/>
        <Kpi icon={<ShieldCheck/>} label="PROTOTYPE HEALTH INDICATOR" value={pred?`${fmt(pred.health_index,1)}/100`:'—'} sub="Derived from 1 − event risk; not physical health"/>
      </section>
      <section className="main-grid">
        <div className="panel scene-panel">
          <div className="panel-head"><div><div className="panel-title">3D ASSET VIEWPORT</div><div className="panel-subtitle">Drag to orbit · Scroll to zoom · Select sensor markers</div></div><span className={`pill ${data?.simulated?'simulated':'neutral'}`}>{data?.simulated?'SIMULATED SCENARIO':'REFERENCE REPLAY'}</span></div>
          <div className="scene-wrap"><WellScene risk={pred?.event_risk||0} sensors={data?.sensors||[]} selected={selected} setSelected={setSelected}/></div>
          <div className="scene-foot"><span><i className="legend-dot normal"/>Normal / lower model risk</span><span><i className="legend-dot alert"/>Elevated model risk</span><span><i className="legend-dot sensor"/>Selectable sensor</span></div>
        </div>
        <div className="right-stack">
          <div className="panel sensor-panel">
            <div className="panel-head"><div><div className="panel-title">SELECTED SENSOR</div><div className="panel-subtitle">Mapped to representative 3D component</div></div><Activity size={18}/></div>
            <div className="sensor-big"><div><span className="sensor-tag">{selected}</span><div className="sensor-value">{fmt(sensor?.value,4)}</div></div><span className="unit">{sensor?.unit||'engineering unit'}</span></div>
            <div className="sensor-select-wrap"><label>CHOOSE SENSOR</label><select value={selected} onChange={e=>setSelected(e.target.value)}>{(data?.sensors||[]).map(s=><option key={s.tag} value={s.tag}>{s.tag}</option>)}</select></div>
            <div className="sensor-list">{(data?.sensors||[]).slice(0,8).map(s=><button className={`sensor-row ${selected===s.tag?'active':''}`} key={s.tag} onClick={()=>setSelected(s.tag)}><span>{s.tag}</span><b>{fmt(s.value,4)}</b><small>{s.unit}</small></button>)}</div>
          </div>
          <div className="panel advice-panel"><div className="panel-head"><div><div className="panel-title">RECOMMENDED MAINTENANCE</div><div className="panel-subtitle">Model-informed advisory · operator approval required</div></div><ShieldCheck size={18}/></div><p>{data?.maintenance_recommendation||pred?.maintenance_recommendation||'Connect the saved model to load its event-specific recommendation.'}</p>
            {pred && <div className="maintenance-meta"><span>Predicted event</span><b>{pred.predicted_event}</b><span>Risk status</span><b className={pred.event_risk>=pred.risk_threshold?'risk-text':''}>{pred.event_risk>=pred.risk_threshold?'Above threshold':'Below threshold'}</b></div>}
            {!!(data?.evidence_sensors||pred?.evidence_sensors||[]).length && <div className="evidence-wrap"><span className="evidence-label">MODEL-ASSOCIATED EVIDENCE CHANNELS</span><div className="evidence-tags">{(data?.evidence_sensors||pred?.evidence_sensors||[]).map(tag=><button key={tag} onClick={()=>setSelected(tag)}>{tag}</button>)}</div></div>}
            <div className="disclaimer">Advisory only: verify against live process telemetry, approved operating envelopes, site procedures, and a qualified operator. This prototype does not issue work orders.</div></div>
        </div>
      </section>
      <section className="bottom-grid">
        <div className="panel explain-panel"><div className="panel-head"><div><div className="panel-title">WHY IS EVENT RISK ELEVATED?</div><div className="panel-subtitle">Local sensor-occlusion explanation · not causal attribution</div></div><BrainCircuit size={18}/></div>
          {riskDrivers.length ? <><p className="explain-intro">These channels increased the model's event-risk score in this replay when compared with the same window with that channel masked to baseline. They are the strongest model-sensitive risk drivers for this prediction, not proven physical causes.</p><div className="driver-table"><div className="driver-head"><span>Sensor</span><span>Current output</span><span>Risk change when masked</span></div>{riskDrivers.map(s=><div className="driver-row" key={s.sensor}><b>{s.sensor}</b><span>{fmt(s.current_value,4)} <small>{s.unit}</small></span><strong>+{Number(s.risk_delta_percentage_points??(Number(s.risk_delta_when_occluded||0)*100)).toFixed(2)} pp</strong></div>)}</div></> : <div className="empty-state">{pred ? 'No individual channel increased event risk by more than 1 percentage point in this window. Review the full sensitivity list below.' : 'Connect the saved model to calculate local sensor sensitivity.'}</div>}
          <div className="panel-subtitle explain-method">{data?.explainability_method||'Explanation method will appear after prediction.'}</div>
        </div>
        <div className="panel"><div className="panel-head"><div><div className="panel-title">FULL SENSOR SENSITIVITY RANKING</div><div className="panel-subtitle">Signed risk change after masking one channel</div></div><Activity size={18}/></div>
          {topSensitivity.length? <div className="sensitivity-list">{topSensitivity.map(s=><div className="sensitivity-row" key={s.sensor}><span>{s.sensor}</span><div className="bar-track"><div className={`bar-fill ${Number(s.risk_delta_when_occluded||0)<0?'bar-negative':''}`} style={{width:`${Math.min(100,Math.abs(Number(s.risk_delta_when_occluded||0))*400)}%`}}/></div><b className={Number(s.risk_delta_when_occluded||0)<0?'negative-delta':''}>{Number(s.risk_delta_when_occluded||0)>=0?'+':''}{(Number(s.risk_delta_when_occluded||0)*100).toFixed(2)} pp</b></div>)}</div>:<div className="empty-state">Sensitivity appears here when the saved model is connected.</div>}
        </div>
        <div className="panel"><div className="panel-head"><div><div className="panel-title">SYSTEM CONFIGURATION</div><div className="panel-subtitle">Read-only model metadata</div></div><Cpu size={18}/></div>
          <div className="config-rows"><ConfigRow label="Model" value={status?.model_type||'Unavailable'}/><ConfigRow label="Sensor set" value={status?.feature_set||'—'}/><ConfigRow label="Input window" value={`${status?.window||60} observations`}/><ConfigRow label="Forecast horizon" value={`+${status?.horizon||15} observations`}/><ConfigRow label="Sensor channels" value={status?.sensor_count||20}/><ConfigRow label="Feed" value="Scenario-perturbed replay"/></div>
        </div>
      </section>
      <footer><span>ADAPTIVE MULTIMODAL COGNITIVE DIGITAL TWIN FRAMEWORK</span><span>SIMULATED REPLAY · NOT LIVE TELEMETRY · NOT SAFETY-RATED</span></footer>
    </main>
  </div>
}
function Kpi({icon,label,value,sub,wide,alert}){return <div className={`kpi ${wide?'wide':''} ${alert?'kpi-alert':''}`}><div className="kpi-top"><span className="kpi-icon">{icon}</span><span className="kpi-label">{label}</span></div><div className="kpi-value">{value}</div><div className="kpi-sub">{sub}</div></div>}
function ConfigRow({label,value}){return <div className="config-row"><span>{label}</span><b>{value}</b></div>}

createRoot(document.getElementById('root')).render(<App/>)
