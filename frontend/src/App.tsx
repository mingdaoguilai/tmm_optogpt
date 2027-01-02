import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { ComparePage } from "./pages/ComparePage";
import { ForwardPage } from "./pages/ForwardPage";
import { InversePage } from "./pages/InversePage";
import { MaterialsPage } from "./pages/MaterialsPage";
import type { Candidate, CandidateDesignSnapshot, DesignRequirements, LongStackOptions, ManufacturingConstraints, HealthResponse, Material, PageId, SimulationRequest, TargetEditorState, TargetSpectrum } from "./types";
import { createTarget, downloadText } from "./utils";
import { editorFromSpectrum, editorToSpectrum, validateEditor } from "./targetEditor";
import { defaultConstraints, defaultRequirements, validateSettings } from "./designRequirements";
import { defaultRefinement, validateRefinement } from "./refinement";
import type { RefinementSettings } from "./types";
import type { AdoptedCandidate, CandidateVerification } from "./types";
import { adoptCandidate, replaceReviewedCandidate } from "./workflow";

const initialSimulation: SimulationRequest = {
  incident_material: "Air",
  exit_material: "Air",
  substrate_material: "Glass_Substrate",
  substrate_thickness_nm: 500000,
  substrate_coherent: false,
  layers: [
    { material: "SiO2", thickness_nm: 105, coherent: true },
    { material: "TiO2", thickness_nm: 70, coherent: true },
    { material: "SiO2", thickness_nm: 105, coherent: true },
  ],
  wavelength_start_nm: 400,
  wavelength_end_nm: 1100,
  wavelength_step_nm: 5,
  angle_deg: 0,
  polarization: "unpolarized",
  p_ratio: 0.5,
};

const draftKey = "optiforge-draft-v2";
const defaultLongStackOptions: LongStackOptions = {
  seed_source: 'current_stack', max_layers: 50, max_total_thickness_nm: 10000,
  max_evaluations: 6000, time_budget_s: 180, needle_materials: ['SiO2', 'TiO2'], gradual_evolution: true,
  checkpoint_multistart: false,
};

function restoreLongStackOptions(saved?: Partial<LongStackOptions> | null): LongStackOptions {
  const options = {...defaultLongStackOptions, ...saved, checkpoint_multistart: saved?.checkpoint_multistart === true};
  const materials = options.needle_materials;
  if (!['current_stack', 'optogpt'].includes(options.seed_source)
      || !Number.isInteger(options.max_layers) || options.max_layers < 2 || options.max_layers > 50
      || !Number.isFinite(options.max_total_thickness_nm) || options.max_total_thickness_nm <= 0 || options.max_total_thickness_nm > 1000000
      || !Number.isInteger(options.max_evaluations) || options.max_evaluations < 100 || options.max_evaluations > 12000
      || !Number.isFinite(options.time_budget_s) || options.time_budget_s < 1 || options.time_budget_s > 3600
      || !Array.isArray(materials) || materials.length < 1 || materials.length > 4
      || new Set(materials).size !== materials.length || materials.some(name=>typeof name !== 'string' || !name.trim())
      || typeof options.gradual_evolution !== 'boolean') return structuredClone(defaultLongStackOptions);
  return options;
}

export default function App() {
  const [restored, setRestored] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [candidateTarget, setCandidateTarget] = useState<TargetSpectrum | null>(null);
  const [requirements, setRequirements] = useState<DesignRequirements>(()=>structuredClone(defaultRequirements));
  const [constraints, setConstraints] = useState<ManufacturingConstraints>(()=>structuredClone(defaultConstraints));
  const [refinement, setRefinement] = useState<RefinementSettings>(()=>structuredClone(defaultRefinement));
  const [mode, setMode] = useState<'optogpt' | 'long_stack'>('optogpt');
  const [longOptions, setLongOptions] = useState<LongStackOptions>(() => structuredClone(defaultLongStackOptions));
  const [candidatesReady, setCandidatesReady] = useState(false);
  const [candidateRequirements, setCandidateRequirements] = useState<DesignRequirements | null>(null);
  const [candidateDesign, setCandidateDesign] = useState<CandidateDesignSnapshot | null>(null);
  const [adoption,setAdoption]=useState<AdoptedCandidate|null>(null);
  const [verification,setVerification]=useState<CandidateVerification|null>(null);
  const [history, setHistory] = useState<SimulationRequest[]>([]);
  const [notice, setNotice] = useState("");
  const [projectRevision, setProjectRevision] = useState(0);

  const [page, setPage] = useState<PageId>("forward");
  const [projectName, setProjectName] = useState("新建薄膜项目");
  const [simulation, setSimulation] = useState(initialSimulation);
  const [target, setTarget] = useState<TargetSpectrum>(createTarget("bandpass"));
  const [targetEditor, setTargetEditor] = useState<TargetEditorState>(() => editorFromSpectrum(createTarget("bandpass"), "带通模板"));
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [materials, setMaterials] = useState<Material[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [appError, setAppError] = useState<string | null>(null);
  const projectInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    Promise.all([api.health(), api.materials()])
      .then(([status, materialList]) => { setHealth(status); setMaterials(materialList); })
      .catch((error) => setAppError(error instanceof Error ? error.message : String(error)));
  }, []);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(draftKey);
      if (raw) {
        const saved = JSON.parse(raw);
        if (saved.simulation?.layers && saved.target?.wavelengths_nm) {
          const editor = saved.target_editor ?? editorFromSpectrum(saved.target);
          validateEditor(editor);
          const r = saved.design_requirements ?? structuredClone(defaultRequirements);
          const c = saved.manufacturing_constraints ?? structuredClone(defaultConstraints);
          validateSettings(r,c); setRequirements(r); setConstraints(c);
          const refinement = saved.refinement_settings ?? structuredClone(defaultRefinement);
          validateRefinement(refinement); setRefinement(refinement);
          setMode(saved.inverse_mode === 'long_stack' ? 'long_stack' : 'optogpt');
          setLongOptions(restoreLongStackOptions(saved.long_stack_options));
          setCandidateRequirements(saved.candidate_requirements ?? null); setCandidateDesign(saved.candidate_design_snapshot ?? null);
          setAdoption(saved.adopted_candidate ?? null); setVerification(saved.forward_verification ?? null);
          setTargetEditor(editor); setTarget(editorToSpectrum(editor));
          setSimulation(saved.simulation); setCandidates(saved.candidates ?? []);
          setCandidateTarget(saved.candidate_target ?? saved.target); setProjectName(saved.name ?? "恢复项目");
          setNotice("已恢复本机草稿"); setDirty(true);
        }
      }
    } catch { setNotice("草稿无法恢复，请打开已保存项目"); }
    setRestored(true);
  }, []);
  useEffect(() => {
    if (!restored) return;
    try { localStorage.setItem(draftKey, JSON.stringify(projectDocument())); }
    catch { setNotice("草稿存储空间不足，请手动保存项目"); }
  }, [restored, projectName, simulation, target, targetEditor, requirements, constraints, refinement, mode, longOptions, candidateRequirements, candidateDesign, candidates, candidateTarget, adoption, verification]);
  useEffect(() => { if (page === 'compare') setCandidatesReady(false); }, [page, candidatesReady]);
  const editTarget = (editor: TargetEditorState) => {
    setTargetEditor(editor); setTarget(editorToSpectrum(editor)); setDirty(true);
  };
  const editSimulation = (next: SimulationRequest) => {
    setHistory(previous => [...previous.slice(-49), simulation]); setSimulation(next); setDirty(true);
  };
  const useCandidate = (candidate: Candidate, variant:'initial'|'current'='current') => {
    const next=adoptCandidate(candidate,variant,candidateTarget??target,candidateRequirements??defaultRequirements);
    setAdoption(next);setVerification(null);
    editSimulation(next.conditions);
    setNotice(`已采用${variant==='initial'?'精修初值':'当前实际厚度'}：法向s偏振、500000 nm 非相干玻璃基底；可在正向页按原考核网格复核`);
    setPage("forward");
  };
  const projectDocument=()=>({schema_version:5,name:projectName,simulation,target,target_editor:targetEditor,
    design_requirements:requirements,manufacturing_constraints:constraints,refinement_settings:refinement,
    inverse_mode:mode,long_stack_options:longOptions,
    candidate_requirements:candidateRequirements,candidate_design_snapshot:candidateDesign,candidates,
    candidate_target:candidateTarget,adopted_candidate:adoption,forward_verification:verification});
  const saveProject = () => { downloadText("thin-film-project.json", JSON.stringify(projectDocument(), null, 2)); setDirty(false); };
  const loadProject = async (file: File) => {
    try {
      const input = JSON.parse(await file.text());
      const checked = await fetch("/api/projects/validate", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(input) });
      if (!checked.ok) throw new Error("项目格式或参数无效，未替换当前项目");
      const project = (await checked.json()).project;
      if (!project.simulation) throw new Error("项目文件缺少 simulation 字段");
      const editor = project.target_editor ?? editorFromSpectrum(project.target ?? createTarget("bandpass"));
      validateEditor(editor);
      validateSettings(project.design_requirements, project.manufacturing_constraints);
      validateRefinement(project.refinement_settings); setRefinement(project.refinement_settings);
      setMode(project.inverse_mode === 'long_stack' ? 'long_stack' : 'optogpt');
      setLongOptions(restoreLongStackOptions(project.long_stack_options));
      setCandidatesReady(false);
      sessionStorage.removeItem('optiforge-inverse');
      setProjectRevision(value => value + 1);
      setProjectName(project.name ?? "导入项目");
      setSimulation(project.simulation);
      setTargetEditor(editor); setTarget(editorToSpectrum(editor));
      setRequirements(project.design_requirements); setConstraints(project.manufacturing_constraints); setCandidateRequirements(project.candidate_requirements ?? null); setCandidateDesign(project.candidate_design_snapshot ?? null);
      setCandidates(project.candidates ?? []);
      setAdoption(project.adopted_candidate ?? null);setVerification(project.forward_verification ?? null);
      setCandidateTarget(project.candidate_target ?? project.target ?? null); setHistory([]); setDirty(false);
      setNotice(project.adopted_candidate?`已打开项目；恢复采用来源：${project.adopted_candidate.variant==='initial'?'精修初值':'当前候选'}`:'已打开项目');
      setAppError(null);
    } catch (error) {
      setAppError(error instanceof Error ? error.message : String(error));
    }
  };

  const nav = [
    { id: "forward" as const, icon: "⌁", label: "正向仿真", caption: "TMM" },
    { id: "inverse" as const, icon: "✦", label: "逆向设计", caption: "OptoGPT" },
    { id: "compare" as const, icon: "◫", label: "候选比较", caption: String(candidates.length) },
    { id: "materials" as const, icon: "◈", label: "材料库", caption: String(materials.length) },
  ];

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="brand" title={health?.project_root}><div className="brand-mark"><span /><span /><span /></div><div><strong>OptiForge · V4</strong><small>TMM + OptoGPT · {health?.version ?? "连接中"}</small></div></div>
        <nav aria-label="工作台页面">{nav.map((item) => {
          const highlight = item.id === 'compare' && candidatesReady && page !== 'compare';
          return <button key={item.id} className={page === item.id ? 'active' : highlight ? 'candidates-ready' : ''}
            aria-current={page === item.id ? 'page' : undefined} aria-label={highlight ? `候选比较，有 ${candidates.length} 组新候选` : undefined}
            onClick={() => setPage(item.id)}><span className="nav-icon">{item.icon}</span><span>{item.label}<small>{highlight ? `${item.caption} 新` : item.caption}</small></span></button>;
        })}</nav>
        <div className="sidebar-note"><span className={health ? "online-dot" : "offline-dot"} /><div><strong>{health ? "计算核心就绪" : "正在连接后端"}</strong><small>{health?.optogpt.model_present ? health.optogpt.device : health ? 'OptoGPT 模型未找到' : 'TMM'}</small></div></div>
      </aside>
      <div className="main-column">
        <header className="topbar"><div className="project-name"><span>项目</span><input value={projectName} onChange={(event) => { setProjectName(event.target.value); setDirty(true); }} /></div><div className="topbar-actions"><button onClick={() => projectInput.current?.click()}>打开</button><input ref={projectInput} hidden type="file" accept=".json,application/json" onChange={(event) => { const file = event.target.files?.[0]; if (file) void loadProject(file); event.target.value = ""; }} /><button onClick={saveProject}>{dirty ? "保存 · 有修改" : "保存"}</button><button disabled={!history.length} onClick={() => { setSimulation(history[history.length-1]); setHistory(history.slice(0,-1)); setDirty(true); }}>撤销</button><div className="divider" /><span className="engine-status"><i className={health ? "ready" : ""} />{health?.optogpt.cuda_available ? `CUDA ${health.optogpt.cuda_version}` : "CPU"}</span></div></header>
        {notice && <div className="notice-bar" role="status">{notice}<button onClick={() => setNotice("")}>×</button></div>}
        {appError && <div className="global-error" onClick={() => setAppError(null)}>{appError}<span>×</span></div>}
        <div hidden={page !== "forward"}><ForwardPage adoption={adoption} verification={verification} onVerification={value=>{setVerification(value);setDirty(true);}} onCompare={()=>setPage('compare')} request={simulation} materials={materials} onRequestChange={editSimulation} /></div>
        <div hidden={page !== "inverse"}><InversePage key={projectRevision} mode={mode} onModeChange={value=>{setMode(value);setDirty(true);}} longOptions={longOptions} onLongOptionsChange={value=>{setLongOptions(value);setDirty(true);}} onCandidatesReady={()=>setCandidatesReady(true)} refinement={refinement} onRefinementChange={value=>{setRefinement(value);setDirty(true);}} target={target} editor={targetEditor} onEditorChange={editTarget} requirements={requirements} onRequirementsChange={value=>{setRequirements(value);setDirty(true);}} constraints={constraints} onConstraintsChange={value=>{setConstraints(value);setDirty(true);}} referenceLayers={simulation.layers} materials={materials} onCandidatesChange={(values, snapshot, rules, design) => { setCandidates(values); setCandidateTarget(snapshot); setCandidateRequirements(rules ?? null); setCandidateDesign(design ?? null); setDirty(true); }} /></div>
        <div hidden={page !== "compare"}><ComparePage candidates={candidates} target={candidateTarget ?? target} requirements={candidateRequirements} onUseCandidate={useCandidate} onCandidateReviewed={(source,updated)=>{setCandidates(old=>replaceReviewedCandidate(old,source,updated));setDirty(true);}} onExportDesign={()=>downloadText('optogpt-design-package.json',JSON.stringify(projectDocument(),null,2))} /></div>
        {page === "materials" && <MaterialsPage materials={materials} />}
      </div>
    </div>
  );
}
