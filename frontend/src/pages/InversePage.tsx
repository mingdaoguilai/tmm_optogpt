import { NumberField } from "../components/NumberField";
import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { TargetEditor } from "../components/TargetEditor";
import { DesignSettings } from "../components/DesignSettings";
import type { Candidate, CandidateDesignSnapshot, DesignPreview, DesignRequirements, InverseJob, Layer, LongStackOptions, ManufacturingConstraints, Material, TargetEditorState, TargetSpectrum } from "../types";
import { downloadText } from "../utils";
import { validateSettings } from "../designRequirements";
import { validateSpectrum } from "../targetEditor";
import type { RefinementSettings } from "../types";
import { NeedleMaterialPicker, RefinementSettingsPanel } from "../components/RefinementSettingsPanel";
import { designSnapshot } from "../workflow";

interface InversePageProps {
  mode: 'optogpt' | 'long_stack';
  onModeChange: (mode: 'optogpt' | 'long_stack') => void;
  longOptions: LongStackOptions;
  onLongOptionsChange: (options: LongStackOptions) => void;
  onCandidatesReady: () => void;
  refinement: RefinementSettings;
  onRefinementChange: (value: RefinementSettings) => void;
  target: TargetSpectrum;
  editor: TargetEditorState;
  onEditorChange: (editor: TargetEditorState) => void;
  requirements: DesignRequirements;
  onRequirementsChange: (r: DesignRequirements) => void;
  constraints: ManufacturingConstraints;
  onConstraintsChange: (c: ManufacturingConstraints) => void;
  referenceLayers: Layer[];
  materials: Material[];
  onCandidatesChange: (candidates: Candidate[], snapshot: TargetSpectrum, requirements?: DesignRequirements, design?: CandidateDesignSnapshot) => void;
}

export function InversePage({ mode, onModeChange, longOptions, onLongOptionsChange, onCandidatesReady, refinement, onRefinementChange, target, editor, onEditorChange, requirements, onRequirementsChange, constraints, onConstraintsChange, referenceLayers, materials, onCandidatesChange }: InversePageProps) {
  const [candidateCount, setCandidateCount] = useState(20);
  const [maxLayers, setMaxLayers] = useState(20);
  const [temperatures, setTemperatures] = useState([0.7, 0.85, 1.0]);
  const [sampleCount, setSampleCount] = useState(300);
  const [seedCount, setSeedCount] = useState(4);
  const [topK, setTopK] = useState(10);
  const [topP, setTopP] = useState(0.85);
  const [includeGreedy, setIncludeGreedy] = useState(true);
  const [beamWidth, setBeamWidth] = useState(5);
  const [lengthPenalty, setLengthPenalty] = useState(0.6);
  const [settingsRestored, setSettingsRestored] = useState(false);
  const [seed, setSeed] = useState(42);
  const [job, setJob] = useState<InverseJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const submittedTarget = useRef<TargetSpectrum>(target);
  const notifiedJob = useRef<string | null>(null);
  const requestVersion = useRef(0);
  const [submitting, setSubmitting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const longMode = mode === 'long_stack';
  const useModel = !longMode || longOptions.seed_source === 'optogpt';
  const searchSummary = job?.result?.search_summary;
  const narrowPeak = searchSummary?.narrow_peak;
  const narrowPeakMessage = narrowPeak?.status === 'peak_unmet' ? '初值筛选未找到可用窄带峰' :
    narrowPeak?.selected_source === 'physical_cavity' ? '已切换至物理腔初值' :
    narrowPeak?.status === 'peak_ready' ? '已选用通过峰形筛选的模型初值' : '';
  const patchLong = (change: Partial<LongStackOptions>) => onLongOptionsChange({...longOptions, ...change});
  const previewPayload = {target, requirements, constraints,
    reference_layers:requirements.completion === 'reference' && referenceLayers.length <= 20 ? referenceLayers : [],
    max_layers:maxLayers};
  const previewKey = JSON.stringify(previewPayload);
  const [preview, setPreview] = useState<{key:string; data?:DesignPreview; error?:string} | null>(null);
  const previewReady = preview?.key === previewKey && !!preview.data;
  const needleLimitError = !longMode && refinement.enabled && (refinement.needle_rounds ?? 0) > 0
    && (refinement.needle_max_layers ?? 30) < maxLayers
    ? '插层后总层数上限须大于或等于模型生成层数上限' : '';
  useEffect(() => () => { requestVersion.current += 1; }, []);
  let settingsError = '';
  try {
    validateSettings(requirements, constraints);
    validateSpectrum(target, false);
    if (useModel && requirements.completion === 'reference' && referenceLayers.length > 20) {
      throw new Error('模型补全可使用最多 20 层的参考膜系。可切换到无吸收互补或改用正向膜系作为种子。');
    }
    if (longMode && useModel && maxLayers > longOptions.max_layers) throw new Error('模型生成层数上限须小于或等于长膜系层数上限');
    if (!useModel) {
      if (!referenceLayers.length || referenceLayers.length > longOptions.max_layers) throw new Error('请在正向页设置至少 1 层膜，且层数不超过长膜系上限');
      if (referenceLayers.some(layer => !layer.coherent)) throw new Error('正向初值的全部膜层须设为相干');
      if (referenceLayers.some(layer => layer.thickness_nm < constraints.min_thickness_nm || layer.thickness_nm > constraints.max_thickness_nm)) {
        throw new Error('正向初值的单层厚度须在工艺范围内');
      }
      if (referenceLayers.reduce((total, layer) => total + layer.thickness_nm, 0) > longOptions.max_total_thickness_nm) {
        throw new Error('正向初值已超过总厚度上限');
      }
    }
  } catch (caught) { settingsError = caught instanceof Error ? caught.message : String(caught); }
  useEffect(() => {
    if (!useModel || settingsError) return;
    let disposed = false;
    const timer = window.setTimeout(async () => {
      try {
        const data = await api.designPreview(previewPayload);
        if (!disposed) setPreview({key:previewKey,data});
      } catch (caught) { if (!disposed) setPreview({key:previewKey,error:caught instanceof Error?caught.message:String(caught)}); }
    }, 450);
    return () => { disposed=true; window.clearTimeout(timer); };
  }, [previewKey, useModel, settingsError]);
  useEffect(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem('optiforge-inverse') || 'null');
      if (saved) {
        setCandidateCount(saved.candidateCount); setMaxLayers(saved.maxLayers);
        setSeed(saved.seed);
        if (saved.version === 3) {
          setTemperatures(saved.temperatures); setSampleCount(saved.sampleCount);
          setSeedCount(saved.seedCount); setTopK(saved.topK); setTopP(saved.topP);
          setIncludeGreedy(saved.includeGreedy); setBeamWidth(saved.beamWidth);
          setLengthPenalty(saved.lengthPenalty);
        }
        if (saved.job) { submittedTarget.current = saved.target; setJob(saved.job); }
      }
    } catch { /* Missing or obsolete session data can be ignored. */ }
    setSettingsRestored(true);
  }, []);
  useEffect(() => {
    if (!settingsRestored) return;
    try { sessionStorage.setItem('optiforge-inverse', JSON.stringify({version:3, job, target:submittedTarget.current, candidateCount,maxLayers,temperatures,seed,sampleCount,seedCount,topK,topP,includeGreedy,beamWidth,lengthPenalty})); }
    catch { /* Project export remains available if session storage is full. */ }
  }, [settingsRestored, job, candidateCount, maxLayers, temperatures, seed, sampleCount, seedCount, topK, topP, includeGreedy, beamWidth, lengthPenalty]);

  const acceptJob = (next: InverseJob) => {
    setJob(next);
    const values = next.result?.candidates;
    if (values?.length) {
      onCandidatesChange(values, next.result?.target ?? submittedTarget.current, next.result?.requirements, designSnapshot(next));
      if (!['queued', 'running'].includes(next.status) && notifiedJob.current !== next.id) {
        notifiedJob.current = next.id;
        onCandidatesReady();
      }
    }
    if (next.status === 'failed') setError(next.error?.message ?? next.message);
  };
  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.status)) return;
    let cancelled = false;
    let timer: number;
    const poll = async () => {
      const version = requestVersion.current;
      try {
        const next = job.mode === 'long_stack' ? await api.longStackJob(job.id) : await api.inverseJob(job.id);
        if (cancelled || version !== requestVersion.current) return;
        acceptJob(next);
        if (['queued', 'running'].includes(next.status)) timer = window.setTimeout(poll, 900);
      } catch (caught) {
        if (cancelled || version !== requestVersion.current) return;
        setError(caught instanceof Error ? caught.message : String(caught));
        setJob(current => current ? {...current, status:'failed', message:'任务连接已中断；请确认服务是否重启'} : null);
      }
    };
    timer = window.setTimeout(poll, 900);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [job?.id, job?.status, job?.mode]);

  const start = async () => {
    if (settingsError || (useModel && !previewReady) || needleLimitError) return;
    const version = ++requestVersion.current;
    setSubmitting(true);
    submittedTarget.current = structuredClone(target);
    setError(null);
    try {
      const design = {
        target: submittedTarget.current,
        refinement: structuredClone(longMode ? {...refinement, enabled: false, needle_rounds: 0} : refinement),
        requirements: structuredClone(requirements),
        constraints: structuredClone(constraints),
        reference_layers: useModel ? structuredClone(previewPayload.reference_layers) : [],
        candidate_count: candidateCount,
        max_layers: useModel ? maxLayers : 20,
        top_k: topK,
        top_p: topP,
        temperatures,
        sample_count: sampleCount,
        seed_count: seedCount,
        include_greedy: includeGreedy,
        beam_width: beamWidth,
        length_penalty: lengthPenalty,
        seed,
        reflectance_weight: 1,
        transmittance_weight: 1,
      };
      const next = longMode ? await api.createLongStackJob({design, options: structuredClone(longOptions),
        initial_layers: useModel ? [] : structuredClone(referenceLayers)}) : await api.createInverseJob(design);
      if (version === requestVersion.current) acceptJob(next);
    } catch (caught) {
      if (version === requestVersion.current) setError(caught instanceof Error ? caught.message : String(caught));
    } finally { if (version === requestVersion.current) setSubmitting(false); }
  };

  const stop = async () => {
    if (!job) return;
    const version = requestVersion.current;
    setStopping(true);
    try {
      const next = job.mode === 'long_stack' ? await api.cancelLongStackJob(job.id) : await api.cancelInverseJob(job.id);
      if (version !== requestVersion.current) return;
      if (!['queued', 'running'].includes(next.status)) requestVersion.current += 1;
      acceptJob(next);
    } catch (caught) { setError(caught instanceof Error ? caught.message : String(caught)); }
    finally { setStopping(false); }
  };
  const targetError = settingsError || (useModel ? (preview?.key === previewKey ? preview.error ?? '' : '正在检查设计要求') : '');
  const active = job && ["queued", "running"].includes(job.status);
  return (
    <main className="page-shell">
      <div className="page-title">
        <div><span className="eyebrow">INVERSE DESIGN · V4</span><h1>逆向设计</h1></div>
        <div className="title-actions">
          {active ? <button className="danger-button" disabled={stopping} onClick={stop}>{stopping ? '正在停止…' : '停止'}</button> : <button className="primary-button" disabled={submitting || !!settingsError || (useModel && !previewReady) || !!needleLimitError} title={needleLimitError || targetError} onClick={start}>{submitting ? "提交中…" : longMode ? '运行长膜系搜索' : "生成候选"}</button>}
        </div>
      </div>

      {error && <div className="alert error-alert">{error}</div>}
      <section className="panel inverse-mode-panel">
        <label>搜索模式<select value={mode} disabled={!!active || submitting} onChange={event => onModeChange(event.target.value as InversePageProps['mode'])}>
          <option value="optogpt">OptoGPT 常规生成</option><option value="long_stack">长膜系实验</option>
        </select></label>
        {longMode && <label>初始结构<select value={longOptions.seed_source} disabled={!!active || submitting} onChange={event => patchLong({seed_source: event.target.value as LongStackOptions['seed_source']})}>
          <option value="current_stack">正向页当前膜系（{referenceLayers.length} 层）</option><option value="optogpt">OptoGPT 生成种子</option>
        </select></label>}
      </section>
      <div className="constraint-banner"><strong>{longMode ? '长膜系边界' : '当前模型边界'}</strong><span>{longMode ? '400–1100 nm · 最多 50 层 · 法向 s 偏振 · 500 μm 非相干玻璃基底' : '400–1100 nm · 10 nm 采样 · 最多 20 层 · 模型材料词表 · 法向入射验证'}</span></div>
      <DesignSettings requirements={requirements} onRequirementsChange={onRequirementsChange} constraints={constraints} onConstraintsChange={onConstraintsChange} referenceLayers={referenceLayers} materials={materials} preview={useModel && previewReady ? preview?.data : undefined} pending={useModel && !settingsError && preview?.key!==previewKey} error={targetError} modelInputEnabled={useModel} />
      <TargetEditor value={editor} onChange={onEditorChange} passiveValidation={false} modelInput={useModel && previewReady ? preview?.data?.model_target : undefined} />
      <div className="inverse-workflow">
        <section className="panel inverse-controls">
          <div className="panel-heading"><h2>{longMode ? '长膜系搜索设置' : '生成设置'}</h2></div>
          {longMode && <>
            <div className="form-grid two-columns">
              <label>总层数上限<NumberField value={longOptions.max_layers} min={2} max={50} integer onChange={max_layers=>patchLong({max_layers})} /></label>
              <label>总厚度上限<NumberField value={longOptions.max_total_thickness_nm} min={0.001} max={1000000} unit="nm" onChange={max_total_thickness_nm=>patchLong({max_total_thickness_nm})} /></label>
              <label>TMM 求值预算<NumberField value={longOptions.max_evaluations} min={100} max={12000} integer onChange={max_evaluations=>patchLong({max_evaluations})} /></label>
              <label>优化时限<NumberField value={longOptions.time_budget_s} min={1} max={3600} unit="秒" onChange={time_budget_s=>patchLong({time_budget_s})} /></label>
              <label>停滞后的渐进演化<select value={longOptions.gradual_evolution ? 'evolution' : 'off'} onChange={e=>patchLong({gradual_evolution:e.target.value==='evolution'})}>
                <option value="evolution">尝试渐进演化</option><option value="off">关闭渐进演化</option>
              </select></label>
            </div>
            <div className="inverse-section">
              <label className="search-check">
                <input type="checkbox" checked={longOptions.checkpoint_multistart} aria-describedby="checkpoint-multistart-help"
                  onChange={event => patchLong({checkpoint_multistart: event.target.checked})} />
                检查点多起点（实验）
              </label>
              <p className="search-help" id="checkpoint-multistart-help">仅在针式插层停滞后，从已复核检查点尝试不同膜层结构，并逐个独立复核。</p>
            </div>
            <div className="inverse-section"><NeedleMaterialPicker materials={materials} selected={longOptions.needle_materials} onChange={needle_materials=>patchLong({needle_materials})} /></div>
          </>}
          {needleLimitError && <p className="alert error-alert">{needleLimitError}</p>}
          {useModel && <>
          <div className="form-grid two-columns">
            <label>最终保留数量<NumberField value={candidateCount} onChange={(value) => setCandidateCount(value)} min={1} max={100} integer /></label>
            <label>模型生成层数上限<NumberField value={maxLayers} onChange={(value) => setMaxLayers(value)} min={1} max={20} integer /></label>
            <label>随机抽样次数<NumberField value={sampleCount} onChange={setSampleCount} min={200} max={500} integer /></label>
            <label>种子数量<NumberField value={seedCount} onChange={setSeedCount} min={4} max={8} integer /></label>
            <label>Top-k<NumberField value={topK} onChange={setTopK} min={1} max={1000} integer /></label>
            <label>Top-p<NumberField value={topP} onChange={setTopP} min={0.01} max={1} step={0.05} /></label>
            <label>起始种子<NumberField value={seed} onChange={setSeed} min={0} max={4294967295} integer /></label>
          </div>
          <p className="search-help inverse-section">抽样预算在种子 × 温度组合间均分，重复结果也计入预算。</p>
          <div className="form-grid three-columns">{temperatures.map((value, index) => <label key={index}>温度 {index + 1}<NumberField value={value} min={0.1} max={5} step={0.05} onChange={next => setTemperatures(current => current.map((t, i) => i === index ? next : t))} /></label>)}</div>
          <details className="search-options inverse-section"><summary>辅助搜索与参数说明</summary>
            <label className="search-check"><input type="checkbox" checked={includeGreedy} onChange={e => setIncludeGreedy(e.target.checked)} />加入 greedy 候选</label>
            <div className="form-grid two-columns">
              <label>Beam 宽度（0 关闭）<NumberField value={beamWidth} onChange={setBeamWidth} min={0} max={20} integer /></label>
              <label>长度归一化 α<NumberField value={lengthPenalty} onChange={setLengthPenalty} min={0} max={2} step={0.1} /></label>
            </div>
            <p className="search-help">Top-k 限制每步候选 token 数，Top-p 截取累计概率。Greedy 每步取最大概率，beam 同时保留多条序列。</p>
          </details>
          </>}
          {!longMode && <div className="inverse-section"><RefinementSettingsPanel value={refinement} onChange={onRefinementChange} materials={materials} /></div>}
          {job && <div className="job-card" aria-live="polite">
            <div className="job-title"><span>{job.message}</span><strong>{Math.round(job.progress * 100)}%</strong></div>
            <div className="progress-track" role="progressbar" aria-label="搜索进度" aria-valuenow={Math.round(job.progress * 100)}><span style={{ width: `${job.progress * 100}%` }} /></div>
            {job.budget && <p>TMM 求值 {job.budget.used} / {job.budget.limit} · 独立复核 {job.budget.audits} 次</p>}
            {narrowPeakMessage && <p>{narrowPeakMessage}</p>}
            {!!job.result?.candidates.length && <p>已验证 {job.result.candidates.length} 组 · 在侧栏「候选比较」查看</p>}
            {searchSummary?.sampled_count != null && <details><summary>搜索统计</summary><p>随机抽样 {searchSummary.sampled_count} 次 · 总输出 {searchSummary.raw_count} 组 · 重复 {searchSummary.duplicate_count} 组</p></details>}
            {job.result && (!!job.result.candidates.length || narrowPeak) && <button className="small-button" onClick={() => downloadText('optiforge-search.json', JSON.stringify(job.result, null, 2))}>导出本次搜索</button>}
          </div>}
        </section>
      </div>
    </main>
  );
}
