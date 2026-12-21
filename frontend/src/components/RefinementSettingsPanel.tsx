import type { Material, RefinementSettings } from '../types';
import { defaultRefinement } from '../refinement';
import { NumberField } from './NumberField';

export function RefinementSettingsPanel({value, onChange, materials}: {
  value:RefinementSettings; onChange:(value:RefinementSettings)=>void; materials:Material[];
}) {
  const patch = (change:Partial<RefinementSettings>) => onChange({...value,...change});
  const needles = value.needle_rounds ?? 0;
  const selected = value.needle_materials ?? defaultRefinement.needle_materials!;
  return <section className="search-options">
    <label className="search-check"><input type="checkbox" checked={value.enabled} onChange={e=>patch({enabled:e.target.checked})} />生成后精修</label>
    {value.enabled && <>
      <div className="form-grid two-columns">
        <label>不同材料序列候选数<NumberField value={value.candidate_count} onChange={candidate_count=>patch({candidate_count})} min={1} max={10} integer /></label>
        <label>每组起点数<NumberField value={value.starts} onChange={starts=>patch({starts})} min={1} max={8} integer /></label>
        <label>每组总TMM求值预算<NumberField value={value.max_evaluations} onChange={max_evaluations=>patch({max_evaluations})} min={20} max={2000} integer /></label>
        <label>全部候选优化时限 / 秒<NumberField value={value.time_budget_s} onChange={time_budget_s=>patch({time_budget_s})} min={1} max={3600} /></label>
      </div>
      <details><summary>精修数值设置</summary><div className="form-grid two-columns">
        <label>起点扰动 / 厚度范围<NumberField value={value.perturbation} onChange={perturbation=>patch({perturbation})} min={0} max={0.5} step={0.01} /></label>
        <label>损失函数<select value={value.loss} onChange={e=>patch({loss:e.target.value as RefinementSettings['loss']})}><option value="linear">普通平方损失</option><option value="huber">Huber（尺度0.02）</option></select></label>
        <label>优化网格<select value={value.optimization_step_nm} onChange={e=>patch({optimization_step_nm:Number(e.target.value) as 2|5})}><option value={5}>5 nm</option><option value={2}>2 nm</option></select></label>
        <label>最终复核网格<select value={value.verification_step_nm} onChange={e=>patch({verification_step_nm:Number(e.target.value) as 1|2})}><option value={2}>2 nm</option><option value={1}>1 nm</option></select></label>
      </div></details>
      <label className="search-check"><input type="checkbox" checked={needles > 0} onChange={e=>patch({needle_rounds:e.target.checked ? 2 : 0})} />厚度精修后尝试针式插层（实验）</label>
      {needles > 0 && <>
        <div className="form-grid two-columns">
          <label>每组插层轮数<NumberField value={needles} onChange={needle_rounds=>patch({needle_rounds})} min={1} max={5} integer /></label>
          <label>插层后总层数上限<NumberField value={value.needle_max_layers ?? 30} onChange={needle_max_layers=>patch({needle_max_layers})} min={2} max={30} integer /></label>
          <label>每组针式 TMM 求值预算<NumberField value={value.needle_max_evaluations ?? 320} onChange={needle_max_evaluations=>patch({needle_max_evaluations})} min={40} max={2000} integer /></label>
          <label>插层材料（选 1–4 种）
            <select multiple value={selected} onChange={e=>{
              const names = Array.from(e.currentTarget.selectedOptions, x=>x.value);
              if (names.length >= 1 && names.length <= 4) patch({needle_materials:names});
            }}>
              {materials.filter(m=>m.category==='dielectric' && m.wavelength_min_nm <= 400 && m.wavelength_max_nm >= 1100)
                .map(m=><option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </label>
        </div>
        <p className="search-help">先在半程时限内精修原结构，再用剩余时间搜索插层。针式预算包含探针、雅可比及复核；插层须位于最后一个逐层约束的膜层之后。</p>
      </>}
      <p className="search-help">固定拓扑精修的求值预算包含数值雅可比，跨起点均分。只采用同一加密网格上改善的结果。取消保留已验证候选。连续厚度尚未量化。</p>
    </>}
  </section>;
}
