import { useId, useState } from 'react';
import type { Material, RefinementSettings } from '../types';
import { defaultRefinement } from '../refinement';
import { NumberField } from './NumberField';

export function NeedleMaterialPicker({materials, selected, onChange}: {
  materials: Material[]; selected: string[]; onChange: (value: string[]) => void;
}) {
  const [warning, setWarning] = useState('');
  const warningId = useId();
  const available = materials.filter(m => m.category === 'dielectric' && m.wavelength_min_nm <= 400 && m.wavelength_max_nm >= 1100);
  const toggle = (id: string, checked: boolean) => {
    if (checked && selected.length >= 4) {
      setWarning('最多选择 4 种插层材料。请先取消一项。');
      return;
    }
    if (!checked && selected.length <= 1) {
      setWarning('请至少保留 1 种插层材料。');
      return;
    }
    setWarning('');
    onChange(checked ? [...selected, id] : selected.filter(name => name !== id));
  };
  return <fieldset className="needle-materials" aria-describedby={warningId}>
    <legend>插层材料（选 1–4 种）</legend>
    <p className="needle-material-count" aria-live="polite">已选 {selected.length} / 4</p>
    <div className="needle-material-grid">
      {available.map(material => <label key={material.id} className="needle-material-option">
        <input type="checkbox" checked={selected.includes(material.id)} onChange={event => toggle(material.id, event.target.checked)} />
        <span>{material.label}</span>
      </label>)}
    </div>
    {!available.length && <p className="search-help">材料列表尚未就绪。</p>}
    <div id={warningId} role="status" className="needle-material-warning">{warning}</div>
  </fieldset>;
}

export function RefinementSettingsPanel({value, onChange, materials}: {
  value:RefinementSettings; onChange:(value:RefinementSettings)=>void; materials:Material[];
}) {
  const patch = (change:Partial<RefinementSettings>) => onChange({...value,...change});
  const needles = value.needle_rounds ?? 0;
  const selected = value.needle_materials ?? defaultRefinement.needle_materials!;
  return <details className="refinement-menu">
    <summary><strong>生成后精修</strong><span>{value.enabled ? '已启用' : '已关闭'}</span></summary>
    <div className="refinement-menu-content">
    <label className="refinement-mode">精修方式<select value={value.enabled ? 'thickness' : 'off'} onChange={e=>patch({enabled:e.target.value === 'thickness'})}>
      <option value="off">关闭</option><option value="thickness">启用连续厚度精修</option>
    </select></label>
    {value.enabled && <>
      <div className="form-grid two-columns">
        <label>不同材料序列候选数<NumberField value={value.candidate_count} onChange={candidate_count=>patch({candidate_count})} min={1} max={10} integer /></label>
        <label>每组起点数<NumberField value={value.starts} onChange={starts=>patch({starts})} min={1} max={8} integer /></label>
        <label>每组总TMM求值预算<NumberField value={value.max_evaluations} onChange={max_evaluations=>patch({max_evaluations})} min={20} max={2000} integer /></label>
        <label>全部候选优化时限 / 秒<NumberField value={value.time_budget_s} onChange={time_budget_s=>patch({time_budget_s})} min={1} max={3600} /></label>
      </div>
      <details className="refinement-menu"><summary><strong>精修数值设置</strong></summary><div className="refinement-menu-content form-grid two-columns">
        <label>起点扰动 / 厚度范围<NumberField value={value.perturbation} onChange={perturbation=>patch({perturbation})} min={0} max={0.5} step={0.01} /></label>
        <label>损失函数<select value={value.loss} onChange={e=>patch({loss:e.target.value as RefinementSettings['loss']})}><option value="linear">普通平方损失</option><option value="huber">Huber（尺度0.02）</option></select></label>
        <label>优化网格<select value={value.optimization_step_nm} onChange={e=>patch({optimization_step_nm:Number(e.target.value) as 2|5})}><option value={5}>5 nm</option><option value={2}>2 nm</option></select></label>
        <label>最终复核网格<select value={value.verification_step_nm} onChange={e=>patch({verification_step_nm:Number(e.target.value) as 1|2})}><option value={2}>2 nm</option><option value={1}>1 nm</option></select></label>
      </div></details>
      <details className="refinement-menu"><summary><strong>针式插层（实验）</strong><span>{needles > 0 ? '已启用' : '已关闭'}</span></summary>
      <div className="refinement-menu-content">
      <label className="refinement-mode">插层方式<select value={needles > 0 ? 'needle' : 'off'} onChange={e=>patch({needle_rounds:e.target.value === 'needle' ? 2 : 0})}>
        <option value="off">关闭</option><option value="needle">厚度精修后尝试针式插层</option>
      </select></label>
      {needles > 0 && <>
        <div className="form-grid two-columns">
          <label>每组插层轮数<NumberField value={needles} onChange={needle_rounds=>patch({needle_rounds})} min={1} max={5} integer /></label>
          <label>插层后总层数上限<NumberField value={value.needle_max_layers ?? 30} onChange={needle_max_layers=>patch({needle_max_layers})} min={2} max={30} integer /></label>
          <label>每组针式 TMM 求值预算<NumberField value={value.needle_max_evaluations ?? 320} onChange={needle_max_evaluations=>patch({needle_max_evaluations})} min={40} max={2000} integer /></label>
        </div>
        <NeedleMaterialPicker materials={materials} selected={selected} onChange={needle_materials=>patch({needle_materials})} />
        <p className="search-help">先在半程时限内精修原结构，再用剩余时间搜索插层。针式预算包含探针、雅可比及复核。插层须位于最后一个逐层约束的膜层之后。</p>
      </>}
      </div></details>
      <p className="search-help">固定拓扑精修的求值预算包含数值雅可比，跨起点均分。只采用同一加密网格上改善的结果。取消保留已验证候选。连续厚度尚未量化。</p>
    </>}
    </div>
  </details>;
}
