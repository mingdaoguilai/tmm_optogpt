import { useEffect, useState } from 'react';
import Plot from 'react-plotly.js';
import { NumberField } from './NumberField';
import { downloadText } from '../utils';

type Detail = { id: string; source: string; wavelengths_nm: number[]; n: number[]; k: number[]; interpolation: string };
export function MaterialDetail({ material, close }: { material: string; close: () => void }) {
  const [data, setData] = useState<Detail | null>(null);
  const [error, setError] = useState('');
  const [wavelength, setWavelength] = useState(550);
  const [table, setTable] = useState(false);
  useEffect(() => { const controller = new AbortController(); setData(null); setError('');
    fetch(`/api/materials/${encodeURIComponent(material)}`, { signal: controller.signal }).then(async r => { if (!r.ok) throw Error('材料数据读取失败'); return r.json(); }).then(setData).catch(e => { if (e.name !== 'AbortError') setError(e.message); });
    return () => controller.abort();
  }, [material]);
  useEffect(() => { const escape = (e: KeyboardEvent) => { if (e.key === 'Escape') close(); }; window.addEventListener('keydown', escape); return () => window.removeEventListener('keydown', escape); }, [close]);
  const lookup = (values: number[]) => {
    if (!data) return '—'; const x = data.wavelengths_nm;
    if (wavelength < x[0] || wavelength > x[x.length - 1]) return '超出数据范围';
    const i = x.findIndex(v => v >= wavelength); if (!i || x[i] === wavelength) return values[i].toFixed(6);
    return (values[i-1] + (values[i]-values[i-1]) * (wavelength-x[i-1]) / (x[i]-x[i-1])).toFixed(6);
  };
  const axis = {gridcolor:'#263852', zerolinecolor:'#3b5272', linecolor:'#4c6385',
    tickfont:{color:'#dce9fa', size:13}, tickcolor:'#7890b3', ticks:'outside' as const, automargin:true};
  return <div className="modal-backdrop" onClick={close}><section className="material-detail panel" role="dialog" aria-modal="true" aria-label={`${material} 光学数据`} onClick={e => e.stopPropagation()}><div className="panel-heading"><h2>{material} · 光学常数</h2><button autoFocus className="small-button" onClick={close}>关闭 ×</button></div>
    {error && <p role="alert">{error}</p>}{!data && !error && <p>正在读取材料数据…</p>}
    {data && <div className="detail-body">
      <p>{data.source} · {data.wavelengths_nm.length} 点 · {data.interpolation}</p>
      <p>波长范围 {data.wavelengths_nm[0]}–{data.wavelengths_nm[data.wavelengths_nm.length-1]} nm</p>
      <div className="detail-toolbar">
        <label>查询波长<NumberField value={wavelength} onChange={setWavelength} unit="nm" min={0.001}/></label>
        <dl className="nk-readout" aria-live="polite">
          <div><dt className="nk-index">折射率 n</dt><dd>{lookup(data.n)}</dd></div>
          <div><dt className="nk-extinction">消光系数 k</dt><dd>{lookup(data.k)}</dd></div>
        </dl>
        <div className="detail-actions">
          <button className="secondary-button" onClick={() => setTable(!table)}>{table ? '查看曲线' : '原始数据表'}</button>
          <button className="secondary-button" onClick={() => downloadText(`${material}-nk.csv`, ['wavelength_nm,n,k', ...data.wavelengths_nm.map((x,i) => `${x},${data.n[i]},${data.k[i]}`)].join('\n'), 'text/csv')}>导出 CSV</button>
        </div>
      </div>
      {wavelength >= data.wavelengths_nm[0] && wavelength <= data.wavelengths_nm[data.wavelengths_nm.length - 1] &&
        <p className="nk-query-source">{data.wavelengths_nm.includes(wavelength) ? '原始采样点' : '插值查询'}</p>}
      {table ? <div className="data-table"><table><thead><tr><th>λ / nm</th><th>n</th><th>k</th></tr></thead><tbody>{data.wavelengths_nm.map((x,i) => <tr key={i}><td>{x}</td><td>{data.n[i]}</td><td>{data.k[i]}</td></tr>)}</tbody></table></div> :
        <div className="nk-plot-frame"><Plot data={[
          {x: data.wavelengths_nm, y: data.n, name: 'n', type: 'scatter', mode: 'lines', line: {color:'#94bfff', width:2.8}, xaxis:'x', yaxis:'y', hovertemplate:'%{x:.6~g} nm<br>n = %{y:.7g}<extra></extra>'},
          {x: data.wavelengths_nm, y: data.k, name: 'k', type: 'scatter', mode: 'lines', line: {color:'#78edca', width:2.8}, xaxis:'x2', yaxis:'y2', hovertemplate:'%{x:.6~g} nm<br>k = %{y:.7g}<extra></extra>'}
        ]} layout={{height:460, paper_bgcolor:'#101b2d', plot_bgcolor:'#0b1424', font:{family:'Inter, Segoe UI, sans-serif', color:'#edf5ff', size:13},
          margin:{l:63,r:24,t:38,b:52}, grid:{rows:2,columns:1,pattern:'independent',ygap:.18}, showlegend:false,
          xaxis:{...axis,matches:'x2',showticklabels:false}, xaxis2:{...axis,title:{text:'波长 / nm'}, separatethousands:true, tickformat:',~f'},
          yaxis:{...axis,title:{text:'折射率 n',font:{color:'#94bfff'}}},
          yaxis2:{...axis,title:{text:'消光系数 k',font:{color:'#78edca'}}, ...(data.k.every(value=>value === 0) ? {range:[-.004,.02],tickvals:[0]} : {})},
          hovermode:'closest', hoverlabel:{bgcolor:'#182a44',bordercolor:'#6d94c8',font:{color:'#ffffff',size:14},align:'left'},
        }} config={{responsive:true,displaylogo:false,modeBarButtonsToRemove:['lasso2d','select2d']}} useResizeHandler style={{width:'100%'}} /></div>}
    </div>}
  </section></div>;
}
