export type Polarization = "s" | "p" | "unpolarized";

export interface Layer {
  material: string;
  thickness_nm: number;
  coherent: boolean;
}

export interface SimulationRequest {
  incident_material: string;
  exit_material: string;
  substrate_material: string;
  substrate_thickness_nm: number;
  substrate_coherent: boolean;
  layers: Layer[];
  wavelength_start_nm: number;
  wavelength_end_nm: number;
  wavelength_step_nm: number;
  angle_deg: number;
  polarization: Polarization;
  p_ratio: number;
}

export interface SimulationResult {
  wavelengths_nm: number[];
  reflectance: number[];
  transmittance: number[];
  absorptance: number[];
  max_energy_error: number;
}

export interface TargetSpectrum {
  wavelengths_nm: number[];
  reflectance: number[];
  transmittance: number[];
}

export interface ControlPoint { wavelength_nm: number; value: number }
export interface SpectrumGenerator {
  shape: "gaussian" | "notch" | "bandpass" | "edge";
  center_nm: number;
  width_nm: number;
  transition_nm: number;
  low: number;
  high: number;
  operation: "replace" | "overlay";
}
export interface TargetEditorState {
  schema_version: 1;
  channel: "R" | "T";
  interpolation: "linear" | "pchip";
  linked: boolean;
  points: { R: ControlPoint[]; T: ControlPoint[] };
  generator: SpectrumGenerator;
  source_label?: string;
  source_spectrum?: TargetSpectrum;
}

export interface Material {
  id: string;
  label: string;
  category: string;
  wavelength_min_nm: number;
  wavelength_max_nm: number;
}

export interface SpectralBand {
  channel: "R" | "T";
  start_nm: number; end_nm: number;
  kind: "match" | "minimum" | "maximum" | "ignore";
  value: number; weight: number; tolerance: number;
}
export interface DesignRequirements {
  schema_version: 1;
  enabled_r: boolean; enabled_t: boolean;
  weight_r: number; weight_t: number; tolerance: number;
  scope: "full" | "bands";
  completion: "no_absorption" | "reference";
  bands: SpectralBand[];
}
export interface LayerConstraint {
  index: number; material?: string | null; thickness_nm?: number | null;
  min_nm?: number | null; max_nm?: number | null;
}
export interface ManufacturingConstraints {
  min_thickness_nm: number; max_thickness_nm: number; layers: LayerConstraint[];
}
export interface DesignPreview {
  model_target: TargetSpectrum; evaluation_wavelengths_nm: number[];
  active_r_points: number; active_t_points: number; completion: string;
  warnings?: string[];
  constraints_checked?: boolean;
}
export interface CandidateDesignSnapshot {
  search_settings?: Record<string, unknown> | null;
  search_summary?: NonNullable<InverseJob['result']>['search_summary'] | null;
  job_id?: string | null; job_status?: string | null;
  refinement?: RefinementSettings;
  model_target: TargetSpectrum; requirements: DesignRequirements; constraints: ManufacturingConstraints; reference_layers: Layer[];
}

export interface LongStackOptions {
  seed_source: 'current_stack' | 'optogpt';
  max_layers: number; max_total_thickness_nm: number; max_evaluations: number; time_budget_s: number;
  needle_materials: string[]; gradual_evolution: boolean; checkpoint_multistart: boolean;
}

export interface LongStackVersion {
  candidate_id: string; seed_id: string; parent_id: string | null;
  origin: 'seed' | 'fixed' | 'best'; source: LongStackOptions['seed_source'] | 'physical_cavity';
  status?: string | null; needle_status?: string | null; evolution_status?: string | null;
  evaluations?: number; evaluation_limit?: number; audits?: number;
}

export interface Candidate {
  long_stack?: LongStackVersion | null;
  refinement?: {
    accepted: boolean; status: string; message: string;
    evaluations: number; starts_completed: number; elapsed_s: number;
    optimization_step_nm: number; verification_step_nm: number;
    initial_layers: Layer[]; initial_simulation: SimulationResult;
    initial_metrics: { requirement_score: number; weighted_mae: number; pass_rate: number; max_deviation?: number; max_violation?: number; mae_r?: number; mae_t?: number; max_error?: number; score?: number };
    initial_band_metrics?: BandMetric[];
    solver_messages: string[];
    needle?: {
      accepted: boolean; status: string; message: string; evaluations: number; elapsed_s: number;
      baseline_layers: number; baseline_requirement_score: number; baseline_weighted_mae: number;
      baseline_structure?: Layer[];
      baseline_max_violation: number; error?: string;
      rounds: { material:string; index:number; split_nm:number|null; probe_slope:number;
        trial_thickness_nm:number; before_layers:number; after_layers:number; requirement_score:number }[];
    };
  } | null;
  requirement_score?: number | null;
  weighted_mae?: number | null;
  max_violation?: number | null;
  max_deviation?: number | null;
  pass_rate?: number | null;
  band_metrics?: BandMetric[];
  sources?: string[];
  rank: number;
  tokens: string[];
  layers: Layer[];
  mae_r: number;
  mae_t: number;
  max_error: number;
  score: number;
  layer_count: number;
  total_thickness_nm: number;
  simulation: SimulationResult;
}

export interface OptoGPTStatus {
  model_present: boolean;
  loaded: boolean;
  device: string;
  cuda_available: boolean;
  cuda_version: string | null;
  model_path: string;
}

export interface HealthResponse {
  version?: string;
  project_root?: string;
  status: string;
  application: string;
  optogpt: OptoGPTStatus;
}

export interface InverseJob {
  id: string;
  mode?: 'long_stack';
  budget?: { used: number; limit: number; audits: number };
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  message: string;
  progress: number;
  error?: { message: string } | null;
  result?: {
    refinement?: RefinementSettings;
    model_target?: TargetSpectrum;
    requirements?: DesignRequirements;
    constraints?: ManufacturingConstraints;
    reference_layers?: Layer[];
    candidates: Candidate[];
    target?: TargetSpectrum;
    search_settings?: Record<string, unknown>;
    search_summary?: {
      sampled_count: number; raw_count: number; unique_count: number;
      duplicate_count: number; verified_count: number; retained_count: number;
      seeds: number[]; temperatures: number[];
      narrow_peak?: {selected_source: 'optogpt' | 'physical_cavity' | null;
        status: 'selecting' | 'peak_ready' | 'peak_unmet' | 'cancelled' | 'time_limit'};
    };
  } | null;
}

export type PageId = "forward" | "inverse" | "compare" | "materials";

export interface RefinementSettings {
  enabled: boolean; candidate_count: number; starts: number; max_evaluations: number;
  time_budget_s: number; perturbation: number; optimization_step_nm: 2 | 5;
  verification_step_nm: 1 | 2; loss: "linear" | "huber";
  needle_rounds?: number;
  needle_max_layers?: number;
  needle_max_evaluations?: number;
  needle_materials?: string[];
}

export interface BandMetric {
  channel: "R" | "T"; start_nm: number; end_nm: number; kind: string;
  mae: number; max_deviation?: number; max_violation: number; pass_rate: number;
}
export interface CandidateReview {
  current: Candidate; initial: Candidate | null; conditions: SimulationRequest;
  target: TargetSpectrum; requirements: DesignRequirements;
}
export interface AdoptedCandidate {
  variant: "initial" | "current"; candidate: Candidate; target: TargetSpectrum;
  requirements: DesignRequirements; conditions: SimulationRequest;
}
export interface CandidateVerificationRequest {
  simulation: SimulationRequest; target: TargetSpectrum; requirements: DesignRequirements;
  evaluation_wavelengths_nm: number[];
}
export interface CandidateVerification extends CandidateVerificationRequest {
  result: SimulationResult;
  metrics: {requirement_score:number; weighted_mae:number; max_deviation:number; max_violation:number; pass_rate:number; band_metrics:BandMetric[]};
}
