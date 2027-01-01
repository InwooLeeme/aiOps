export interface Evaluation {
  degraded: boolean;
  wape: number;
  threshold: number;
  cause: string | null;
  retraining: string | null;
  promoted: string | null;
}

export interface Day {
  date: string;
  actual?: number;
  predicted?: number;
  kind?: string;
  model?: string;
  issuedAt?: string;
  upload: string;
  badUploads?: number;
  restartSeconds?: number;
  evaluation?: Evaluation;
}

export interface Incident {
  name: string;
  start: string;
  end: string;
  description: string;
}

export interface Alert {
  date: string;
  time: string;
  message: string;
}

export interface Run {
  incidents: Incident[];
  summary: {
    issued: number;
    rmse: number;
    wape: number;
    scored: number;
    persistenceWape: number;
    alertDays: number;
  };
  days: Day[];
  alerts: Alert[];
}

export interface Weather {
  temperature: number;
  humidity: number;
  wind_speed: number;
  cloud_cover: number;
  radiation: number;
}

export interface ModelInput extends Weather {
  date: string;
  capacity: number;
  level: number;
}

export interface Model {
  center: number[];
  scale: number[];
  weights: number[];
  capacityFactor: number;
  inputs: ModelInput[];
}
