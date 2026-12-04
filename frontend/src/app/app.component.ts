import { CommonModule } from '@angular/common';
import { HttpClient } from '@angular/common/http';
import { Component, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { environment } from '../environments/environment';

export interface SchemaOption {
  value: number;
  label: string;
}

export interface SchemaField {
  name: string;
  label: string;
  section: string;
  type: 'number' | 'categorical' | 'boolean';
  default: number;
  min?: number;
  max?: number;
  options?: SchemaOption[];
}

export interface SchemaResponse {
  target: string;
  currency: string;
  reference_year?: number;
  sections: string[];
  fields: SchemaField[];
}

export interface PredictionResponse {
  estimated_cost: number;
  currency: string;
  provided_count: number;
  defaulted_count: number;
  provided_fields: Record<string, number>;
}

interface SummaryItem {
  name: string;
  label: string;
  displayValue: string;
}

interface TripPreset {
  id: string;
  label: string;
  summary: string;
  values: Record<string, number>;
}

const DEFAULT_OPEN_SECTIONS = new Set([
  'Destination & Dates',
  'Trip Details & Logistics',
]);

@Component({
  selector: 'app-root',
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  private readonly http = inject(HttpClient);
  private readonly apiBase = environment.apiBase.replace(/\/+$/, '');

  readonly presets: TripPreset[] = [
    {
      id: 'weekend',
      label: 'Weekend Getaway',
      summary: '2 nights · Madrid · Hotel · Train',
      values: {
        MES: 11,
        DESTESP: 1,
        PAISDEST: 108,
        CCAADEST: 13,
        MOTIV: 1,
        TIPOVIAJ: 2,
        NPERNOC_CORR: 2,
        ALOJAPRIN: 1,
        TRANSPRIN: 10,
        PAQUETE: 6,
        BLOQUE_ETAPAS: 6,
        VIAJA_PAREJA: 1,
        MIEMV: 2,
        MIEMV_15MAS: 2,
        MIEMV_15MENOS: 0,
      },
    },
    {
      id: 'beach-family',
      label: 'Summer Beach Family',
      summary: '7 nights · Valencia · Rental · Car · 4 travelers',
      values: {
        MES: 8,
        DESTESP: 1,
        PAISDEST: 108,
        CCAADEST: 10,
        MOTIV: 2,
        TIPOVIAJ: 7,
        NPERNOC_CORR: 7,
        ALOJAPRIN: 3,
        TRANSPRIN: 5,
        PAQUETE: 6,
        BLOQUE_ETAPAS: 6,
        VIAJA_PAREJA: 1,
        VIAJA_HIJOS: 1,
        MIEMV: 4,
        MIEMV_15MAS: 2,
        MIEMV_15MENOS: 2,
      },
    },
    {
      id: 'europe-flight',
      label: 'European Flight Trip',
      summary: '5 nights · Abroad · Hotel · Flight · Package',
      values: {
        MES: 12,
        DESTESP: 6,
        PAISDEST: 1,
        CCAADEST: 0,
        MOTIV: 1,
        TIPOVIAJ: 8,
        NPERNOC_CORR: 5,
        ALOJAPRIN: 1,
        TRANSPRIN: 1,
        PAQUETE: 1,
        BLOQUE_ETAPAS: 6,
        VIAJA_PAREJA: 1,
        MIEMV: 2,
        MIEMV_15MAS: 2,
        MIEMV_15MENOS: 0,
      },
    },
  ];

  schema: SchemaResponse | null = null;
  sectionGroups: { section: string; fields: SchemaField[] }[] = [];
  expandedSections: Record<string, boolean> = {};
  formValues: Record<string, number | null> = {};
  activePreset: string | null = null;

  loadingSchema = true;
  schemaError: string | null = null;

  submitting = false;
  predictError: string | null = null;
  prediction: PredictionResponse | null = null;
  inputSummary: SummaryItem[] = [];

  get filledCount(): number {
    return Object.values(this.formValues).filter((v) => v !== null && v !== undefined).length;
  }

  get allExpanded(): boolean {
    return this.sectionGroups.every((g) => this.expandedSections[g.section]);
  }

  get effectiveNights(): { value: number; isDefault: boolean } {
    const raw = this.formValues['NPERNOC_CORR'];
    if (raw !== null && raw !== undefined && raw >= 1) {
      return { value: raw, isDefault: false };
    }
    const def = this.getFieldDefault('NPERNOC_CORR', 3);
    return { value: Math.max(1, def), isDefault: true };
  }

  get effectiveTravelers(): { value: number; isDefault: boolean } {
    const raw = this.formValues['MIEMV'];
    if (raw !== null && raw !== undefined && raw >= 1) {
      return { value: raw, isDefault: false };
    }
    const def = this.getFieldDefault('MIEMV', 2);
    return { value: Math.max(1, def), isDefault: true };
  }

  get costPerNight(): number | null {
    if (!this.prediction) {
      return null;
    }
    return this.prediction.estimated_cost / this.effectiveNights.value;
  }

  get costPerTraveler(): number | null {
    if (!this.prediction) {
      return null;
    }
    return this.prediction.estimated_cost / this.effectiveTravelers.value;
  }

  get providedPercent(): number {
    if (!this.prediction) {
      return 0;
    }
    const total = this.prediction.provided_count + this.prediction.defaulted_count;
    return total > 0 ? Math.round((this.prediction.provided_count / total) * 100) : 0;
  }

  ngOnInit(): void {
    this.loadSchema();
  }

  loadSchema(): void {
    this.loadingSchema = true;
    this.schemaError = null;
    this.http.get<SchemaResponse>(`${this.apiBase}/schema`).subscribe({
      next: (data) => {
        this.schema = data;
        this.sectionGroups = data.sections.map((section) => ({
          section,
          fields: data.fields.filter((f) => f.section === section),
        }));
        const openState: Record<string, boolean> = {};
        for (const section of data.sections) {
          openState[section] = DEFAULT_OPEN_SECTIONS.has(section);
        }
        this.expandedSections = openState;
        this.resetForm();
        this.loadingSchema = false;
      },
      error: () => {
        this.schemaError =
          `Could not load form schema from ${this.apiBase}/schema. Make sure the FastAPI backend is running.`;
        this.loadingSchema = false;
      },
    });
  }

  resetForm(): void {
    if (!this.schema) {
      return;
    }
    const nextValues: Record<string, number | null> = {};
    for (const field of this.schema.fields) {
      nextValues[field.name] = null;
    }
    this.formValues = nextValues;
    this.activePreset = null;
    this.prediction = null;
    this.predictError = null;
    this.inputSummary = [];
  }

  applyPreset(preset: TripPreset): void {
    if (!this.schema || this.submitting) {
      return;
    }
    const nextValues: Record<string, number | null> = {};
    for (const field of this.schema.fields) {
      nextValues[field.name] = preset.values[field.name] ?? null;
    }
    this.formValues = nextValues;
    this.activePreset = preset.id;
    this.expandedSections['Destination & Dates'] = true;
    this.expandedSections['Trip Details & Logistics'] = true;
    this.expandedSections['Travel Party'] = true;
    this.submit();
  }

  toggleSection(section: string): void {
    this.expandedSections[section] = !this.expandedSections[section];
  }

  toggleAllSections(): void {
    const targetState = !this.allExpanded;
    for (const group of this.sectionGroups) {
      this.expandedSections[group.section] = targetState;
    }
  }

  sectionFilledCount(fields: SchemaField[]): number {
    return fields.filter(
      (f) => this.formValues[f.name] !== null && this.formValues[f.name] !== undefined
    ).length;
  }

  onFieldModified(): void {
    this.activePreset = null;
  }

  onNumberChange(fieldName: string, rawValue: string | number | null): void {
    this.activePreset = null;
    if (rawValue === '' || rawValue === null || rawValue === undefined) {
      this.formValues[fieldName] = null;
      return;
    }
    const parsed = Number(rawValue);
    this.formValues[fieldName] = Number.isNaN(parsed) ? null : parsed;
  }

  stepNumber(field: SchemaField, delta: number): void {
    this.activePreset = null;
    const current = this.formValues[field.name];
    const base =
      current !== null && current !== undefined ? current : Math.round(field.default ?? 0);
    let next = base + delta;
    if (field.min !== undefined) {
      next = Math.max(field.min, next);
    }
    if (field.max !== undefined) {
      next = Math.min(field.max, next);
    }
    this.formValues[field.name] = next;
  }

  setBooleanValue(fieldName: string, value: number | null): void {
    this.activePreset = null;
    this.formValues[fieldName] = value;
  }

  clearField(fieldName: string): void {
    this.activePreset = null;
    this.formValues[fieldName] = null;
  }

  submit(): void {
    if (!this.schema || this.submitting) {
      return;
    }
    this.submitting = true;
    this.predictError = null;

    this.http.post<PredictionResponse>(`${this.apiBase}/predict`, this.formValues).subscribe({
      next: (res) => {
        this.prediction = res;
        this.inputSummary = this.buildInputSummary(res.provided_fields);
        this.submitting = false;
      },
      error: (err) => {
        this.predictError =
          err?.error?.detail || 'Prediction failed. Please check the backend server and try again.';
        this.submitting = false;
      },
    });
  }

  private getFieldDefault(fieldName: string, fallback: number): number {
    const match = this.schema?.fields.find((f) => f.name === fieldName);
    return match?.default ?? fallback;
  }

  private buildInputSummary(provided: Record<string, number>): SummaryItem[] {
    if (!this.schema) {
      return [];
    }
    const items: SummaryItem[] = [];
    for (const field of this.schema.fields) {
      if (!(field.name in provided)) {
        continue;
      }
      const val = provided[field.name];
      let displayValue = String(val);
      if (field.options) {
        const match = field.options.find((opt) => opt.value === val);
        if (match) {
          displayValue = match.label;
        }
      }
      items.push({ name: field.name, label: field.label, displayValue });
    }
    return items;
  }
}
