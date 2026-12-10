/**
 * RanSMAP API Client (Vanilla JavaScript Fetch Requests)
 */
const API = {
  /**
   * Uploads the 6 CSV trace files for analysis
   * @param {FileList|File[]} files 
   */
  async uploadTrace(files) {
    const formData = new FormData();
    for (let i = 0; i < files.length; i++) {
      formData.append('files', files[i]);
    }

    const response = await fetch(CONFIG.ENDPOINTS.DETECT, {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      if (response.status === 413) {
        throw new Error('Upload exceeds the maximum allowed file size. Please use smaller files, upload a ZIP, or test with the Instant Scan datasets below.');
      }
      const err = await response.json().catch(() => null);
      if (err && err.detail) {
        throw new Error(err.detail);
      }
      throw new Error(`Upload interrupted (HTTP ${response.status}). The network or server connection was dropped. Please retry or use the Instant Scan datasets below.`);
    }
    return await response.json();
  },

  /**
   * Triggers analysis using a pre-indexed dataset sample
   * @param {string} sampleId 
   */
  async runSampleTrace(sampleId) {
    const formData = new FormData();
    formData.append('sample_id', sampleId);

    const response = await fetch(CONFIG.ENDPOINTS.DETECT, {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: 'Sample analysis failed' }));
      throw new Error(err.detail || 'Sample analysis failed');
    }
    return await response.json();
  },

  /**
   * Fetches scan history records from SQLite
   */
  async fetchHistory() {
    const response = await fetch(CONFIG.ENDPOINTS.HISTORY);
    if (!response.ok) throw new Error('Could not fetch scan history');
    return await response.json();
  },

  /**
   * Fetches detailed scan result by ID
   * @param {number} scanId 
   */
  async fetchScanDetails(scanId) {
    const response = await fetch(`${CONFIG.ENDPOINTS.HISTORY}/${scanId}`);
    if (!response.ok) throw new Error(`Could not load scan ${scanId}`);
    return await response.json();
  },

  /**
   * Fetches the post-detection analyst explanation. The endpoint uses external
   * AI when configured and otherwise returns the built-in XAI analyst summary.
   * @param {number} scanId
   * @param {AbortSignal} [signal]
   */
  async fetchAnalystExplanation(scanId, signal) {
    const response = await fetch(`${CONFIG.ENDPOINTS.SCAN_EXPLANATION}/${scanId}/analyst-explanation`, { signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Could not load analyst explanation for scan ${scanId}`);
    if (!data || typeof data.verdict_explanation !== 'string' || !data.verdict_explanation.trim()) {
      throw new Error('The analyst explanation response was incomplete');
    }
    return data;
  },

  // Backward-compatible alias for integrations using the previous method name.
  async fetchLlmExplanation(scanId, signal) {
    return this.fetchAnalystExplanation(scanId, signal);
  },

  /**
   * Fetches the on-demand KernelSHAP attribution breakdown for a scan.
   * @param {number} scanId
   * @param {boolean} [refresh=false]
   */
  async fetchShapExplanation(scanId, refresh = false) {
    const url = `${CONFIG.ENDPOINTS.SCAN_EXPLANATION}/${scanId}/shap-explanation${refresh ? '?refresh=true' : ''}`;
    const response = await fetch(url, { method: 'POST' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || `Failed to calculate SHAP explanation for scan #${scanId}`);
    }
    return data;
  },

  /**
   * Fetches research paper reference benchmarks vs measured metrics
   */
  async fetchEvaluationMetrics() {
    const response = await fetch(CONFIG.ENDPOINTS.EVALUATION);
    if (!response.ok) throw new Error('Could not load evaluation metrics');
    return await response.json();
  },

  /**
   * Fetches RanSMAP 1,970 executions dataset breakdown
   */
  async fetchDatasetManifest() {
    const response = await fetch(CONFIG.ENDPOINTS.DATASET);
    if (!response.ok) throw new Error('Could not load dataset manifest');
    return await response.json();
  },

  /**
   * Fetches fleet-wide scan trends and verdict statistics.
   */
  async fetchAnalyticsOverview(days = 14) {
    const response = await fetch(`${CONFIG.ENDPOINTS.ANALYTICS}?days=${days}`);
    if (!response.ok) throw new Error('Could not load security analytics');
    return await response.json();
  },

  /**
   * Admin dashboard snapshot.
   */
  async fetchAdminDashboard() {
    const response = await fetch('/api/admin/dashboard');
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Could not load developer dashboard');
    return data;
  },

  async fetchAuditLogs(limit = 100) {
    const response = await fetch(`/api/admin/audit?limit=${limit}`);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Could not load audit log');
    return data.logs || [];
  },

  async fetchAdminModels() {
    const response = await fetch('/api/admin/models');
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Could not load model registry');
    return data;
  },

  async activateModel(versionId, notes = '') {
    return this._jsonRequest(`/api/admin/models/${versionId}/activate`, 'POST', { notes });
  },

  async rollbackModel(notes = '') {
    return this._jsonRequest('/api/admin/models/rollback', 'POST', { notes });
  },

  async fetchDatasetSubmissions() {
    const response = await fetch('/api/datasets');
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Could not load dataset submissions');
    return data.datasets || [];
  },

  async fetchTrainingJobs(limit = 10) {
    const response = await fetch(`/api/datasets/jobs/recent?limit=${limit}`);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Could not load training jobs');
    return data.jobs || [];
  },

  async submitDataset(formData) {
    const response = await fetch('/api/datasets/submit', { method: 'POST', body: formData });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Dataset submission failed');
    return data;
  },

  async approveDataset(datasetId, notes = '') {
    return this._jsonRequest(`/api/datasets/${datasetId}/approve`, 'POST', { notes });
  },

  async rejectDataset(datasetId, notes = '') {
    return this._jsonRequest(`/api/datasets/${datasetId}/reject`, 'POST', { notes });
  },

  async submitCsvDataset(formData) {
    const response = await fetch('/api/datasets/submit-csvs', { method: 'POST', body: formData });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'CSV dataset submission failed');
    return data;
  },

  async _jsonRequest(url, method, payload) {
    const response = await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload || {})
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Request failed');
    return data;
  }
};
