/**
 * RanSMAP Frontend Configuration
 */
const CONFIG = {
  API_BASE: '',
  ENDPOINTS: {
    DETECT: '/api/detect',
    HISTORY: '/api/history',
    SCAN_EXPLANATION: '/api/scans',
    EVALUATION: '/api/evaluation',
    DATASET: '/api/dataset/manifest',
    ANALYTICS: '/api/analytics/overview'

  },
  REQUIRED_CSVS: [
    'ata_read.csv',
    'ata_write.csv',
    'mem_read.csv',
    'mem_write.csv',
    'mem_readwrite.csv',
    'mem_exec.csv'
  ]
};
