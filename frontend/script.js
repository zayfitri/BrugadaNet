// =============================================
//  BrugadaNet — script.js  (versi backend)
//  Menghubungkan frontend ke Flask /predict
// =============================================

const fileInput  = document.getElementById('file-input');
const analyzeBtn = document.getElementById('analyze-btn');
const uploadZone = document.getElementById('upload-zone');
const fileInfo   = document.getElementById('file-info');

// URL backend Flask — ganti jika deploy ke server lain
const BACKEND_URL = 'http://localhost:5000';

// File yang dipilih user
let selectedFile = null;

// ----- File selection via click -----
fileInput.addEventListener('change', function () {
  if (this.files.length > 0) {
    selectedFile = this.files[0];
    showFileInfo(selectedFile);
  }
});

// ----- Drag-and-drop -----
uploadZone.addEventListener('dragover', function (e) {
  e.preventDefault();
  this.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', function () {
  this.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', function (e) {
  e.preventDefault();
  this.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) {
    selectedFile = file;
    showFileInfo(file);
  }
});

function showFileInfo(file) {
  const sizeKB = (file.size / 1024).toFixed(1);
  fileInfo.style.display = 'block';
  fileInfo.textContent   = `${file.name}  ·  ${sizeKB} KB`;
  analyzeBtn.disabled    = false;
}

// ----- Loading messages -----
const loadingMessages = [
  'Mengirim file ECG ke server...',
  'Menerapkan bandpass filter (0.5–40 Hz)...',
  'Normalisasi nilai sinyal...',
  'Menjalankan inferensi model...',
  'Membuat peta interpretabilitas...',
  'Mendapatkan interpretasi klinis...',
  'Menyusun hasil analisis...',
];

// ----- Main analysis function -----
async function runAnalysis() {
  if (!selectedFile) return;

  const modelSelect = document.getElementById('model-select');
  const modelKey    = modelSelect.value;
  const modelName   = modelSelect.options[modelSelect.selectedIndex].text;

  // Tampilkan loading state
  showState('loading');
  document.getElementById('result-tag').textContent = 'Memproses...';

  // Rotasi loading messages
  let msgIdx = 0;
  const loadingText = document.getElementById('loading-text');
  loadingText.textContent = loadingMessages[0];
  const msgInterval = setInterval(() => {
    msgIdx = (msgIdx + 1) % loadingMessages.length;
    loadingText.textContent = loadingMessages[msgIdx];
  }, 900);

  // Siapkan FormData — interp selalu gradcam
  const formData = new FormData();
  formData.append('file', selectedFile);
  formData.append('model', modelKey);
  formData.append('interp', 'gradcam');

  try {
    const response = await fetch(`${BACKEND_URL}/predict`, {
      method: 'POST',
      body: formData,
    });

    clearInterval(msgInterval);

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${response.status}`);
    }

    const data = await response.json();

    if (data.error) {
      throw new Error(data.error);
    }

    showResult(data, modelName);

  } catch (err) {
    clearInterval(msgInterval);
    showError(err.message);
  }
}

// ----- Helper: switch state -----
function showState(state) {
  document.getElementById('idle-state').style.display    = state === 'idle'    ? 'block' : 'none';
  document.getElementById('loading-state').style.display = state === 'loading' ? 'block' : 'none';
  document.getElementById('result-state').style.display  = state === 'result'  ? 'block' : 'none';
  document.getElementById('error-state').style.display   = state === 'error'   ? 'block' : 'none';
}

// ----- Show error state -----
function showError(message) {
  showState('error');
  const el = document.getElementById('error-message');
  if (el) el.textContent = message;
  document.getElementById('result-tag').textContent = 'Error';
  console.error('[BrugadaNet]', message);
}

// ----- Render result panel -----
function showResult(data, modelName) {
  showState('result');
  document.getElementById('result-tag').textContent = modelName.split(' (')[0];

  // Banner diagnosis
  const banner  = document.getElementById('diag-banner');
  const icon    = document.getElementById('diag-icon');
  const labelEl = document.getElementById('diag-label');
  const valueEl = document.getElementById('diag-value');

  if (data.isBrugada) {
    banner.className  = 'diagnosis-banner brugada';
    icon.className    = 'diag-icon brugada';
    icon.innerHTML    = `<svg width="20" height="20" viewBox="0 0 20 20" fill="none">
      <path d="M10 3L18 17H2L10 3z" stroke="#e65100" stroke-width="1.8" fill="none" stroke-linejoin="round"/>
      <path d="M10 9v4M10 14.5v.5" stroke="#e65100" stroke-width="1.8" stroke-linecap="round"/>
    </svg>`;
    labelEl.className = 'diag-label brugada';
  } else {
    banner.className  = 'diagnosis-banner normal';
    icon.className    = 'diag-icon normal';
    icon.innerHTML    = `<svg width="20" height="20" viewBox="0 0 20 20" fill="none">
      <path d="M4 10l4 4 8-8" stroke="#2e7d32" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;
    labelEl.className = 'diag-label normal';
  }

  labelEl.textContent = 'Hasil Klasifikasi';
  valueEl.textContent = data.label;

  // Confidence bars
  document.getElementById('conf-brugada').textContent = data.brugada.toFixed(1) + '%';
  document.getElementById('conf-normal').textContent  = data.normal.toFixed(1)  + '%';
  setTimeout(() => {
    document.getElementById('fill-brugada').style.width = data.brugada + '%';
    document.getElementById('fill-normal').style.width  = data.normal  + '%';
  }, 100);

  // Metrics
  document.getElementById('m-acc').textContent  = data.acc;
  document.getElementById('m-auc').textContent  = data.auc;
  document.getElementById('m-sens').textContent = data.sens;
  document.getElementById('m-spec').textContent = data.spec;

  // Teks interpretasi
  document.getElementById('explanation-box').textContent = data.explanation || '';

  // Heatmap (Grad-CAM)
  renderHeatmap(data.heatmap);
}

// ----- Render heatmap -----
function renderHeatmap(b64) {
  let heatmapSection = document.getElementById('heatmap-section');
  if (!heatmapSection) {
    heatmapSection = document.createElement('div');
    heatmapSection.id = 'heatmap-section';
    heatmapSection.style.cssText = `
      margin-top: 16px;
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid var(--gray-200);
    `;

    const title = document.createElement('div');
    title.style.cssText = `
      font-size: 11px;
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--gray-400);
      padding: 8px 12px;
      border-bottom: 1px solid var(--gray-200);
      background: var(--gray-50);
    `;
    title.textContent = 'Peta Interpretabilitas (Grad-CAM)';

    const img = document.createElement('img');
    img.id = 'heatmap-img';
    img.style.cssText = 'width: 100%; display: block;';

    heatmapSection.appendChild(title);
    heatmapSection.appendChild(img);

    const disclaimer = document.querySelector('.disclaimer');
    if (disclaimer) {
      document.getElementById('result-state').insertBefore(heatmapSection, disclaimer);
    } else {
      document.getElementById('result-state').appendChild(heatmapSection);
    }
  }

  if (b64) {
    heatmapSection.style.display = 'block';
    document.getElementById('heatmap-img').src = b64;
  } else {
    heatmapSection.style.display = 'none';
  }
}
