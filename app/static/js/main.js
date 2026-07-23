const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const previewBox = document.getElementById('previewBox');
const previewImg = document.getElementById('previewImg');
const fileName = document.getElementById('fileName');
const loader = document.getElementById('loader');
const resultCard = document.getElementById('resultCard');

let selectedFile = null;

// ── Drag & Drop ──────────────────────────────────────────────
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

dropZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});
// ── File Handling ─────────────────────────────────────────────
function handleFile(file) {
  const allowed = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];

  if (!allowed.includes(file.type)) {
    alert('Please upload a valid image file (JPG, PNG, BMP, WEBP).');
    return;
  }

  selectedFile = file;

  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    fileName.textContent = file.name + ' (' + (file.size / 1024).toFixed(1) + ' KB)';

    dropZone.style.display = 'none';
    previewBox.style.display = 'block';
    resultCard.style.display = 'none';
    loader.style.display = 'none';
  };

  reader.readAsDataURL(file);
}

// ── Clear Image ──────────────────────────────────────────────
function clearImage() {
  selectedFile = null;
  fileInput.value = '';

  dropZone.style.display = 'block';
  previewBox.style.display = 'none';
  resultCard.style.display = 'none';
  loader.style.display = 'none';
}

// ── Analyze Image ────────────────────────────────────────────
async function analyzeImage() {
  if (!selectedFile) {
    alert('Please select an image first.');
    return;
  }

  previewBox.style.display = 'none';
  loader.style.display = 'block';
  resultCard.style.display = 'none';

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      body: formData
    });

    const data = await res.json();
    console.log("Top3 Data:", data.top3); // Debug

    if (data.error) {
      alert('Error: ' + data.error);
      clearImage();
      return;
    }

    renderResult(data);

  } catch (err) {
    alert('Network error. Please try again.');
    clearImage();
  } finally {
    loader.style.display = 'none';
  }
}

// ── Render Result ─────────────────────────────────────────────
function renderResult(data) {

  document.getElementById('resultDisease').textContent = data.name;
  document.getElementById('resultImg').src = data.image_url || previewImg.src;

  // Confidence bar
  const pct = Math.min(data.confidence, 100);
  document.getElementById('confFill').style.width = pct + '%';
  document.getElementById('confPct').textContent = pct.toFixed(1) + '%';

  // Risk badge
  const badge = document.getElementById('riskBadge');
  badge.textContent = data.risk + ' Risk';
  badge.className = 'result-badge badge-' + data.risk.toLowerCase();

  // 🔥 FIXED TOP 3 DISPLAY
  const top3El = document.getElementById('top3');

  if (data.top3 && data.top3.length > 0) {

    let html = '<div class="top3-title">Top Predictions</div>';

    data.top3.forEach((t, index) => {

      // 👇 THIS FIXES SMALL VALUES ISSUE
      let probText = t.prob < 0.1
        ? "<0.1%"
        : t.prob.toFixed(1) + "%";

      html += `
        <div class="top3-item">
          <span class="top3-name">${index + 1}. ${t.name}</span>
          <span class="top3-prob">${probText}</span>
        </div>
      `;
    });

    top3El.innerHTML = html;

  } else {
    top3El.innerHTML = '';
  }

  // Disclaimer
  document.getElementById('disclaimer').textContent = data.disclaimer;

  resultCard.style.display = 'block';
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}