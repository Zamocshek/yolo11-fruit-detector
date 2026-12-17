const form = document.querySelector('#upload-form');
const fileInput = document.querySelector('#image');
const preview = document.querySelector('#preview');
const result = document.querySelector('#result-img');
const detections = document.querySelector('#detections');
const status = document.querySelector('#status');
const submit = form.querySelector('button');
let previewURL;

fileInput.addEventListener('change', () => {
  if (previewURL) URL.revokeObjectURL(previewURL);
  const file = fileInput.files[0];
  preview.hidden = !file;
  if (file) {
    previewURL = URL.createObjectURL(file);
    preview.src = previewURL;
  }
  result.hidden = true;
  detections.hidden = true;
  detections.replaceChildren();
  status.textContent = file ? 'Фото готове до перевірки.' : 'Тут з’явиться фото з позначеними фруктами.';
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const body = new FormData(form);
  submit.disabled = true;
  fileInput.disabled = true;
  result.hidden = true;
  detections.hidden = true;
  detections.replaceChildren();
  status.textContent = 'Модель перевіряє фото…';
  try {
    const response = await fetch('/', { method: 'POST', body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Сервер повернув помилку.');
    result.src = payload.image_url + '?t=' + Date.now();
    result.hidden = false;
    for (const detection of payload.detections) {
      const item = document.createElement('li');
      item.textContent = `${detection.name} · ${Math.round(detection.score * 100)} %`;
      detections.append(item);
    }
    detections.hidden = payload.detections.length === 0;
    status.textContent = payload.detections.length
      ? `Знайдено об’єктів: ${payload.detections.length}.`
      : 'Яблук або груш вище порога впевненості 25 % не знайдено.';
  } catch (error) {
    status.textContent = error.message || 'Не вдалося перевірити фото.';
  } finally {
    submit.disabled = false;
    fileInput.disabled = false;
  }
});
