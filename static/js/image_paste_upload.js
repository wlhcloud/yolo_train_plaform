/* Clipboard file paste works over HTTP without the Clipboard Read API. */
(() => {
  if (window.imagePasteUploadInstalled) return;
  window.imagePasteUploadInstalled = true;
  let urls = [];
  function preview(input) {
    urls.forEach(url => URL.revokeObjectURL(url));
    urls = [];
    const host = document.getElementById('pasteImagePreview');
    if (!host) return;
    host.replaceChildren();
    for (const file of Array.from(input.files || []).slice(0, 20)) {
      if (!file.type.startsWith('image/')) continue;
      const img = document.createElement('img');
      img.src = URL.createObjectURL(file); urls.push(img.src);
      img.alt = file.name; img.title = file.name;
      img.style.cssText = 'width:100px;height:75px;object-fit:contain;border:1px solid #ddd;border-radius:4px';
      host.append(img);
    }
    const hint = document.getElementById('pasteUploadStatus');
    if (hint) hint.textContent = input.files.length ? `已选择 ${input.files.length} 张图片，确认后点击“上传”。` : '复制截图或图片后，在此页按 Ctrl+V 粘贴，确认后点击上传。';
  }
  document.addEventListener('change', event => {
    if (event.target.id === 'images') preview(event.target);
  });
  document.addEventListener('paste', async event => {
    const input = document.querySelector('#uploadForm #images');
    if (!input || !input.getClientRects().length || event.defaultPrevented) return;
    const target = event.target;
    if (target instanceof Element && (target.closest('textarea, input:not([type=file]), select, [role=textbox]') || target.isContentEditable)) return;
    const files = Array.from(event.clipboardData?.items || [])
      .filter(item => item.kind === 'file' && item.type.startsWith('image/'))
      .map(item => item.getAsFile()).filter(Boolean);
    if (!files.length) return;
    event.preventDefault();
    const hint = document.getElementById('pasteUploadStatus');
    try {
      const converted = [];
      for (const file of files) {
        let blob = file;
        if (!['image/png', 'image/jpeg'].includes(file.type)) {
          const bitmap = await createImageBitmap(file);
          const canvas = document.createElement('canvas'); canvas.width = bitmap.width; canvas.height = bitmap.height;
          canvas.getContext('2d').drawImage(bitmap, 0, 0); bitmap.close();
          blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
          if (!blob) throw Error('图片转换失败');
        }
        const extension = blob.type === 'image/jpeg' ? 'jpg' : 'png';
        converted.push(new File([blob], `paste_${Date.now()}_${Math.random().toString(36).slice(2, 10)}.${extension}`, {type: blob.type}));
      }
      const transfer = new DataTransfer();
      for (const file of Array.from(input.files)) transfer.items.add(file);
      for (const file of converted) transfer.items.add(file);
      input.files = transfer.files;
      input.dispatchEvent(new Event('change', {bubbles: true}));
    } catch (error) {
      if (hint) hint.textContent = `粘贴失败：${error.message}，请尝试保存图片后选择文件上传。`;
    }
  });
  window.addEventListener('pagehide', () => urls.forEach(url => URL.revokeObjectURL(url)));
})();
