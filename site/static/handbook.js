const search = document.querySelector('.search');
if (search) {
  const input = search.querySelector('input');
  const cards = Array.from(document.querySelectorAll('[data-module]'));
  const empty = document.querySelector('.search-empty');
  const filter = () => {
    const words = input.value.toLowerCase().trim().split(/\s+/);
    for (const card of cards) {
      card.hidden = !words.every((word) => card.dataset.search.toLowerCase().includes(word));
    }
    empty.hidden = cards.some((card) => !card.hidden);
  };
  search.hidden = false;
  input.addEventListener('input', filter);
  document.addEventListener('keydown', (event) => {
    if (event.defaultPrevented || event.key !== '/' || event.altKey || event.ctrlKey || event.metaKey
      || event.target.closest('input, textarea, select, [contenteditable]')) return;
    event.preventDefault();
    input.focus();
  });
  filter();
}

const sidebar = document.querySelector('.sidebar');
if (matchMedia('(max-width: 48rem)').matches) {
  sidebar?.querySelector('details').removeAttribute('open');
} else {
  const current = sidebar?.querySelector('[aria-current="page"]');
  if (current) {
    const hiddenHeight = current.offsetTop + current.offsetHeight - sidebar.clientHeight;
    if (hiddenHeight > 0) sidebar.scrollTop = hiddenHeight + 16;
  }
}

if (navigator.clipboard?.writeText) {
  for (const code of document.querySelectorAll('.prose pre:not(.output) > code')) {
    const pre = code.parentElement;
    const wrapper = document.createElement('div');
    wrapper.className = 'code-block';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-code';
    button.textContent = 'Copy code';
    button.setAttribute('aria-live', 'polite');
    pre.before(wrapper);
    wrapper.append(button, pre);
    let reset;
    button.addEventListener('click', async () => {
      clearTimeout(reset);
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Copy failed';
      }
      reset = setTimeout(() => { button.textContent = 'Copy code'; }, 2000);
    });
  }
}
