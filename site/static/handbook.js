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
  filter();
}

if (matchMedia('(max-width: 72rem)').matches) {
  document.querySelector('.toc details')?.removeAttribute('open');
}
if (matchMedia('(max-width: 46rem)').matches) {
  document.querySelector('.sidebar details')?.removeAttribute('open');
}
