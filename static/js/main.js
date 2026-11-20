// Accuracy / recall toggle for the main results table.
document.querySelectorAll('[data-metric-toggle]').forEach((group) => {
  const table = document.getElementById(group.dataset.metricToggle);
  group.querySelectorAll('button').forEach((button) => {
    button.addEventListener('click', () => {
      table.dataset.metric = button.dataset.metric;
      group.querySelectorAll('button').forEach((b) => {
        b.setAttribute('aria-pressed', String(b === button));
      });
    });
  });
});

// Copy the BibTeX entry.
document.querySelectorAll('[data-copy]').forEach((button) => {
  button.addEventListener('click', async () => {
    const text = document.getElementById(button.dataset.copy).innerText;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = 'Copied';
    } catch (err) {
      button.textContent = 'Select and copy';
    }
    setTimeout(() => { button.textContent = 'Copy'; }, 1600);
  });
});
