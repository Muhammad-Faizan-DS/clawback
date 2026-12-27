window.addEventListener('scroll', () => {
  const nav = document.querySelector('.nav');
  if (!nav) return;
  nav.style.background = window.scrollY > 20
    ? 'rgba(12, 12, 16, 0.95)'
    : 'rgba(12, 12, 16, 0.85)';
});
